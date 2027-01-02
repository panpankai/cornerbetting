"""
Zero-dependency (Python 3 stdlib only) live HKJC Half-Time Corner Hi/Lo (CHL) smart matchday watcher.

Designed to be immune to GitHub Actions cron jitter/throttling (0 Odds API credits, 0 pip install):
  - Triggered 6x/day during Big Five football hours (11:05, 13:05, 15:05, 17:05, 19:05, 21:05 UTC).
  - If NO unlogged target Big Five match is currently live or kicking off within the watch window,
    exits immediately in ~5 seconds.
  - Otherwise stays alive for up to WATCH_MINUTES (~115m, +15m grace if a match is in 1H/HT),
    polling HKJC every 3 minutes (180s) so every 15-minute Half-Time break is hit 4-5 times!
  - Writes a live status heartbeat into Supabase `fixture_scan_cache` (id='hkjc_ht_poller_status')
    plus $GITHUB_STEP_SUMMARY so Tab 5 displays exact HKJC connectivity (HTTP 200 vs 403) and count.
"""
from __future__ import annotations

import ast
import difflib
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

HT_FT_TABLE = "match_ht_ft_stats"
SCAN_CACHE_TABLE = "fixture_scan_cache"
POLLER_HEARTBEAT_ID = "hkjc_ht_poller_status"
HKT_TZ = timezone(timedelta(hours=8))

BIG5_CODE_MAP = {
    "EPL": "EPL",
    "SFL": "La Liga",
    "LAL": "La Liga",
    "SPD": "La Liga",
    "ISA": "Serie A",
    "GSL": "Bundesliga",
    "GD1": "Bundesliga",
    "BUN": "Bundesliga",
    "FFL": "Ligue 1",
    "FL1": "Ligue 1",
}


def _normalize_hkjc_status(raw_status: str | None) -> str:
    s = str(raw_status or "").strip().upper().replace("-", "_").replace(" ", "_")
    if not s or s in ("PREEVENT", "PRE_MATCH", "PRE", "SCHEDULED", "NOTSTARTED"):
        return "PRE_MATCH"
    if s in ("FIRSTHALFCOMPLETED", "HALFTIME", "HALF_TIME", "HT", "STATUS_HALFTIME", "INTERMISSION", "BREAK"):
        return "HALFTIME"
    if s in ("FIRSTHALF", "FIRST_HALF", "1H", "STATUS_FIRST_HALF", "FIRSTHALFSTARTED"):
        return "FIRSTHALF"
    if s in ("SECONDHALF", "SECOND_HALF", "2H", "STATUS_SECOND_HALF", "SECONDHALFSTARTED"):
        return "SECONDHALF"
    if s in ("SECONDHALFCOMPLETED", "FULLTIME", "FULL_TIME", "FT", "FINISHED", "MATCHENDED", "RESULT", "FINAL"):
        return "FINISHED"
    if ("FIRST" in s and "COMPLET" in s) or ("HALF" in s and "TIME" in s):
        return "HALFTIME"
    if "SECOND" in s and "COMPLET" in s:
        return "FINISHED"
    return "PRE_MATCH"


def _load_constants_from_model() -> tuple[str, str, str, dict[str, str]]:
    """Extract verbatim HKJC queries & TEAM_NAME_ALIASES from model.py without importing numpy/pandas."""
    src = Path(__file__).with_name("model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted = {
        "HKJC_GQL_URL": None,
        "HKJC_ALL_MATCH_LIST_QUERY": None,
        "HKJC_CHL_QUERY": None,
        "TEAM_NAME_ALIASES": None,
    }
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in wanted:
                    wanted[tgt.id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted:
            if node.value is not None:
                wanted[node.target.id] = ast.literal_eval(node.value)
    for k, v in wanted.items():
        if v is None:
            raise RuntimeError(f"Could not extract {k} from model.py")
    return (
        str(wanted["HKJC_GQL_URL"]),
        str(wanted["HKJC_ALL_MATCH_LIST_QUERY"]),
        str(wanted["HKJC_CHL_QUERY"]),
        dict(wanted["TEAM_NAME_ALIASES"]),
    )


def _clean_name_key(name: str) -> str:
    s = str(name or "").strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(fc|cf|sc|ac|as|ss|us|ud|cd|rc|rcd|ca|sv|vfl|vfb|tsg|fsv|bsc|afc|ssc|acf|cfc|bc)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _normalize_team(raw_name: str, known_teams: list[str], aliases: dict[str, str]) -> tuple[str, bool]:
    raw = str(raw_name or "").strip()
    if not raw:
        return "", False
    known_map = {t.lower(): t for t in known_teams}
    if raw.lower() in known_map:
        return known_map[raw.lower()], True

    raw_low = re.sub(r"[^a-z0-9\s]", " ", raw.lower())
    raw_low = re.sub(r"\s+", " ", raw_low).strip()
    if raw_low in aliases:
        mapped = aliases[raw_low]
        return known_map.get(mapped.lower(), mapped), True

    cleaned = _clean_name_key(raw)
    if cleaned in aliases:
        mapped = aliases[cleaned]
        return known_map.get(mapped.lower(), mapped), True
    for t in known_teams:
        if _clean_name_key(t) == cleaned:
            return t, True

    if known_teams:
        cleaned_known = {_clean_name_key(t): t for t in known_teams}
        best = difflib.get_close_matches(cleaned, list(cleaned_known.keys()), n=1, cutoff=0.72)
        if best:
            return cleaned_known[best[0]], True

    return aliases.get(cleaned, raw), False


def _make_match_key(league: str, match_date_utc: str, home_team: str, away_team: str) -> str:
    return f"{league.strip()}|{match_date_utc.strip()}|{home_team.strip()}|{away_team.strip()}"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: object | None = None,
    timeout: int = 18,
) -> tuple[int, object | None, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
            enc = str(resp.headers.get("Content-Encoding") or "").strip().lower()
            if enc == "gzip" or raw_bytes[:2] == b"\x1f\x8b":
                raw_bytes = gzip.decompress(raw_bytes)
            elif enc == "deflate":
                raw_bytes = zlib.decompress(raw_bytes)
            raw = raw_bytes.decode("utf-8", errors="replace")
            status = getattr(resp, "status", 200)
            if not raw.strip():
                return status, None, ""
            try:
                return status, json.loads(raw), ""
            except json.JSONDecodeError:
                return status, None, raw[:200]
    except urllib.error.HTTPError as e:
        body = ""
        try:
            b = e.read()
            if b[:2] == b"\x1f\x8b":
                b = gzip.decompress(b)
            body = b.decode("utf-8", errors="replace")[:220]
        except Exception:
            pass
        return e.code, None, body
    except Exception as e:
        return 0, None, str(e)


def _sb_headers(key: str, prefer: str = "return=representation") -> dict[str, str]:
    hdrs = {
        "apikey": key,
        "Content-Type": "application/json",
        "Prefer": prefer,
    }
    if key.startswith("eyJ"):
        hdrs["Authorization"] = f"Bearer {key}"
    return hdrs


def _hkjc_post(gql_url: str, op_name: str, query_str: str, variables: dict) -> tuple[int, dict | None, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Origin": "https://bet.hkjc.com",
        "Referer": "https://bet.hkjc.com/",
    }
    body = {"operationName": op_name, "variables": variables, "query": query_str}
    status, data, err = _http_json(gql_url, method="POST", headers=headers, payload=body, timeout=18)
    if status != 200 or not isinstance(data, dict):
        return status, None, err or f"HTTP {status}"
    if data.get("errors"):
        return status, None, str(data["errors"])[:200]
    return status, data.get("data") or {}, ""


def _resolve_big5_league(match_obj: dict, known_by_lg: dict[str, list[str]], aliases: dict[str, str]) -> str | None:
    tourn_obj = match_obj.get("tournament") or {}
    tc = str(tourn_obj.get("code") or "").strip().upper()
    tn = str(tourn_obj.get("name_en") or "").strip().lower()
    if tc in BIG5_CODE_MAP:
        return BIG5_CODE_MAP[tc]

    non_top_tokens = ("division 2", "2.", "championship", "league 1", "league 2", "cup", "trophy", "women", "u21", "u19", "youth")
    if tn and not any(tok in tn for tok in non_top_tokens):
        if "english premier" in tn:
            return "EPL"
        if "spanish division 1" in tn or "la liga" in tn:
            return "La Liga"
        if "italian division 1" in tn or "serie a" in tn:
            return "Serie A"
        if "german division 1" in tn or "bundesliga" in tn:
            return "Bundesliga"
        if "french division 1" in tn or "ligue 1" in tn:
            return "Ligue 1"

    if tc or tn:
        return None

    raw_h = str((match_obj.get("homeTeam") or {}).get("name_en", "")).strip()
    raw_a = str((match_obj.get("awayTeam") or {}).get("name_en", "")).strip()
    for lg_k, teams in known_by_lg.items():
        if not teams:
            continue
        _, ok_h = _normalize_team(raw_h, teams, aliases)
        _, ok_a = _normalize_team(raw_a, teams, aliases)
        if ok_h and ok_a:
            return lg_k
    return None


def _parse_line_cond(cond) -> float | None:
    if cond is None:
        return None
    txt = str(cond).strip()
    if not txt:
        return None
    try:
        return float(txt)
    except ValueError:
        pass
    parts = [p.strip() for p in re.split(r"[/,]", txt) if p.strip()]
    if len(parts) == 2:
        try:
            return 0.5 * (float(parts[0]) + float(parts[1]))
        except ValueError:
            return None
    return None


def _extract_side(combo: dict) -> str | None:
    cands = [combo.get("str"), combo.get("name"), combo.get("selId")]
    sels = combo.get("selections")
    if isinstance(sels, list):
        for sel in sels:
            if isinstance(sel, dict):
                cands.extend([sel.get("str"), sel.get("name_en"), sel.get("selId")])
    for raw in cands:
        if raw is None:
            continue
        tok = str(raw).strip().upper()
        if tok in ("H", "HI", "HIGH", "O", "OVER"):
            return "H"
        if tok in ("L", "LO", "LOW", "U", "UNDER"):
            return "L"
    return None


def _extract_chl_odds(match_obj: dict) -> tuple[float | None, float | None, float | None]:
    chl_pools = [p for p in (match_obj.get("foPools") or []) if p.get("oddsType") == "CHL"]
    if not chl_pools:
        return None, None, None
    chl_pools.sort(key=lambda p: (
        str(p.get("status", "")).upper() != "SELLINGSTARTED",
        str(p.get("status", "")).upper() == "SUSPENDED",
    ))
    for pool in chl_pools:
        lines = pool.get("lines") or []
        ordered = sorted(
            lines,
            key=lambda ln: (
                not (ln.get("main") is True or str(ln.get("main", "")).lower() == "true"),
                str(ln.get("status", "")).upper() != "AVAILABLE",
                str(ln.get("status", "")).upper() == "SUSPENDED",
            ),
        )
        for line in ordered:
            cond = _parse_line_cond(line.get("condition"))
            if cond is None:
                continue
            odds_map: dict[str, float] = {}
            for combo in (line.get("combinations") or []):
                if str(combo.get("status", "AVAILABLE")).upper() == "SUSPENDED":
                    continue
                side = _extract_side(combo)
                cur = combo.get("currentOdds")
                if side and cur is not None:
                    try:
                        ov = float(cur)
                        if ov > 1.0:
                            odds_map[side] = ov
                    except (TypeError, ValueError):
                        pass
            if "H" in odds_map or "L" in odds_map:
                return float(cond), odds_map.get("H"), odds_map.get("L")
    return None, None, None


def _to_opt_int(val) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _parse_kickoff_utc(kickoff_str: str | None) -> datetime | None:
    raw = str(kickoff_str or "").strip()
    if not raw:
        return None
    try:
        iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _parse_utc_date(kickoff_str: str | None) -> str:
    dt = _parse_kickoff_utc(kickoff_str)
    if dt is not None:
        return dt.strftime("%Y-%m-%d")
    raw = str(kickoff_str or "").strip()
    if len(raw) >= 10:
        return raw[:10]
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _load_supabase_context(sb_url: str, sb_key: str) -> tuple[dict[str, list[str]], dict[tuple[str, str, str], dict], set[str], set[str], int]:
    known_by_lg: dict[str, list[str]] = {}
    anchors_by_match: dict[tuple[str, str, str], dict] = {}
    hdrs = _sb_headers(sb_key)

    st_c, data_c, _ = _http_json(
        f"{sb_url}/rest/v1/{SCAN_CACHE_TABLE}?id=eq.latest&select=payload&limit=1",
        headers=hdrs,
    )
    if st_c == 200 and isinstance(data_c, list) and data_c:
        payload = data_c[0].get("payload") or {}
        if isinstance(payload, dict):
            fx_map = payload.get("fixtures_by_league") or {}
            if isinstance(fx_map, dict):
                for lg, fx_list in fx_map.items():
                    if isinstance(fx_list, list):
                        tms = sorted({
                            str(t).strip()
                            for fx in fx_list if isinstance(fx, dict)
                            for t in (fx.get("home_team"), fx.get("away_team"))
                            if t
                        })
                        if tms:
                            known_by_lg[lg] = tms
            for sc in (payload.get("corner_scans") or []):
                if not isinstance(sc, dict) or sc.get("mu_total") is None:
                    continue
                lg = str(sc.get("league") or "").strip()
                ht = str(sc.get("home_team") or "").strip()
                at = str(sc.get("away_team") or "").strip()
                if lg and ht and at:
                    bp = sc.get("best_play") or {}
                    anchors_by_match[(lg, ht, at)] = {
                        "pre_match_mu": round(float(sc["mu_total"]), 2),
                        "pre_match_mu_home": round(float(sc["mu_home"]), 2) if sc.get("mu_home") is not None else None,
                        "pre_match_mu_away": round(float(sc["mu_away"]), 2) if sc.get("mu_away") is not None else None,
                        "pre_match_sup": round(float(sc["sup"]), 2) if sc.get("sup") is not None else None,
                        "pre_match_kappa": round(float(sc["kappa"]), 2) if sc.get("kappa") is not None else None,
                        "pre_match_kappa_team": round(float(sc["kappa_team"]), 2) if sc.get("kappa_team") is not None else None,
                        "pre_match_pinnacle_tg": round(float(sc["tg"]), 2) if sc.get("tg") is not None else None,
                        "pre_match_corner_line": float(bp["line"]) if bp.get("line") is not None else None,
                        "anchor_source": "daily_cache",
                    }

    logged_keys: set[str] = set()
    synced_ft_keys: set[str] = set()
    st_h, data_h, _ = _http_json(
        f"{sb_url}/rest/v1/{HT_FT_TABLE}?select=match_key,league,home_team,away_team,hkjc_logged,ft_stats_synced&order=match_date_utc.desc&limit=800",
        headers=hdrs,
    )
    if st_h == 200 and isinstance(data_h, list):
        known_sets: dict[str, set[str]] = {lg: set(tms) for lg, tms in known_by_lg.items()}
        for r in data_h:
            mk = str(r.get("match_key") or "").strip()
            lg_r = str(r.get("league") or "").strip()
            ht_r = str(r.get("home_team") or "").strip()
            at_r = str(r.get("away_team") or "").strip()
            if lg_r and ht_r:
                known_sets.setdefault(lg_r, set()).add(ht_r)
            if lg_r and at_r:
                known_sets.setdefault(lg_r, set()).add(at_r)
            if not mk:
                continue
            if r.get("hkjc_logged"):
                logged_keys.add(mk)
            if r.get("ft_stats_synced"):
                synced_ft_keys.add(mk)
        for lg_k, s_tms in known_sets.items():
            known_by_lg[lg_k] = sorted(s_tms)

    st_cnt, data_cnt, _ = _http_json(
        f"{sb_url}/rest/v1/{HT_FT_TABLE}?select=match_key&hkjc_logged=eq.true&limit=1000",
        headers=hdrs,
    )
    total_logged = len(data_cnt) if (st_cnt == 200 and isinstance(data_cnt, list)) else len(logged_keys)
    if st_cnt == 200 and isinstance(data_cnt, list):
        for r in data_cnt:
            mk = str(r.get("match_key") or "").strip()
            if mk:
                logged_keys.add(mk)

    return known_by_lg, anchors_by_match, logged_keys, synced_ft_keys, total_logged


def _save_poller_heartbeat(sb_url: str, sb_key: str, hb_payload: dict) -> None:
    """Persist live poller status into fixture_scan_cache (id='hkjc_ht_poller_status') for Tab 5 visibility."""
    now_hkt_str = datetime.now(HKT_TZ).strftime("%Y-%m-%d %H:%M HKT")
    body = {
        "id": POLLER_HEARTBEAT_ID,
        "scanned_at_hkt": now_hkt_str,
        "credits_remaining": None,
        "payload": hb_payload,
    }
    _http_json(
        f"{sb_url}/rest/v1/{SCAN_CACHE_TABLE}?on_conflict=id",
        method="POST",
        headers=_sb_headers(sb_key, prefer="resolution=merge-duplicates,return=minimal"),
        payload=body,
        timeout=12,
    )


def _write_step_summary(lines: list[str]) -> None:
    path_str = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not path_str:
        return
    try:
        with open(path_str, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    except Exception:
        pass


def _build_chl_vars(match_ids: list[str]) -> dict:
    return {
        "startIndex": 1,
        "endIndex": max(25, len(match_ids)),
        "startDate": None,
        "endDate": None,
        "matchIds": match_ids,
        "tournIds": None,
        "fbOddsTypes": ["CHL"],
        "fbOddsTypesM": ["CHL"],
        "inplayOnly": None,
        "featuredMatchesOnly": False,
        "frontEndIds": [],
        "earlySettlementOnly": False,
        "showAllMatch": False,
    }


def _poll_once(
    *,
    sb_url: str,
    sb_key: str,
    gql_url: str,
    all_list_q: str,
    chl_q: str,
    aliases: dict[str, str],
    target_leagues: set[str],
    known_by_lg: dict[str, list[str]],
    anchors_by_match: dict[tuple[str, str, str], dict],
    logged_keys: set[str],
    synced_ft_keys: set[str],
    retry_sec: int,
    dry_run: bool,
    remaining_watch_min: float,
) -> dict:
    now_utc = datetime.now(timezone.utc)
    st1, d1, err1 = _hkjc_post(gql_url, "allMatchList", all_list_q, {})
    if st1 != 200 or d1 is None:
        return {
            "http_status": st1,
            "error": err1 or f"HTTP {st1}",
            "all_matches": 0,
            "chl_total": 0,
            "big5_inplay": 0,
            "big5_1h_ht": 0,
            "big5_halftime": 0,
            "big5_upcoming_watch": 0,
            "saved_cnt": 0,
            "saved_labels": [],
            "should_keep_watching": False,
            "has_live_1h_ht": False,
        }

    all_matches = d1.get("matches") or []
    chl_total = 0
    big5_inplay = 0
    big5_1h_ht = 0
    big5_upcoming_watch = 0
    ht_targets: list[tuple[str, dict]] = []

    for m in all_matches:
        pinfo = m.get("poolInfo") or {}
        pools = set((pinfo.get("normalPools") or []) + (pinfo.get("inplayPools") or []) + (pinfo.get("sellingPools") or []))
        if "CHL" not in pools:
            continue
        chl_total += 1
        lg_m = _resolve_big5_league(m, known_by_lg, aliases)
        if not lg_m or lg_m not in target_leagues:
            continue

        raw_h = str((m.get("homeTeam") or {}).get("name_en", "")).strip()
        raw_a = str((m.get("awayTeam") or {}).get("name_en", "")).strip()
        known_lg = known_by_lg.get(lg_m, [])
        h_canon, _ = _normalize_team(raw_h, known_lg, aliases)
        a_canon, _ = _normalize_team(raw_a, known_lg, aliases)
        dt_utc_str = _parse_utc_date(m.get("kickOffTime"))
        mk = _make_match_key(lg_m, dt_utc_str, h_canon, a_canon)
        already_logged = mk in logged_keys

        st_norm = _normalize_hkjc_status(m.get("status"))
        if st_norm in ("FIRSTHALF", "HALFTIME", "SECONDHALF"):
            big5_inplay += 1
        if st_norm in ("FIRSTHALF", "HALFTIME") and not already_logged:
            big5_1h_ht += 1
        if st_norm == "HALFTIME" and not already_logged:
            ht_targets.append((lg_m, m))
        elif st_norm == "PRE_MATCH" and not already_logged:
            ko_dt = _parse_kickoff_utc(m.get("kickOffTime"))
            if ko_dt is not None:
                mins_to_ko = (ko_dt - now_utc).total_seconds() / 60.0
                # Stay watching if this match's Half-Time (~ko + 47m) falls within remaining watch + 20m
                if -15.0 <= mins_to_ko <= max(65.0, remaining_watch_min - 35.0):
                    big5_upcoming_watch += 1

    saved_cnt = 0
    saved_labels: list[str] = []
    if ht_targets:
        ht_ids = [str(m["id"]) for _, m in ht_targets if m.get("id")]
        lg_by_id = {str(m["id"]): lg_m for lg_m, m in ht_targets if m.get("id")}
        detail_by_id: dict[str, dict] = {}
        for attempt in (1, 2):
            st2, d2, err2 = _hkjc_post(gql_url, "matchList", chl_q, _build_chl_vars(ht_ids))
            if st2 != 200 or d2 is None:
                print(f"[HT-HKJC] matchList attempt {attempt} failed (HTTP {st2}: {err2})")
                break
            for dm in (d2.get("matches") or []):
                mid = str(dm.get("id") or "")
                if mid:
                    detail_by_id[mid] = dm
            missing_odds_ids = [
                mid for mid in ht_ids
                if mid not in detail_by_id or _extract_chl_odds(detail_by_id[mid])[0] is None
            ]
            if not missing_odds_ids or attempt == 2 or retry_sec <= 0:
                break
            print(f"[HT-HKJC] {len(missing_odds_ids)} HALFTIME match(es) suspended — retrying in {retry_sec}s...")
            time.sleep(retry_sec)

        now_iso = datetime.now(timezone.utc).isoformat()
        hdrs_upsert = _sb_headers(sb_key, prefer="resolution=merge-duplicates,return=minimal")
        for mid in ht_ids:
            dm = detail_by_id.get(mid)
            if not dm:
                continue
            lg_m = lg_by_id[mid]
            ln, ov, un = _extract_chl_odds(dm)
            if ln is None or (ov is None and un is None):
                continue

            raw_h = str((dm.get("homeTeam") or {}).get("name_en", "")).strip()
            raw_a = str((dm.get("awayTeam") or {}).get("name_en", "")).strip()
            known_lg = known_by_lg.get(lg_m, [])
            h_canon, _ = _normalize_team(raw_h, known_lg, aliases)
            a_canon, _ = _normalize_team(raw_a, known_lg, aliases)
            dt_utc = _parse_utc_date(dm.get("kickOffTime"))
            mk = _make_match_key(lg_m, dt_utc, h_canon, a_canon)
            if mk in logged_keys:
                continue

            rr = dm.get("runningResult") or {}
            rh_g = _to_opt_int(rr.get("homeScore"))
            ra_g = _to_opt_int(rr.get("awayScore"))
            rh_c = _to_opt_int(rr.get("homeCorner"))
            ra_c = _to_opt_int(rr.get("awayCorner"))

            body: dict[str, object] = {
                "match_key": mk,
                "league": lg_m,
                "match_date_utc": dt_utc,
                "home_team": h_canon,
                "away_team": a_canon,
                "snapshot_period": "HALF_TIME",
                "snapshot_minute": 45,
                "ht_hkjc_line": float(ln),
                "ht_hkjc_over": float(ov) if ov is not None else None,
                "ht_hkjc_under": float(un) if un is not None else None,
                "live_notes": "Auto-Watcher HKJC HT",
                "hkjc_logged": True,
                "logged_at_utc": now_iso,
                "updated_at_utc": now_iso,
            }
            if mk not in synced_ft_keys:
                body["match_period"] = "HALFTIME"
                if rh_g is not None and ra_g is not None:
                    body["ht_home_goals"] = rh_g
                    body["ht_away_goals"] = ra_g
                if rh_c is not None and ra_c is not None:
                    body["ht_home_corners"] = rh_c
                    body["ht_away_corners"] = ra_c
                anc = anchors_by_match.get((lg_m, h_canon, a_canon))
                if anc:
                    for ak, av in anc.items():
                        if av is not None:
                            body[ak] = av

            lbl = f"{lg_m} {h_canon} vs {a_canon} ({rh_g}-{ra_g}, C={rh_c}-{ra_c}, HKJC {ln} O{ov}/U{un})"
            if dry_run:
                print(f"[DRY-RUN] Would save: {lbl}")
                saved_cnt += 1
                saved_labels.append(lbl)
                logged_keys.add(mk)
                continue

            st_u, _, err_u = _http_json(
                f"{sb_url}/rest/v1/{HT_FT_TABLE}?on_conflict=match_key",
                method="POST",
                headers=hdrs_upsert,
                payload=[body],
            )
            if st_u in (200, 201, 204):
                saved_cnt += 1
                saved_labels.append(lbl)
                logged_keys.add(mk)
                print(f"[SAVED] {lbl}")
            else:
                print(f"[WARN] Upsert failed for {mk} (HTTP {st_u}): {err_u}")

    unlogged_1h_ht_left = max(0, big5_1h_ht - saved_cnt)
    should_keep = (unlogged_1h_ht_left > 0) or (big5_upcoming_watch > 0)
    return {
        "http_status": 200,
        "error": "",
        "all_matches": len(all_matches),
        "chl_total": chl_total,
        "big5_inplay": big5_inplay,
        "big5_1h_ht": unlogged_1h_ht_left,
        "big5_halftime": len(ht_targets),
        "big5_upcoming_watch": big5_upcoming_watch,
        "saved_cnt": saved_cnt,
        "saved_labels": saved_labels,
        "should_keep_watching": should_keep,
        "has_live_1h_ht": unlogged_1h_ht_left > 0,
    }


def main() -> int:
    sb_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    sb_key = os.environ.get("SUPABASE_KEY", "").strip()
    if not sb_url or not sb_key:
        print("[ERROR] Missing SUPABASE_URL or SUPABASE_KEY.", file=sys.stderr)
        return 1

    raw_leagues = os.environ.get("HT_LEAGUES", "La Liga,Serie A,Bundesliga,EPL,Ligue 1")
    target_leagues = {x.strip() for x in raw_leagues.split(",") if x.strip()}
    retry_sec = int(os.environ.get("HKJC_SUSPENDED_RETRY_SEC", "25") or "25")
    watch_minutes = float(os.environ.get("WATCH_MINUTES", "0") or "0")
    poll_interval_sec = max(60, int(os.environ.get("POLL_INTERVAL_SEC", "180") or "180"))
    grace_minutes = 15.0
    dry_run = os.environ.get("DRY_RUN", "false").strip().lower() in ("1", "true", "yes")

    gql_url, all_list_q, chl_q, aliases = _load_constants_from_model()
    known_by_lg, anchors_by_match, logged_keys, synced_ft_keys, initial_logged = _load_supabase_context(sb_url, sb_key)

    start_mono = time.monotonic()
    total_saved = 0
    all_saved_labels: list[str] = []
    polls = 0
    last_res: dict = {}

    while True:
        polls += 1
        elapsed_min = (time.monotonic() - start_mono) / 60.0
        rem_min = max(0.0, watch_minutes - elapsed_min)

        res = _poll_once(
            sb_url=sb_url,
            sb_key=sb_key,
            gql_url=gql_url,
            all_list_q=all_list_q,
            chl_q=chl_q,
            aliases=aliases,
            target_leagues=target_leagues,
            known_by_lg=known_by_lg,
            anchors_by_match=anchors_by_match,
            logged_keys=logged_keys,
            synced_ft_keys=synced_ft_keys,
            retry_sec=retry_sec,
            dry_run=dry_run,
            remaining_watch_min=rem_min,
        )
        last_res = res
        total_saved += res["saved_cnt"]
        all_saved_labels.extend(res["saved_labels"])

        now_str = datetime.now(HKT_TZ).strftime("%Y-%m-%d %H:%M HKT")
        print(
            f"[HT-HKJC #{polls}] {now_str} | HTTP {res['http_status']} | "
            f"all={res['all_matches']}, chl={res['chl_total']}, big5_inplay={res['big5_inplay']}, "
            f"unlogged_1h_ht={res['big5_1h_ht']}, upcoming_watch={res['big5_upcoming_watch']}, "
            f"saved={res['saved_cnt']} (run_total={total_saved}, db_logged={initial_logged + total_saved}/100)"
            + (f" | err={res['error']}" if res["error"] else "")
        )

        # Save heartbeat on poll #1 or whenever new snapshots are captured
        if not dry_run and (polls == 1 or res["saved_cnt"] > 0):
            _save_poller_heartbeat(sb_url, sb_key, {
                "http_status": res["http_status"],
                "error": res["error"],
                "all_matches": res["all_matches"],
                "chl_total": res["chl_total"],
                "big5_inplay": res["big5_inplay"],
                "big5_upcoming_watch": res["big5_upcoming_watch"],
                "saved_this_run": total_saved,
                "saved_labels": all_saved_labels[-10:],
                "total_logged": initial_logged + total_saved,
                "polls_in_run": polls,
                "watch_minutes": watch_minutes,
            })

        if res["http_status"] != 200 or watch_minutes <= 0:
            break
        if not res["should_keep_watching"]:
            print("[HT-HKJC] No unlogged Big Five matches live or reaching HT in this window -> clean exit.")
            break
        elapsed_after = (time.monotonic() - start_mono) / 60.0
        max_allowed = watch_minutes + (grace_minutes if res["has_live_1h_ht"] else 0.0)
        if elapsed_after >= max_allowed:
            print(f"[HT-HKJC] Reached watch window ({elapsed_after:.1f}m) -> handing off to next session.")
            break

        time.sleep(poll_interval_sec)

    # Final heartbeat update at session exit
    if not dry_run and polls > 1 and last_res:
        _save_poller_heartbeat(sb_url, sb_key, {
            "http_status": last_res.get("http_status"),
            "error": last_res.get("error", ""),
            "all_matches": last_res.get("all_matches", 0),
            "chl_total": last_res.get("chl_total", 0),
            "big5_inplay": last_res.get("big5_inplay", 0),
            "big5_upcoming_watch": last_res.get("big5_upcoming_watch", 0),
            "saved_this_run": total_saved,
            "saved_labels": all_saved_labels[-10:],
            "total_logged": initial_logged + total_saved,
            "polls_in_run": polls,
            "watch_minutes": watch_minutes,
        })

    summary_lines = [
        f"### HKJC Live Half-Time Watcher Summary ({datetime.now(HKT_TZ).strftime('%Y-%m-%d %H:%M HKT')})",
        f"- **HKJC HTTP Status:** `{last_res.get('http_status')}` {('(' + last_res['error'] + ')') if last_res.get('error') else 'OK'}",
        f"- **Polls Run:** `{polls}` | **Matches on HKJC:** `{last_res.get('all_matches', 0)}` (`{last_res.get('chl_total', 0)}` CHL)",
        f"- **Big Five Saved This Run:** `{total_saved}` | **Total Logged:** `{initial_logged + total_saved} / 100`",
    ]
    for sl in all_saved_labels:
        summary_lines.append(f"  - {sl}")
    _write_step_summary(summary_lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
