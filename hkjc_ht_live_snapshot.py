"""
Zero-dependency (Python 3 stdlib only) live HKJC Half-Time Corner Hi/Lo (CHL) snapshot poller.

Runs in ~5-8 seconds on ubuntu-latest without pip install (0 Odds API credits):
  1. Loads canonical TEAM_NAME_ALIASES + verbatim HKJC GraphQL queries from model.py via AST.
  2. Calls HKJC allMatchList -> filters to Big Five matches currently in HALFTIME.
  3. Pulls live CHL High/Low odds for those HALFTIME matches (retries once after 25s if odds
     are briefly suspended right after the 45' whistle).
  4. Matches canonical team names against Supabase fixture_scan_cache + TEAM_NAME_ALIASES so
     match_key matches backfill_ht_ft.py (ESPN) 100% identically.
  5. Non-destructively upserts into Supabase `match_ht_ft_stats` (`hkjc_logged = true`), never
     overwriting already-logged HKJC snapshots or synced ESPN FT stats.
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
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

HT_FT_TABLE = "match_ht_ft_stats"
SCAN_CACHE_TABLE = "fixture_scan_cache"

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

    # Even without known_teams list, map alias if present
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
            body = e.read().decode("utf-8", errors="replace")[:220]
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
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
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

    # Never misclassify an explicit non-Big-Five competition (e.g. ED1 Championship, SF2, FF2, Cups)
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


def _parse_utc_date(kickoff_str: str | None) -> str:
    raw = str(kickoff_str or "").strip()
    if raw:
        try:
            iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            if len(raw) >= 10:
                return raw[:10]
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _load_supabase_context(sb_url: str, sb_key: str) -> tuple[dict[str, list[str]], dict[tuple[str, str, str], dict], set[str], set[str], int]:
    """
    Fetch canonical team lists + daily corner scan anchors from `fixture_scan_cache`,
    plus existing `hkjc_logged` / `ft_stats_synced` keys from `match_ht_ft_stats`.
    """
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
    # Fetch recent match_keys + canonical team names from match_ht_ft_stats so team matching stays 100% aligned with ESPN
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

    # Exact total hkjc_logged count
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


def main() -> int:
    sb_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    sb_key = os.environ.get("SUPABASE_KEY", "").strip()
    if not sb_url or not sb_key:
        print("[ERROR] Missing SUPABASE_URL or SUPABASE_KEY.", file=sys.stderr)
        return 1

    raw_leagues = os.environ.get("HT_LEAGUES", "La Liga,Serie A,Bundesliga,EPL")
    target_leagues = {x.strip() for x in raw_leagues.split(",") if x.strip()}
    retry_sec = int(os.environ.get("HKJC_SUSPENDED_RETRY_SEC", "25") or "25")
    dry_run = os.environ.get("DRY_RUN", "false").strip().lower() in ("1", "true", "yes")

    gql_url, all_list_q, chl_q, aliases = _load_constants_from_model()
    known_by_lg, anchors_by_match, logged_keys, synced_ft_keys, total_logged = _load_supabase_context(sb_url, sb_key)

    now_utc = datetime.now(timezone.utc)
    st1, d1, err1 = _hkjc_post(gql_url, "allMatchList", all_list_q, {})
    if st1 != 200 or d1 is None:
        print(f"[HT-HKJC] {now_utc.strftime('%Y-%m-%d %H:%M UTC')} | HKJC allMatchList unavailable (HTTP {st1}: {err1}) | logged={total_logged}/100")
        return 0  # Non-fatal so transient HKJC WAF/maintenance doesn't spam failure emails

    all_matches = d1.get("matches") or []
    chl_total = 0
    big5_inplay = 0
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
        st_norm = _normalize_hkjc_status(m.get("status"))
        if st_norm in ("FIRSTHALF", "HALFTIME", "SECONDHALF"):
            big5_inplay += 1
        if st_norm == "HALFTIME":
            ht_targets.append((lg_m, m))

    print(
        f"[HT-HKJC] {now_utc.strftime('%Y-%m-%d %H:%M UTC')} | "
        f"all={len(all_matches)}, chl={chl_total}, big5_inplay={big5_inplay}, "
        f"big5_halftime={len(ht_targets)} | logged={total_logged}/100"
    )

    if not ht_targets:
        return 0

    # Pull live CHL lines for Big Five HALFTIME matches (with 1 brief retry if suspended right at whistle)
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
        print(f"[HT-HKJC] {len(missing_odds_ids)} HALFTIME match(es) temporarily suspended — retrying in {retry_sec}s...")
        time.sleep(retry_sec)

    saved_cnt = 0
    skipped_logged = 0
    skipped_suspended = 0
    now_iso = datetime.now(timezone.utc).isoformat()
    hdrs_upsert = _sb_headers(sb_key, prefer="resolution=merge-duplicates,return=minimal")

    for mid in ht_ids:
        dm = detail_by_id.get(mid)
        if not dm:
            continue
        lg_m = lg_by_id[mid]
        ln, ov, un = _extract_chl_odds(dm)
        if ln is None or (ov is None and un is None):
            skipped_suspended += 1
            continue

        raw_h = str((dm.get("homeTeam") or {}).get("name_en", "")).strip()
        raw_a = str((dm.get("awayTeam") or {}).get("name_en", "")).strip()
        known_lg = known_by_lg.get(lg_m, [])
        h_canon, _ = _normalize_team(raw_h, known_lg, aliases)
        a_canon, _ = _normalize_team(raw_a, known_lg, aliases)
        dt_utc = _parse_utc_date(dm.get("kickOffTime"))
        mk = _make_match_key(lg_m, dt_utc, h_canon, a_canon)

        if mk in logged_keys:
            skipped_logged += 1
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
            "live_notes": "Auto-Cron HKJC HT",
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

        if dry_run:
            print(f"[DRY-RUN] Would save {mk}: line={ln} O={ov} U={un} score={rh_g}-{ra_g} C={rh_c}-{ra_c}")
            saved_cnt += 1
            continue

        st_u, _, err_u = _http_json(
            f"{sb_url}/rest/v1/{HT_FT_TABLE}?on_conflict=match_key",
            method="POST",
            headers=hdrs_upsert,
            payload=[body],
        )
        if st_u in (200, 201, 204):
            saved_cnt += 1
            logged_keys.add(mk)
            print(
                f"[SAVED] {mk} | Score {rh_g}-{ra_g} | 1H C {rh_c}-{ra_c} | "
                f"HKJC {ln} (O {ov} / U {un})"
            )
        else:
            print(f"[WARN] Upsert failed for {mk} (HTTP {st_u}): {err_u}")

    print(
        f"[HT-HKJC DONE] saved={saved_cnt}, skipped_already_logged={skipped_logged}, "
        f"skipped_suspended={skipped_suspended} | total_hkjc_logged={total_logged + saved_cnt}/100"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
