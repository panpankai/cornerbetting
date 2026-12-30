from __future__ import annotations

import sys

import pandas as pd

from db import (
    _get_supabase_creds,
    load_hkjc_prematch_cache,
    load_scan_snapshot,
    make_match_key,
    save_hkjc_prematch_cache,
)
from model import (
    fetch_hkjc_corners_beta,
    normalize_team_name,
    now_hkt,
)


def main() -> int:
    url, key = _get_supabase_creds()
    if not url or not key:
        print("[ERROR] Missing SUPABASE_URL or SUPABASE_KEY.", file=sys.stderr)
        return 1

    run_ts = now_hkt().strftime("%Y-%m-%d %H:%M HKT")
    hkjc_rows, hkjc_msg = fetch_hkjc_corners_beta(preevent_only=True)
    print(f"[HKJC SNAPSHOT] {run_ts} | {hkjc_msg}")
    if not hkjc_rows:
        # Don't fail workflow if HKJC simply has 0 pre-event CHL matches right now (or temporary WAF block)
        return 0

    snap, snap_err = load_scan_snapshot()
    if snap_err:
        print(f"[WARN] Could not read daily fixture cache: {snap_err}")
    payload = (snap or {}).get("payload") or {}
    fixtures_by_league = payload.get("fixtures_by_league") if isinstance(payload, dict) else {}
    if not isinstance(fixtures_by_league, dict):
        fixtures_by_league = {}

    pm_cache = load_hkjc_prematch_cache()
    matched_fx = 0
    saved_raw = 0

    # 1. Match directly against cached Big Five fixtures for exact match_key alignment
    for lg, fx_list in fixtures_by_league.items():
        if not isinstance(fx_list, list) or not fx_list:
            continue
        known_teams = sorted({
            t for fx in fx_list if isinstance(fx, dict)
            for t in (fx.get("home_team"), fx.get("away_team")) if t
        })
        fx_map: dict[tuple[str, str], list[dict]] = {}
        for fx in fx_list:
            if isinstance(fx, dict) and fx.get("home_team") and fx.get("away_team"):
                fx_map.setdefault((fx["home_team"], fx["away_team"]), []).append(fx)

        for row in hkjc_rows:
            hn, _ = normalize_team_name(row.get("raw_home", row.get("home", "")), known_teams)
            an, _ = normalize_team_name(row.get("raw_away", row.get("away", "")), known_teams)
            cands = fx_map.get((hn, an), [])
            if not cands:
                continue
            tfx = cands[0]
            mk = make_match_key(lg, tfx["match_date"], tfx["home_team"], tfx["away_team"])
            over_v = float(row["hkjc_over"]) if row.get("hkjc_over") else None
            under_v = float(row["hkjc_under"]) if row.get("hkjc_under") else None
            if over_v is None and under_v is None:
                continue
            pm_cache[mk] = {
                "line": float(row["hkjc_line"]),
                "over": over_v,
                "under": under_v,
                "match_date": tfx["match_date"],
                "home_team": tfx["home_team"],
                "away_team": tfx["away_team"],
                "league": lg,
                "updated_hkt": run_ts,
            }
            matched_fx += 1

    # 2. Also store fallback keys by (HKT date, normalized home, normalized away) for any PREEVENT CHL match
    #    not yet present in fixtures_by_league
    for row in hkjc_rows:
        ko_raw = str(row.get("kickoff_time") or "")
        hkt_date = ko_raw[:10] if len(ko_raw) >= 10 else now_hkt().strftime("%Y-%m-%d")
        hn = str(row.get("home") or row.get("raw_home") or "").strip()
        an = str(row.get("away") or row.get("raw_away") or "").strip()
        over_v = float(row["hkjc_over"]) if row.get("hkjc_over") else None
        under_v = float(row["hkjc_under"]) if row.get("hkjc_under") else None
        if not hn or not an or (over_v is None and under_v is None):
            continue
        raw_mk = f"raw|{hkt_date}|{hn.lower()}|{an.lower()}"
        pm_cache[raw_mk] = {
            "line": float(row["hkjc_line"]),
            "over": over_v,
            "under": under_v,
            "match_date": hkt_date,
            "home_team": hn,
            "away_team": an,
            "updated_hkt": run_ts,
        }
        saved_raw += 1

    ok, msg = save_hkjc_prematch_cache(pm_cache, run_ts)
    print(f"[HKJC SNAPSHOT] {msg} (matched_big5={matched_fx}, raw_preevent={saved_raw}, ok={ok})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
