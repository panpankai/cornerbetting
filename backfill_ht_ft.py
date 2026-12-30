import os
import sys
import time
from datetime import timedelta

import pandas as pd

from db import _get_supabase_creds, make_match_key
from ht_ft import (
    fetch_espn_match_ht_ft,
    fetch_espn_scoreboard_events,
    get_synced_ft_match_keys,
    load_ht_ft_stats,
    upsert_ht_ft_stats_from_sync,
)
from model import (
    LEAGUE_CONFIG,
    _espn_team_matches,
    fetch_all_football_data,
    normalize_team_name,
    now_hkt,
    train_polyu_bundle,
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _build_eval_anchor_index(eval_df: pd.DataFrame) -> dict:
    """
    Index strictly causal walk-forward predictions from Train (50%) + Holdout (20%)
    so historical HT/FT rows receive point-in-time pre-match anchors (ZERO leakage).
    """
    idx = {}
    if eval_df.empty:
        return idx
    for row in eval_df.itertuples(index=False):
        key = (str(row.league), str(row.date))
        idx.setdefault(key, []).append({
            "home": str(row.home),
            "away": str(row.away),
            "mu": float(row.pred_lambda),
            "kappa": float(row.pred_kappa),
        })
    return idx


def _lookup_anchor(anchor_idx: dict, league: str, match_date_utc: str, home: str, away: str) -> dict:
    dt = pd.to_datetime(match_date_utc, errors="coerce")
    if pd.isna(dt):
        return {}
    for offset in (0, -1, 1):
        d_str = (dt + pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
        for cand in anchor_idx.get((league, d_str), []):
            if _espn_team_matches(cand["home"], home) and _espn_team_matches(cand["away"], away):
                return {
                    "pre_match_mu": round(cand["mu"], 3),
                    "pre_match_kappa": round(cand["kappa"], 2),
                    "anchor_source": "eval_walk_forward",
                }
    return {}


def main() -> int:
    url, key = _get_supabase_creds()
    if not url or not key:
        print("[ERROR] Missing SUPABASE_URL / SUPABASE_KEY.")
        return 1

    days_back = _env_int("BACKFILL_DAYS_BACK", 3)
    max_matches = _env_int("MAX_MATCHES_PER_RUN", 120)
    sleep_sec = float(os.environ.get("ESPN_SLEEP_SEC", "0.30") or "0.30")

    leagues_env = os.environ.get("HT_LEAGUES", "Bundesliga,La Liga,Serie A,EPL").strip()
    target_leagues = [x.strip() for x in leagues_env.split(",") if x.strip() in LEAGUE_CONFIG]

    print(
        f"[HT-FT SYNC] Leagues={target_leagues} | days_back={days_back} | "
        f"max_matches={max_matches} | sleep={sleep_sec}s"
    )

    df_existing, load_err = load_ht_ft_stats(limit=5000)
    if load_err:
        print(
            f"[ERROR] Could not read `match_ht_ft_stats`: {load_err}\n"
            "Run `match_ht_ft_stats_schema.sql` in Supabase SQL Editor first.",
            file=sys.stderr,
        )
        return 1

    synced_keys = get_synced_ft_match_keys(df_existing)
    all_existing_keys = set(df_existing["match_key"].astype(str).tolist()) if (not df_existing.empty and "match_key" in df_existing.columns) else set()
    print(f"[HT-FT SYNC] Existing rows={len(all_existing_keys)} | ft_stats_synced={len(synced_keys)}")

    # Build point-in-time walk-forward anchor lookup from football-data.co.uk + causal bundle
    raw_fn = getattr(fetch_all_football_data, "__wrapped__", fetch_all_football_data)
    train_fn = getattr(train_polyu_bundle, "__wrapped__", train_polyu_bundle)
    raw_df, _ = raw_fn()
    team_stats = {}
    anchor_idx = {}
    if not raw_df.empty:
        bundle = train_fn(raw_df, len(raw_df), str(raw_df["Date"].max()))
        team_stats = bundle["team_stats"]
        anchor_idx = _build_eval_anchor_index(bundle["eval_predictions"])
        print(f"[HT-FT SYNC] Walk-forward anchor index ready ({len(bundle['eval_predictions'])} historical rows).")

    today_utc = now_hkt().date()
    records = []
    verified_cnt = 0
    unverified_cnt = 0
    skipped_synced = 0

    for d_off in range(0, days_back + 1):
        if len(records) >= max_matches:
            break
        ymd = (today_utc - timedelta(days=d_off)).strftime("%Y%m%d")
        date_iso = (today_utc - timedelta(days=d_off)).strftime("%Y-%m-%d")

        for lg in target_leagues:
            if len(records) >= max_matches:
                break
            known_teams = list(team_stats.get(lg, {}).keys())
            events = fetch_espn_scoreboard_events(lg, ymd)
            for ev in events:
                if len(records) >= max_matches:
                    break
                comp = (ev.get("competitions") or [{}])[0]
                st_type = (comp.get("status") or {}).get("type") or {}
                st_name = str(st_type.get("name", "")).upper()
                if not st_type.get("completed") or st_name not in ("STATUS_FULL_TIME", "STATUS_FINAL_AET", "STATUS_FINAL_PEN"):
                    continue

                competitors = comp.get("competitors") or []
                h_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                a_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                if not h_c or not a_c:
                    continue

                h_disp = str((h_c.get("team") or {}).get("displayName", "")).strip()
                a_disp = str((a_c.get("team") or {}).get("displayName", "")).strip()
                h_norm, _ = normalize_team_name(h_disp, known_teams)
                a_norm, _ = normalize_team_name(a_disp, known_teams)
                ev_date = str(ev.get("date") or date_iso)[:10]
                mk = make_match_key(lg, ev_date, h_norm, a_norm)

                if mk in synced_keys:
                    skipped_synced += 1
                    continue

                rec = fetch_espn_match_ht_ft(lg, str(ev.get("id", "")), known_teams=known_teams)
                time.sleep(sleep_sec)
                if not rec or not rec.get("ft_stats_synced"):
                    continue

                anchor = _lookup_anchor(anchor_idx, lg, rec["match_date_utc"], rec["home_team"], rec["away_team"])
                rec.update(anchor)

                if rec.get("split_verified"):
                    verified_cnt += 1
                else:
                    unverified_cnt += 1

                records.append(rec)
                synced_keys.add(rec["match_key"])

                if len(records) % 20 == 0:
                    print(f"  ... fetched {len(records)} match(es) so far (verified={verified_cnt})")

    print(
        f"[HT-FT SYNC] Fetched={len(records)} (split_verified={verified_cnt}, unverified={unverified_cnt}, "
        f"skipped_already_synced={skipped_synced})"
    )

    if records:
        cnt, msg = upsert_ht_ft_stats_from_sync(records, existing_keys=all_existing_keys)
        print(f"[UPSERT] {msg} (count={cnt})")
        if cnt == 0:
            return 1
    else:
        print("[UPSERT] Nothing new to upsert.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
