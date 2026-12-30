import os
import sys

import numpy as np
import pandas as pd

from db import (
    _get_supabase_creds,
    get_logged_auto_match_keys,
    insert_bets,
    load_bets,
    load_hkjc_prematch_cache,
    load_scan_snapshot,
    make_match_key,
    save_hkjc_prematch_cache,
    save_scan_snapshot,
    update_bet,
)
from model import (
    HKT_TZ,
    LEAGUE_CONFIG,
    evaluate_holdout_play_worth,
    extract_tg_sup,
    fetch_all_football_data,
    fetch_event_corners_odds,
    fetch_hkjc_corners_beta,
    fetch_latest_results_fresh,
    fetch_upcoming_fixtures_and_odds,
    find_espn_result_for_bet,
    find_match_result_for_bet,
    get_team_venue_shots,
    get_team_venue_stats,
    normalize_team_name,
    now_hkt,
    pick_best_corner_play,
    train_polyu_bundle,
)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "y", "on")


def _get_odds_api_key() -> str:
    env_key = os.environ.get("ODDS_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st
        return str(st.secrets.get("ODDS_API_KEY", "")).strip()
    except Exception:
        return ""


def _parse_remaining(val) -> int | None:
    if val is None:
        return None
    try:
        return int(float(str(val).strip()))
    except Exception:
        return None


def settle_pending_bets(existing_df: pd.DataFrame) -> int:
    if existing_df.empty:
        print("[SETTLE] No bets in ledger.")
        return 0
    pending = existing_df[existing_df["status"] == "Pending"]
    if pending.empty:
        print("[SETTLE] 0 pending bets.")
        return 0

    leagues_needed = [lg for lg in pending["league"].dropna().unique().tolist() if lg in LEAGUE_CONFIG]
    results_by_league = {lg: fetch_latest_results_fresh(lg) for lg in leagues_needed}
    espn_cache = {}

    settled = 0
    for _, row in pending.iterrows():
        res_df = results_by_league.get(row["league"], pd.DataFrame())
        src = "football-data"
        updates = find_match_result_for_bet(row, res_df)
        if not updates:
            updates = find_espn_result_for_bet(row, espn_cache=espn_cache)
            src = "ESPN"
        if updates:
            ok, msg = update_bet(int(row["id"]), updates)
            if ok:
                settled += 1
                print(
                    f"[SETTLE:{src}] #{row['id']} {row['home_team']} vs {row['away_team']} -> "
                    f"{updates['status']} ({updates['actual_total_corners']} corners)"
                )
            else:
                print(f"[SETTLE:{src}] Failed #{row['id']}: {msg}")
    print(f"[SETTLE] Settled {settled} / {len(pending)} pending bet(s).")
    return settled


def main() -> int:
    url, key = _get_supabase_creds()
    if not url or not key:
        print("[ERROR] Missing SUPABASE_URL / SUPABASE_KEY.")
        return 1

    api_key = _get_odds_api_key()
    if not api_key:
        print("[ERROR] Missing ODDS_API_KEY.")
        return 1

    min_ev = _env_float("MIN_EV_PCT", 3.0)
    min_prob = _env_float("MIN_MODEL_PROB", 0.40)
    flat_unit = _env_float("FLAT_UNIT", 100.0)
    bankroll = _env_float("BANKROLL", 2000.0)
    sizing_mode = os.environ.get("SIZING_MODE", "EV Tiers").strip() or "EV Tiers"
    regions = os.environ.get("CORNER_REGIONS", "eu").strip() or "eu"
    win_min_h = _env_float("WIN_MIN_HOURS", 1.0)
    win_max_h = _env_float("WIN_MAX_HOURS", 25.0)
    skip_red = _env_bool("SKIP_LOW_SIGNAL_LEAGUES", True)
    scan_corners_in_daily = _env_bool("SCAN_CORNERS_IN_DAILY_JOB", False)

    # Hard credit-protection guardrails
    max_event_calls = _env_int("MAX_EVENT_CALLS_PER_RUN", 25)
    min_remaining_credits = _env_int("MIN_REMAINING_CREDITS", 50)

    leagues_env = os.environ.get("LEAGUES", "").strip()
    target_leagues = (
        [x.strip() for x in leagues_env.split(",") if x.strip() in LEAGUE_CONFIG]
        if leagues_env
        else list(LEAGUE_CONFIG.keys())
    )
    # Cache up to 14 days of upcoming fixtures for Tab 1 (0 extra API credits — Odds API returns all
    # upcoming events in the same 2-credit call), while corner-odds scans still enforce WIN_MIN/MAX_HOURS.
    days_ahead = max(14, int(np.ceil(win_max_h / 24.0)) + 1)

    now_local = now_hkt()
    run_ts = now_local.strftime("%Y-%m-%d %H:%M HKT")
    print(
        f"[BOOT] {run_ts} | Leagues={target_leagues} | scan_corners={scan_corners_in_daily} | "
        f"Window={win_min_h:.1f}h-{win_max_h:.1f}h | "
        f"Caps: max_events={max_event_calls}, min_credits={min_remaining_credits}"
    )

    existing_df, load_err = load_bets()
    if load_err:
        print(f"[WARN] {load_err}")

    settled_cnt = settle_pending_bets(existing_df)
    if settled_cnt > 0:
        existing_df, _ = load_bets()

    logged_auto_keys = get_logged_auto_match_keys(existing_df)

    raw_fn = getattr(fetch_all_football_data, "__wrapped__", fetch_all_football_data)
    train_fn = getattr(train_polyu_bundle, "__wrapped__", train_polyu_bundle)

    raw_df, notes = raw_fn()
    print("[DATA]", " | ".join(notes))
    if raw_df.empty:
        print("[ERROR] Empty historical dataset.")
        return 1

    bundle = train_fn(raw_df, len(raw_df), str(raw_df["Date"].max()))
    model = bundle["prod_model"]
    encoder = bundle["prod_encoder"]
    team_stats = bundle["team_stats"]
    league_defaults = bundle["league_defaults"]
    league_quality = bundle["league_quality"]

    to_insert = []
    fixtures_by_league = {}
    snapshot_rows = []
    event_calls_used = 0
    last_rem = None
    quota_halted = False

    for lg in target_leagues:
        if quota_halted:
            break

        lg_q = league_quality.get(lg, {})
        if skip_red and lg_q.get("tier") == "red":
            print(f"[SKIP] {lg}: {lg_q.get('badge', 'Low-Signal')} (SKIP_LOW_SIGNAL_LEAGUES=true)")
            continue

        if last_rem is not None and last_rem <= min_remaining_credits:
            print(f"[STOP] Credits remaining ({last_rem}) <= safety floor ({min_remaining_credits}). Halting scan.")
            quota_halted = True
            break

        fixtures, meta = fetch_upcoming_fixtures_and_odds(lg, api_key, team_stats, days_ahead=days_ahead)
        rem_parsed = _parse_remaining(meta.get("remaining"))
        if rem_parsed is not None:
            last_rem = rem_parsed
        if meta.get("error"):
            print(f"[ERROR] {lg} fixtures: {meta['error']}")
            continue

        fixtures_by_league[lg] = fixtures

        if not scan_corners_in_daily:
            print(f"[CACHE-ONLY] {lg}: cached {len(fixtures)} upcoming fixture(s) (near-closing scanner handles corner bets).")
            continue

        eligible = []
        skipped_logged = 0
        for fx in fixtures:
            mk = make_match_key(lg, fx["match_date"], fx["home_team"], fx["away_team"])
            ko_dt = pd.to_datetime(fx["kickoff_hkt"], errors="coerce")
            if pd.isna(ko_dt):
                continue
            if ko_dt.tzinfo is None:
                ko_dt = ko_dt.tz_localize(HKT_TZ)
            hrs_away = (ko_dt.to_pydatetime() - now_local).total_seconds() / 3600.0
            if win_min_h <= hrs_away <= win_max_h:
                if mk in logged_auto_keys:
                    skipped_logged += 1
                else:
                    eligible.append((fx, mk, hrs_away))

        print(f"[SCAN] {lg}: {len(eligible)} eligible, {skipped_logged} already logged (0 credits)")

        for fx, mk, hrs_away in eligible:
            if event_calls_used >= max_event_calls:
                print(f"[STOP] Reached MAX_EVENT_CALLS_PER_RUN ({max_event_calls}).")
                quota_halted = True
                break
            if last_rem is not None and last_rem <= min_remaining_credits:
                print(f"[STOP] Credits remaining ({last_rem}) <= safety floor ({min_remaining_credits}).")
                quota_halted = True
                break

            h_team, a_team = fx["home_team"], fx["away_team"]
            c_data, c_meta = fetch_event_corners_odds(lg, fx["event_id"], api_key, regions=regions)
            event_calls_used += 1
            rem_parsed = _parse_remaining(c_meta.get("remaining"))
            if rem_parsed is not None:
                last_rem = rem_parsed

            tg, sup = extract_tg_sup(
                [fx["odds_h"], fx["odds_d"], fx["odds_a"]],
                [fx["odds_o"], fx["odds_u"]],
                goal_line=fx["goal_line"],
            )
            h_for, h_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, lg, h_team, side="H")
            a_for, a_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, lg, a_team, side="A")
            hs_for, hs_ag = get_team_venue_shots(team_stats, league_defaults, lg, h_team, side="H")
            as_for, as_ag = get_team_venue_shots(team_stats, league_defaults, lg, a_team, side="A")
            pred = model.predict_fixture(
                encoder, lg, tg, sup, h_for, h_ag, a_for, a_ag,
                home_shots_for=hs_for, home_shots_ag=hs_ag,
                away_shots_for=as_for, away_shots_ag=as_ag,
                league_defaults=league_defaults,
            )

            base_snap = {
                "match_key": mk,
                "league": lg,
                "match_date": fx["match_date"],
                "kickoff_hkt": fx["kickoff_hkt"],
                "home_team": h_team,
                "away_team": a_team,
                "tg": round(tg, 2),
                "sup": round(sup, 2),
                "mu_home": round(pred["mu_home"], 2),
                "mu_away": round(pred["mu_away"], 2),
                "mu_total": round(pred["mu_total"], 2),
                "kappa": round(pred["kappa"], 2),
                "kappa_team": round(pred.get("kappa_team", 12.0), 2),
                "odds_h": fx.get("odds_h"),
                "odds_d": fx.get("odds_d"),
                "odds_a": fx.get("odds_a"),
                "odds_o": fx.get("odds_o"),
                "odds_u": fx.get("odds_u"),
                "goal_line": fx.get("goal_line"),
                "corner_lines": c_data.get("lines", {}) if c_data else {},
                "best_play": None,
                "decision": "NO_ODDS" if (c_meta.get("error") or not c_data) else "PASS",
            }

            if c_meta.get("error") or not c_data:
                print(f"  - {h_team} vs {a_team}: {c_meta.get('error') or 'no corner odds'}")
                snapshot_rows.append(base_snap)
                continue

            play = pick_best_corner_play(
                pred["mu_total"],
                pred["kappa"],
                c_data["lines"],
                min_ev_threshold=min_ev,
                flat_unit=flat_unit,
                bankroll=bankroll,
                sizing_mode=sizing_mode,
                min_model_prob=min_prob,
            )
            if not play:
                print(f"  - {h_team} vs {a_team}: PASS (Exp {pred['mu_total']:.2f}, κ̂ {pred['kappa']:.1f})")
                snapshot_rows.append(base_snap)
                continue

            ho_auto = evaluate_holdout_play_worth(
                bundle,
                lg,
                play["line"],
                play["bet_side"],
                play["model_prob"] / 100.0,
                offered_odds=play["odds"],
                vig_margin=0.05,
            )
            base_snap["best_play"] = play
            base_snap["holdout_worth"] = ho_auto["worth_short"]
            base_snap["decision"] = "LOG"
            snapshot_rows.append(base_snap)

            to_insert.append({
                "bet_source": "auto_pinnacle",
                "match_key": mk,
                "match_date": fx["match_date"],
                "kickoff_hkt": fx["kickoff_hkt"],
                "league": lg,
                "home_team": h_team,
                "away_team": a_team,
                "bet_side": play["bet_side"],
                "line": play["line"],
                "odds": play["odds"],
                "model_exp_corners": round(pred["mu_total"], 2),
                "model_prob": play["model_prob"],
                "model_ev_pct": play["model_ev_pct"],
                "tg": round(tg, 2),
                "sup": round(sup, 2),
                "confidence_tier": play["confidence_tier"],
                "kelly_pct": play["kelly_pct"],
                "flat_stake": play["flat_stake"],
                "conf_stake": play["conf_stake"],
                "status": "Pending",
                "notes": (
                    f"Auto-Cron ({play['source']}, {hrs_away:.1f}h pre-KO) [Prod HC+AC] | "
                    f"H {pred['mu_home']:.2f}/A {pred['mu_away']:.2f} | κ̂={pred['kappa']:.1f} | {ho_auto['worth_short']}"
                ),
            })
            print(
                f"  + LOG {h_team} vs {a_team}: {play['bet_side']} {play['line']} @ {play['odds']:.2f} "
                f"({play['model_ev_pct']:+.2f}% EV, P={play['model_prob']:.1f}%, {ho_auto['worth_short']})"
            )

    if to_insert:
        cnt, msg = insert_bets(to_insert)
        print(f"[INSERT] {msg} (count={cnt})")
    else:
        print("[INSERT] No new +EV auto bets triggered.")

    # Preserve recent corner_scans from near-closing runs when daily job runs in cache-only mode
    merged_corner_scans: list[dict] = []
    cutoff_keep = (now_local.date() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    if not scan_corners_in_daily:
        prev_snap, _ = load_scan_snapshot()
        prev_payload = (prev_snap or {}).get("payload")
        if isinstance(prev_payload, dict) and isinstance(prev_payload.get("corner_scans"), list):
            for sc in prev_payload["corner_scans"]:
                if isinstance(sc, dict):
                    md = str(sc.get("match_date") or "")[:10]
                    if not md or md >= cutoff_keep:
                        merged_corner_scans.append(sc)
    else:
        merged_corner_scans = snapshot_rows

    snapshot_payload = {
        "fixtures_by_league": fixtures_by_league,
        "corner_scans": merged_corner_scans,
    }
    ok_snap, snap_msg = save_scan_snapshot(run_ts, snapshot_payload, credits_remaining=last_rem)
    print(f"[CACHE] {snap_msg} (ok={ok_snap})")

    # Best-effort pre-match HKJC CHL snapshot (0 API credits) so pre-match odds stay frozen after kickoff
    try:
        hkjc_rows, hkjc_msg = fetch_hkjc_corners_beta(preevent_only=True)
        if hkjc_rows:
            pm_cache = load_hkjc_prematch_cache()
            matched_pm = 0
            for lg, fx_list in fixtures_by_league.items():
                known_lg = list(team_stats.get(lg, {}).keys())
                fx_map = {}
                for fx in fx_list:
                    fx_map.setdefault((fx["home_team"], fx["away_team"]), []).append(fx)
                for r_hk in hkjc_rows:
                    hn, _ = normalize_team_name(r_hk.get("raw_home", r_hk.get("home", "")), known_lg)
                    an, _ = normalize_team_name(r_hk.get("raw_away", r_hk.get("away", "")), known_lg)
                    cands = fx_map.get((hn, an), [])
                    if not cands:
                        continue
                    tfx = cands[0]
                    mk_pm = make_match_key(lg, tfx["match_date"], tfx["home_team"], tfx["away_team"])
                    pm_cache[mk_pm] = {
                        "line": float(r_hk["hkjc_line"]),
                        "over": float(r_hk["hkjc_over"]) if r_hk.get("hkjc_over") else None,
                        "under": float(r_hk["hkjc_under"]) if r_hk.get("hkjc_under") else None,
                        "match_date": tfx["match_date"],
                        "updated_hkt": run_ts,
                    }
                    matched_pm += 1
            if matched_pm > 0:
                ok_pm, pm_msg = save_hkjc_prematch_cache(pm_cache, run_ts)
                print(f"[HKJC PREMATCH] {pm_msg} (matched={matched_pm}, ok={ok_pm})")
            else:
                print(f"[HKJC PREMATCH] {hkjc_msg} (0 matched to upcoming Big Five)")
        else:
            print(f"[HKJC PREMATCH] Skipped: {hkjc_msg}")
    except Exception as e:
        print(f"[HKJC PREMATCH] Optional fetch skipped: {e}")
    print(f"[QUOTA] Event API calls used this run: {event_calls_used}/{max_event_calls} | Credits remaining: {last_rem}")
    if not ok_snap:
        print(
            "[ERROR] Daily cache snapshot failed to save to Supabase! "
            "Verify the `fixture_scan_cache` table exists (id TEXT PRIMARY KEY, scanned_at_hkt TEXT, "
            "credits_remaining INT, payload JSONB) and RLS/key permissions allow upsert.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
