from __future__ import annotations

import os
import sys

import pandas as pd

from db import (
    _get_supabase_creds,
    get_logged_auto_match_keys,
    insert_bets,
    load_bets,
    load_scan_snapshot,
    make_match_key,
    save_scan_snapshot,
)
from model import (
    HKT_TZ,
    LEAGUE_CONFIG,
    PolyUNegBinCornerModel,
    calculate_ev,
    evaluate_holdout_play_worth,
    extract_tg_sup,
    fetch_all_football_data,
    fetch_event_corners_odds,
    get_team_venue_shots,
    get_team_venue_stats,
    now_hkt,
    pick_best_corner_play,
    train_polyu_bundle,
)


def pick_best_recordable_play(
    mu_total: float,
    kappa: float,
    lines_dict: dict,
    *,
    min_ev_threshold: float = 3.0,
    flat_unit: float = 100.0,
    bankroll: float = 2000.0,
    sizing_mode: str = "EV Tiers",
    min_model_prob: float = 0.40,
    record_all_scanned: bool = True,
) -> dict | None:
    """
    First look for a genuine +EV half-line play via `pick_best_corner_play`.
    When `record_all_scanned=True` and no +EV play clears `min_ev_threshold`, still return
    the best half-line candidate labeled `confidence_tier='PASS'` (`conf_stake=0.0`,
    `flat_stake=flat_unit`) so EVERY scanned Big Five match is permanently archived and
    auto-settled in Tab 3 for future rule/filter analysis.
    """
    play = pick_best_corner_play(
        mu_total,
        kappa,
        lines_dict,
        min_ev_threshold=min_ev_threshold,
        flat_unit=flat_unit,
        bankroll=bankroll,
        sizing_mode=sizing_mode,
        min_model_prob=min_model_prob,
        half_lines_only=True,
    )
    if play is not None or not record_all_scanned or not lines_dict:
        return play

    # Prefer liquid half-lines within |line - mu_total| <= 1.5, else closest half-line, else closest line
    half_cands = []
    any_cands = []
    for line_val, info in sorted(lines_dict.items()):
        ln = float(line_val)
        is_half = abs((ln - 0.5) - round(ln - 0.5)) <= 1e-6
        p_o, p_u, p_push = PolyUNegBinCornerModel.prob_ou(mu_total, kappa, ln)
        dist = abs(ln - mu_total)
        for side, prob, odds in (
            ("Over", p_o, float(info["over"])),
            ("Under", p_u, float(info["under"])),
        ):
            if odds <= 1.01:
                continue
            ev_pct = calculate_ev(prob, odds, p_push)
            cand = {
                "bet_side": side,
                "line": ln,
                "odds": odds,
                "model_prob": round(prob * 100.0, 1),
                "model_ev_pct": round(ev_pct, 2),
                "confidence_tier": "PASS",
                "kelly_pct": 0.0,
                "flat_stake": round(float(flat_unit), 2),
                "conf_stake": 0.0,
                "source": info.get("source", "EU Market"),
                "_in_band": 1 if (7.5 <= ln <= 13.5 and dist <= 1.5) else 0,
                "_ev": ev_pct,
                "_neg_dist": -dist,
            }
            if is_half:
                half_cands.append(cand)
            any_cands.append(cand)

    pool = half_cands if half_cands else any_cands
    if not pool:
        return None
    in_band = [c for c in pool if c["_in_band"] == 1]
    if in_band:
        best = max(in_band, key=lambda c: (c["_ev"], c["_neg_dist"]))
    else:
        best = max(pool, key=lambda c: (c["_neg_dist"], c["_ev"]))
    for k in ("_in_band", "_ev", "_neg_dist"):
        best.pop(k, None)
    return best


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
    return raw in ("1", "true", "yes", "on")


def _parse_remaining(val) -> int | None:
    if val is None:
        return None
    try:
        return int(float(str(val).strip()))
    except (TypeError, ValueError):
        return None


def select_near_closing_eligible(
    fixtures_by_league: dict,
    target_leagues: list[str],
    logged_auto_keys: set[str],
    already_scanned_keys: set[str],
    now_local,
    win_min_h: float,
    win_max_h: float,
) -> tuple[list[tuple[str, dict, str, float]], int, int]:
    """
    Filter cached fixtures to matches kicking off inside [win_min_h, win_max_h]
    that have neither been logged in `corner_bets` nor already scanned at near-closing.
    Returns (eligible_list, skipped_logged, skipped_scanned).
    """
    eligible: list[tuple[str, dict, str, float]] = []
    skipped_logged = 0
    skipped_scanned = 0

    for lg in target_leagues:
        fx_list = fixtures_by_league.get(lg) or []
        if not isinstance(fx_list, list):
            continue
        for fx in fx_list:
            if not isinstance(fx, dict):
                continue
            ko_dt = pd.to_datetime(fx.get("kickoff_hkt"), errors="coerce")
            if pd.isna(ko_dt):
                continue
            if ko_dt.tzinfo is None:
                ko_dt = ko_dt.tz_localize(HKT_TZ)
            hrs_away = (ko_dt.to_pydatetime() - now_local).total_seconds() / 3600.0
            if not (win_min_h <= hrs_away <= win_max_h):
                continue

            mk = make_match_key(lg, fx["match_date"], fx["home_team"], fx["away_team"])
            if mk in logged_auto_keys:
                skipped_logged += 1
                continue
            if mk in already_scanned_keys:
                skipped_scanned += 1
                continue
            eligible.append((lg, fx, mk, hrs_away))

    eligible.sort(key=lambda x: x[3])  # Closest to kickoff first
    return eligible, skipped_logged, skipped_scanned


def main() -> int:
    url, key = _get_supabase_creds()
    if not url or not key:
        print("[ERROR] Missing SUPABASE_URL or SUPABASE_KEY.", file=sys.stderr)
        return 1

    api_key = os.environ.get("ODDS_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] Missing ODDS_API_KEY.", file=sys.stderr)
        return 1

    min_ev = _env_float("MIN_EV_PCT", 3.0)
    min_prob = _env_float("MIN_MODEL_PROB", 0.40)
    flat_unit = _env_float("FLAT_UNIT", 100.0)
    bankroll = _env_float("BANKROLL", 2000.0)
    sizing_mode = os.environ.get("SIZING_MODE", "EV Tiers").strip() or "EV Tiers"
    regions = os.environ.get("CORNER_REGIONS", "eu").strip() or "eu"
    win_min_h = _env_float("WIN_MIN_HOURS", 0.15)
    win_max_h = _env_float("WIN_MAX_HOURS", 3.50)
    skip_red = _env_bool("SKIP_LOW_SIGNAL_LEAGUES", False)
    record_all_scanned = _env_bool("RECORD_ALL_SCANNED", True)
    max_event_calls = _env_int("MAX_EVENT_CALLS_PER_RUN", 15)
    min_remaining_credits = _env_int("MIN_REMAINING_CREDITS", 100)

    leagues_env = os.environ.get("LEAGUES", "").strip()
    target_leagues = (
        [x.strip() for x in leagues_env.split(",") if x.strip() in LEAGUE_CONFIG]
        if leagues_env
        else list(LEAGUE_CONFIG.keys())
    )

    now_local = now_hkt()
    run_ts = now_local.strftime("%Y-%m-%d %H:%M HKT")

    # 1. Read cached fixtures from Supabase (0 Odds API credits)
    snap, snap_err = load_scan_snapshot()
    if snap_err or not snap or not isinstance(snap.get("payload"), dict):
        print(f"[NEAR-CLOSING] {run_ts} | No fixture cache available ({snap_err or 'empty'}) -> exit (0 credits).")
        return 0

    payload = snap["payload"]
    fixtures_by_league = payload.get("fixtures_by_league") or {}
    existing_scans = payload.get("corner_scans") if isinstance(payload.get("corner_scans"), list) else []
    prev_scanned_at = snap.get("scanned_at_hkt") or run_ts
    last_rem = _parse_remaining(snap.get("credits_remaining"))

    # Respect hard credit floor before doing anything
    if last_rem is not None and last_rem <= min_remaining_credits:
        print(f"[STOP] Cached credits remaining ({last_rem}) <= safety floor ({min_remaining_credits}) -> exit (0 credits).")
        return 0

    existing_df, load_err = load_bets()
    if load_err:
        print(f"[WARN] Could not read corner_bets: {load_err}")
    logged_auto_keys = get_logged_auto_match_keys(existing_df)
    already_scanned_keys = {
        str(sc.get("match_key"))
        for sc in existing_scans
        if isinstance(sc, dict) and sc.get("match_key") and sc.get("scanned_near_closing")
    }

    eligible, skipped_logged, skipped_scanned = select_near_closing_eligible(
        fixtures_by_league=fixtures_by_league,
        target_leagues=target_leagues,
        logged_auto_keys=logged_auto_keys,
        already_scanned_keys=already_scanned_keys,
        now_local=now_local,
        win_min_h=win_min_h,
        win_max_h=win_max_h,
    )

    print(
        f"[NEAR-CLOSING] {run_ts} | Window={win_min_h:.2f}h-{win_max_h:.2f}h | "
        f"eligible={len(eligible)}, skipped_logged={skipped_logged}, skipped_scanned={skipped_scanned}"
    )

    # 2. Fast 0-credit exit if no matches are approaching kickoff right now
    if not eligible:
        print("[NEAR-CLOSING] No matches in near-closing window -> fast exit (0 API credits).")
        return 0

    # 3. Train frozen [Prod HC+AC] model only when at least 1 match is actually eligible
    raw_fn = getattr(fetch_all_football_data, "__wrapped__", fetch_all_football_data)
    train_fn = getattr(train_polyu_bundle, "__wrapped__", train_polyu_bundle)
    raw_df, notes = raw_fn()
    print("[DATA]", " | ".join(notes))
    if raw_df.empty:
        print("[ERROR] Empty historical dataset.", file=sys.stderr)
        return 1

    bundle = train_fn(raw_df, len(raw_df), str(raw_df["Date"].max()))
    model = bundle["prod_model"]
    encoder = bundle["prod_encoder"]
    team_stats = bundle["team_stats"]
    league_defaults = bundle["league_defaults"]
    league_quality = bundle["league_quality"]

    to_insert: list[dict] = []
    new_scans_by_mk: dict[str, dict] = {}
    event_calls_used = 0

    for lg, fx, mk, hrs_away in eligible:
        if event_calls_used >= max_event_calls:
            print(f"[STOP] Reached MAX_EVENT_CALLS_PER_RUN ({max_event_calls}).")
            break
        if last_rem is not None and last_rem <= min_remaining_credits:
            print(f"[STOP] Credits remaining ({last_rem}) <= safety floor ({min_remaining_credits}).")
            break

        lg_q = league_quality.get(lg, {})
        if skip_red and lg_q.get("tier") == "red":
            print(f"[SKIP] {lg} {fx['home_team']} vs {fx['away_team']}: Low-Signal (SKIP_LOW_SIGNAL_LEAGUES=true)")
            continue

        h_team, a_team = fx["home_team"], fx["away_team"]
        c_data, c_meta = fetch_event_corners_odds(lg, fx["event_id"], api_key, regions=regions)
        event_calls_used += 1
        rem_parsed = _parse_remaining(c_meta.get("remaining"))
        if rem_parsed is not None:
            last_rem = rem_parsed

        tg, sup = extract_tg_sup(
            [fx["odds_h"], fx["odds_d"], fx["odds_a"]],
            [fx["odds_o"], fx["odds_u"]],
            goal_line=fx.get("goal_line", 2.5),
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

        is_transient_err = bool(c_meta.get("error"))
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
            "decision": "API_ERR" if is_transient_err else ("NO_ODDS" if not c_data else "PASS"),
            "scanned_near_closing": not is_transient_err,
            "scanned_at_hkt": run_ts,
            "hrs_before_ko": round(hrs_away, 2),
        }

        if is_transient_err or not c_data:
            print(f"  - {h_team} vs {a_team} ({hrs_away:.2f}h pre-KO): {c_meta.get('error') or 'no corner odds'}")
            new_scans_by_mk[mk] = base_snap
            continue

        play = pick_best_recordable_play(
            pred["mu_total"],
            pred["kappa"],
            c_data["lines"],
            min_ev_threshold=min_ev,
            flat_unit=flat_unit,
            bankroll=bankroll,
            sizing_mode=sizing_mode,
            min_model_prob=min_prob,
            record_all_scanned=record_all_scanned,
        )
        if not play:
            print(f"  - {h_team} vs {a_team} ({hrs_away:.2f}h pre-KO): NO VALID LINE (Exp {pred['mu_total']:.2f}, κ̂ {pred['kappa']:.1f})")
            new_scans_by_mk[mk] = base_snap
            continue

        is_pass_row = (play["confidence_tier"] == "PASS")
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
        base_snap["decision"] = "PASS" if is_pass_row else "BET"
        new_scans_by_mk[mk] = base_snap

        note_prefix = "Auto-Close PASS" if is_pass_row else "Auto-Close"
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
                f"{note_prefix} ({play['source']}, {hrs_away:.1f}h pre-KO) [Prod HC+AC] | "
                f"H {pred['mu_home']:.2f}/A {pred['mu_away']:.2f} | κ̂={pred['kappa']:.1f} | {ho_auto['worth_short']}"
            ),
        })
        tag_log = "LOG-PASS" if is_pass_row else "LOG-+EV "
        print(
            f"  + {tag_log} {h_team} vs {a_team} ({hrs_away:.2f}h pre-KO): {play['bet_side']} {play['line']} @ {play['odds']:.2f} "
            f"({play['model_ev_pct']:+.2f}% EV, P={play['model_prob']:.1f}%, tier={play['confidence_tier']}, {ho_auto['worth_short']})"
        )

    if to_insert:
        cnt, msg = insert_bets(to_insert)
        print(f"[INSERT] {msg} (count={cnt})")
    else:
        print("[INSERT] No new near-closing matches to record.")

    # Merge newly scanned matches into cached corner_scans (preserving fixtures_by_league untouched)
    if new_scans_by_mk:
        cutoff_keep = (now_local.date() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        merged_scans: list[dict] = []
        for sc in existing_scans:
            if not isinstance(sc, dict):
                continue
            sc_mk = str(sc.get("match_key") or "")
            if sc_mk in new_scans_by_mk:
                continue
            md = str(sc.get("match_date") or "")[:10]
            if md and md < cutoff_keep:
                continue
            merged_scans.append(sc)
        merged_scans.extend(new_scans_by_mk.values())

        updated_payload = {
            "fixtures_by_league": fixtures_by_league,
            "corner_scans": merged_scans,
        }
        ok_snap, snap_msg = save_scan_snapshot(prev_scanned_at, updated_payload, credits_remaining=last_rem)
        print(f"[CACHE] {snap_msg} (ok={ok_snap})")

    print(f"[QUOTA] Near-closing event calls used: {event_calls_used}/{max_event_calls} | Credits remaining: {last_rem}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
