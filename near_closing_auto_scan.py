from __future__ import annotations

import os
import sys

import pandas as pd

from db import (
    _get_supabase_creds,
    get_logged_auto_match_keys,
    insert_bets,
    load_bets,
    load_hkjc_prematch_cache,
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
    fetch_latest_results_fresh,
    find_espn_result_for_bet,
    find_match_result_for_bet,
    get_team_venue_shots,
    get_team_venue_stats,
    normalize_team_name,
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


def _parse_lines_dict(raw_lines) -> dict[float, dict]:
    out: dict[float, dict] = {}
    if not isinstance(raw_lines, dict):
        return out
    for k, info in raw_lines.items():
        if not isinstance(info, dict):
            continue
        try:
            ln = float(k)
        except (TypeError, ValueError):
            continue
        try:
            ov = float(info.get("over") or 0.0)
        except (TypeError, ValueError):
            ov = 0.0
        try:
            un = float(info.get("under") or 0.0)
        except (TypeError, ValueError):
            un = 0.0
        if ov > 1.01 or un > 1.01:
            out[ln] = {
                "over": ov if ov > 1.01 else 0.0,
                "under": un if un > 1.01 else 0.0,
                "source": str(info.get("source") or "Cached Market"),
            }
    return out


def _resolve_team_anchor(
    *,
    lg: str,
    match_date: str,
    home_team: str,
    away_team: str,
    df_ht: pd.DataFrame | None,
    fixtures_by_league: dict,
    res_df: pd.DataFrame,
    model,
    encoder,
    team_stats: dict,
    league_defaults: dict,
) -> dict:
    """Resolve strictly pre-match anchor (mu_total, mu_home, mu_away, kappa, tg, sup) from frozen caches."""
    dt_ts = pd.to_datetime(match_date, errors="coerce")

    # 1. Frozen pre-match anchor in match_ht_ft_stats (exact pre-KO snapshot)
    if df_ht is not None and not df_ht.empty and pd.notna(dt_ts):
        sub = df_ht[
            (df_ht["league"].astype(str) == lg)
            & (df_ht["home_team"].astype(str) == home_team)
            & (df_ht["away_team"].astype(str) == away_team)
        ]
        if not sub.empty:
            sub_dt = pd.to_datetime(sub["match_date_utc"], errors="coerce")
            diff = (sub_dt - dt_ts).abs().dt.days
            near = sub[diff <= 2]
            if not near.empty:
                r = near.iloc[0]
                pm_mu = pd.to_numeric(r.get("pre_match_mu"), errors="coerce")
                pm_h = pd.to_numeric(r.get("pre_match_mu_home"), errors="coerce")
                pm_a = pd.to_numeric(r.get("pre_match_mu_away"), errors="coerce")
                pm_sup = pd.to_numeric(r.get("pre_match_sup"), errors="coerce")
                pm_kap = pd.to_numeric(r.get("pre_match_kappa"), errors="coerce")
                pm_tg = pd.to_numeric(r.get("pre_match_pinnacle_tg"), errors="coerce")
                if pd.notna(pm_mu) and float(pm_mu) > 2.0:
                    mu_tot = float(pm_mu)
                    mu_h = float(pm_h) if pd.notna(pm_h) else round(mu_tot * 0.54, 2)
                    mu_a = float(pm_a) if pd.notna(pm_a) else round(mu_tot - mu_h, 2)
                    kap = float(pm_kap) if pd.notna(pm_kap) else float(getattr(model, "league_kappas_", {}).get(lg, 55.0))
                    return {
                        "mu_total": round(mu_tot, 2),
                        "mu_home": round(mu_h, 2),
                        "mu_away": round(mu_a, 2),
                        "kappa": round(kap, 2),
                        "tg": round(float(pm_tg), 2) if pd.notna(pm_tg) else 2.65,
                        "sup": round(float(pm_sup), 2) if pd.notna(pm_sup) else 0.0,
                        "anchor_src": "ht_ft_frozen",
                    }

    # 2. Cached pre-match 1X2 & O/U odds in fixtures_by_league
    tg_val, sup_val, anchor_src = None, None, "prod_form"
    for fx in (fixtures_by_league.get(lg) or []):
        if not isinstance(fx, dict):
            continue
        if fx.get("home_team") == home_team and fx.get("away_team") == away_team:
            fx_dt = pd.to_datetime(fx.get("match_date"), errors="coerce")
            if pd.isna(dt_ts) or pd.isna(fx_dt) or abs((fx_dt - dt_ts).days) <= 2:
                tg_val, sup_val = extract_tg_sup(
                    [fx.get("odds_h"), fx.get("odds_d"), fx.get("odds_a")],
                    [fx.get("odds_o"), fx.get("odds_u")],
                    goal_line=fx.get("goal_line", 2.5),
                )
                anchor_src = "daily_cache_odds"
                break

    # 3. Football-data.co.uk Pinnacle closing 1X2 + O/U 2.5 odds if available
    if tg_val is None and res_df is not None and not res_df.empty and pd.notna(dt_ts):
        valid_tms = sorted(set(res_df["HomeTeam"]).union(set(res_df["AwayTeam"])))
        hn, h_ok = normalize_team_name(home_team, valid_tms)
        an, a_ok = normalize_team_name(away_team, valid_tms)
        if h_ok and a_ok:
            cand = res_df[(res_df["HomeTeam"] == hn) & (res_df["AwayTeam"] == an)]
            if not cand.empty:
                c_diff = (cand["Date"] - dt_ts).abs().dt.days
                cand = cand[c_diff <= 2]
                if not cand.empty:
                    m = cand.iloc[0]
                    psh = m.get("PSCH", m.get("PSH", m.get("B365H")))
                    psd = m.get("PSCD", m.get("PSD", m.get("B365D")))
                    psa = m.get("PSCA", m.get("PSA", m.get("B365A")))
                    po = m.get("PC>2.5", m.get("P>2.5", m.get("B365>2.5")))
                    pu = m.get("PC<2.5", m.get("P<2.5", m.get("B365<2.5")))
                    if pd.notna(psh) and pd.notna(psd) and pd.notna(psa) and pd.notna(po) and pd.notna(pu):
                        tg_val, sup_val = extract_tg_sup(
                            [float(psh), float(psd), float(psa)],
                            [float(po), float(pu)],
                            goal_line=2.5,
                        )
                        anchor_src = "fd_closing_odds"

    if tg_val is None or sup_val is None:
        tg_val, sup_val = 2.65, 0.0

    h_for, h_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, lg, home_team, side="H")
    a_for, a_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, lg, away_team, side="A")
    hs_for, hs_ag = get_team_venue_shots(team_stats, league_defaults, lg, home_team, side="H")
    as_for, as_ag = get_team_venue_shots(team_stats, league_defaults, lg, away_team, side="A")
    pred = model.predict_fixture(
        encoder, lg, float(tg_val), float(sup_val), h_for, h_ag, a_for, a_ag,
        home_shots_for=hs_for, home_shots_ag=hs_ag,
        away_shots_for=as_for, away_shots_ag=as_ag,
        league_defaults=league_defaults,
    )
    return {
        "mu_total": round(float(pred["mu_total"]), 2),
        "mu_home": round(float(pred["mu_home"]), 2),
        "mu_away": round(float(pred["mu_away"]), 2),
        "kappa": round(float(pred["kappa"]), 2),
        "tg": round(float(tg_val), 2),
        "sup": round(float(sup_val), 2),
        "anchor_src": anchor_src,
    }


def recover_missed_matches_from_cache(
    *,
    existing_df: pd.DataFrame,
    snap: dict | None,
    pm_cache: dict | None,
    df_ht: pd.DataFrame | None,
    bundle: dict,
    model,
    encoder,
    team_stats: dict,
    league_defaults: dict,
    min_ev_threshold: float = 3.0,
    flat_unit: float = 100.0,
    bankroll: float = 2000.0,
    sizing_mode: str = "EV Tiers",
    days_back: int = 7,
) -> dict:
    """
    Recover recently finished Big Five matches missing from Tab 3 Auto Model Book using ONLY real
    pre-match corner odds cached in Supabase (`corner_scans` Pinnacle/EU or `hkjc_prematch` CHL).
    Never invents synthetic corner odds; any finished matches with no cached odds are returned
    separately in `uncached_missed`.
    """
    now_local = now_hkt()
    cutoff_date = (now_local.date() - pd.Timedelta(days=int(days_back)))

    logged_keys = get_logged_auto_match_keys(existing_df)
    logged_tuples: list[tuple[str, str, str, object]] = []
    if existing_df is not None and not existing_df.empty:
        auto_only = (
            existing_df[existing_df["bet_source"].fillna("manual_hkjc") == "auto_pinnacle"]
            if "bet_source" in existing_df.columns
            else existing_df
        )
        for _, er in auto_only.iterrows():
            dt_e = pd.to_datetime(er.get("match_date"), errors="coerce")
            logged_tuples.append((
                str(er.get("league") or "").strip(),
                str(er.get("home_team") or "").strip(),
                str(er.get("away_team") or "").strip(),
                dt_e.date() if pd.notna(dt_e) else None,
            ))

    def _is_covered(lg_c: str, dt_c: str, h_c: str, a_c: str, extra_tuples: list) -> bool:
        if make_match_key(lg_c, dt_c, h_c, a_c) in logged_keys:
            return True
        dt_obj = pd.to_datetime(dt_c, errors="coerce")
        d_val = dt_obj.date() if pd.notna(dt_obj) else None
        for lg_x, h_x, a_x, d_x in (logged_tuples + extra_tuples):
            if lg_x == lg_c and h_x == h_c and a_x == a_c:
                if d_val is None or d_x is None or abs((d_val - d_x).days) <= 2:
                    return True
        return False

    payload = (snap or {}).get("payload") if isinstance((snap or {}).get("payload"), dict) else {}
    fixtures_by_league = payload.get("fixtures_by_league") if isinstance(payload.get("fixtures_by_league"), dict) else {}
    corner_scans = payload.get("corner_scans") if isinstance(payload.get("corner_scans"), list) else []

    # Build deduplicated candidates with REAL cached pre-match corner odds (Priority 1: Pinnacle/EU, Priority 2: HKJC Pre-Match)
    candidates: list[dict] = []
    cand_tuples: list[tuple[str, str, str, object]] = []

    for sc in corner_scans:
        if not isinstance(sc, dict):
            continue
        lg_s = str(sc.get("league") or "").strip()
        h_s = str(sc.get("home_team") or "").strip()
        a_s = str(sc.get("away_team") or "").strip()
        dt_s = str(sc.get("match_date") or "")[:10]
        if lg_s not in LEAGUE_CONFIG or not h_s or not a_s or not dt_s:
            continue
        dt_obj = pd.to_datetime(dt_s, errors="coerce")
        if pd.isna(dt_obj) or dt_obj.date() < cutoff_date:
            continue
        lines_d = _parse_lines_dict(sc.get("corner_lines"))
        if not lines_d or _is_covered(lg_s, dt_s, h_s, a_s, cand_tuples):
            continue
        candidates.append({
            "league": lg_s,
            "match_date": dt_s,
            "kickoff_hkt": str(sc.get("kickoff_hkt") or dt_s),
            "home_team": h_s,
            "away_team": a_s,
            "lines": lines_d,
            "cache_src": f"Pinnacle/EU Cache, {sc.get('scanned_at_hkt') or dt_s}",
            "mu_total": sc.get("mu_total"),
            "mu_home": sc.get("mu_home"),
            "mu_away": sc.get("mu_away"),
            "kappa": sc.get("kappa"),
            "tg": sc.get("tg"),
            "sup": sc.get("sup"),
        })
        cand_tuples.append((lg_s, h_s, a_s, dt_obj.date()))

    # Priority 2: Frozen pre-match HKJC CHL snapshots (canonical keys first, then raw| keys)
    pm_items = sorted(
        [(str(k), v) for k, v in (pm_cache or {}).items() if isinstance(v, dict)],
        key=lambda kv: (1 if kv[0].startswith("raw|") else 0, kv[0]),
    )
    for _, rec in pm_items:
        dt_s = str(rec.get("match_date") or "")[:10]
        dt_obj = pd.to_datetime(dt_s, errors="coerce")
        if pd.isna(dt_obj) or dt_obj.date() < cutoff_date:
            continue
        lg_s = str(rec.get("league") or "").strip()
        raw_h = str(rec.get("home_team") or "").strip()
        raw_a = str(rec.get("away_team") or "").strip()
        if not raw_h or not raw_a:
            continue

        h_s, a_s = raw_h, raw_a
        if lg_s in LEAGUE_CONFIG:
            known_lg = list(team_stats.get(lg_s, {}).keys())
            if known_lg:
                h_n, h_ok = normalize_team_name(raw_h, known_lg)
                a_n, a_ok = normalize_team_name(raw_a, known_lg)
                if h_ok and a_ok:
                    h_s, a_s = h_n, a_n
        else:
            # Resolve raw| key only if both teams uniquely match one Big Five league
            hits = []
            for lg_cand, profs in team_stats.items():
                if lg_cand not in LEAGUE_CONFIG:
                    continue
                known_c = list(profs.keys())
                h_n, h_ok = normalize_team_name(raw_h, known_c)
                a_n, a_ok = normalize_team_name(raw_a, known_c)
                if h_ok and a_ok and h_n != a_n:
                    hits.append((lg_cand, h_n, a_n))
            if len(hits) != 1:
                continue
            lg_s, h_s, a_s = hits[0]

        if _is_covered(lg_s, dt_s, h_s, a_s, cand_tuples):
            continue
        try:
            ln_v = float(rec.get("line"))
            ov_v = float(rec.get("over") or 0.0)
            un_v = float(rec.get("under") or 0.0)
        except (TypeError, ValueError):
            continue
        if ov_v <= 1.01 and un_v <= 1.01:
            continue
        lines_d = {
            ln_v: {
                "over": ov_v if ov_v > 1.01 else 0.0,
                "under": un_v if un_v > 1.01 else 0.0,
                "source": "HKJC Pre-Match",
            }
        }
        candidates.append({
            "league": lg_s,
            "match_date": dt_s,
            "kickoff_hkt": dt_s,
            "home_team": h_s,
            "away_team": a_s,
            "lines": lines_d,
            "cache_src": f"HKJC Pre-Match, frozen {rec.get('updated_hkt') or dt_s}",
            "mu_total": None,
            "mu_home": None,
            "mu_away": None,
            "kappa": None,
            "tg": None,
            "sup": None,
        })
        cand_tuples.append((lg_s, h_s, a_s, dt_obj.date()))

    # Fetch fresh results only for leagues appearing in candidates or recent df_ht
    leagues_needed = {c["league"] for c in candidates}
    if df_ht is not None and not df_ht.empty:
        ht_dt = pd.to_datetime(df_ht["match_date_utc"], errors="coerce")
        recent_ht = df_ht[ht_dt.notna() & (ht_dt.dt.date >= cutoff_date)]
        for lg_h in recent_ht["league"].dropna().astype(str).unique():
            if lg_h in LEAGUE_CONFIG:
                leagues_needed.add(lg_h)

    results_by_league = {lg: fetch_latest_results_fresh(lg) for lg in leagues_needed}
    espn_cache: dict = {}

    records_to_insert: list[dict] = []
    recovered_labels: list[str] = []
    recovered_tuples: list[tuple[str, str, str, object]] = []

    for c in candidates:
        lg_c = c["league"]
        dt_c = c["match_date"]
        h_c = c["home_team"]
        a_c = c["away_team"]
        res_df = results_by_league.get(lg_c, pd.DataFrame())

        if c["mu_total"] is not None and c["kappa"] is not None:
            anc = {
                "mu_total": float(c["mu_total"]),
                "mu_home": float(c["mu_home"]) if c["mu_home"] is not None else round(float(c["mu_total"]) * 0.54, 2),
                "mu_away": float(c["mu_away"]) if c["mu_away"] is not None else round(float(c["mu_total"]) * 0.46, 2),
                "kappa": float(c["kappa"]),
                "tg": float(c["tg"]) if c["tg"] is not None else 2.65,
                "sup": float(c["sup"]) if c["sup"] is not None else 0.0,
            }
        else:
            anc = _resolve_team_anchor(
                lg=lg_c,
                match_date=dt_c,
                home_team=h_c,
                away_team=a_c,
                df_ht=df_ht,
                fixtures_by_league=fixtures_by_league,
                res_df=res_df,
                model=model,
                encoder=encoder,
                team_stats=team_stats,
                league_defaults=league_defaults,
            )

        play = pick_best_recordable_play(
            anc["mu_total"],
            anc["kappa"],
            c["lines"],
            min_ev_threshold=min_ev_threshold,
            flat_unit=flat_unit,
            bankroll=bankroll,
            sizing_mode=sizing_mode,
            record_all_scanned=True,
        )
        if not play:
            continue

        is_pass = (play["confidence_tier"] == "PASS")
        ho_auto = evaluate_holdout_play_worth(
            bundle,
            lg_c,
            play["line"],
            play["bet_side"],
            play["model_prob"] / 100.0,
            offered_odds=play["odds"],
            vig_margin=0.05,
        )
        note_tag = "Auto-Recovered PASS" if is_pass else "Auto-Recovered"
        bet_row = {
            "bet_source": "auto_pinnacle",
            "match_key": make_match_key(lg_c, dt_c, h_c, a_c),
            "match_date": dt_c,
            "kickoff_hkt": c["kickoff_hkt"],
            "league": lg_c,
            "home_team": h_c,
            "away_team": a_c,
            "bet_side": play["bet_side"],
            "line": play["line"],
            "odds": play["odds"],
            "model_exp_corners": round(anc["mu_total"], 2),
            "model_prob": play["model_prob"],
            "model_ev_pct": play["model_ev_pct"],
            "tg": round(anc["tg"], 2),
            "sup": round(anc["sup"], 2),
            "confidence_tier": play["confidence_tier"],
            "kelly_pct": play["kelly_pct"],
            "flat_stake": play["flat_stake"],
            "conf_stake": play["conf_stake"],
            "status": "Pending",
            "notes": (
                f"{note_tag} ({c['cache_src']}) [Prod HC+AC] | "
                f"H {anc['mu_home']:.2f}/A {anc['mu_away']:.2f} | κ̂={anc['kappa']:.1f} | {ho_auto['worth_short']}"
            ),
        }

        # ONLY recover already-finished matches (upcoming fixtures return None here and are skipped)
        probe_s = pd.Series(bet_row)
        settle_upd = find_match_result_for_bet(probe_s, res_df)
        if not settle_upd:
            settle_upd = find_espn_result_for_bet(probe_s, espn_cache=espn_cache)
        if not settle_upd:
            continue

        bet_row.update(settle_upd)
        records_to_insert.append(bet_row)
        dt_obj = pd.to_datetime(dt_c, errors="coerce")
        recovered_tuples.append((lg_c, h_c, a_c, dt_obj.date() if pd.notna(dt_obj) else None))
        recovered_labels.append(
            f"{dt_c} {lg_c} {h_c} vs {a_c}: {play['bet_side']} {play['line']:.1f} @ {play['odds']:.2f} "
            f"({play['model_ev_pct']:+.2f}% EV, {play['confidence_tier']}) -> "
            f"{bet_row['status']} ({bet_row.get('actual_total_corners')} corners)"
        )

    # Identify any remaining finished matches in last `days_back` days (from df_ht) with NO cached corner odds
    uncached_missed: list[dict] = []
    if df_ht is not None and not df_ht.empty:
        ht_dt = pd.to_datetime(df_ht["match_date_utc"], errors="coerce")
        recent_synced = df_ht[
            ht_dt.notna()
            & (ht_dt.dt.date >= cutoff_date)
            & (df_ht["ft_stats_synced"] == True)
        ].sort_values("match_date_utc", ascending=False)
        for _, hr in recent_synced.iterrows():
            lg_h = str(hr.get("league") or "").strip()
            h_h = str(hr.get("home_team") or "").strip()
            a_h = str(hr.get("away_team") or "").strip()
            dt_h = str(hr.get("match_date_utc") or "")[:10]
            if lg_h not in LEAGUE_CONFIG or not h_h or not a_h or not dt_h:
                continue
            if _is_covered(lg_h, dt_h, h_h, a_h, recovered_tuples):
                continue
            res_df = results_by_league.get(lg_h, pd.DataFrame())
            anc = _resolve_team_anchor(
                lg=lg_h,
                match_date=dt_h,
                home_team=h_h,
                away_team=a_h,
                df_ht=df_ht,
                fixtures_by_league=fixtures_by_league,
                res_df=res_df,
                model=model,
                encoder=encoder,
                team_stats=team_stats,
                league_defaults=league_defaults,
            )
            fc_h = pd.to_numeric(hr.get("ft_home_corners"), errors="coerce")
            fc_a = pd.to_numeric(hr.get("ft_away_corners"), errors="coerce")
            tot_c = int(fc_h + fc_a) if (pd.notna(fc_h) and pd.notna(fc_a)) else None
            uncached_missed.append({
                "league": lg_h,
                "match_date": dt_h,
                "home_team": h_h,
                "away_team": a_h,
                "actual_total_corners": tot_c,
                **anc,
            })

    return {
        "records_to_insert": records_to_insert,
        "recovered_labels": recovered_labels,
        "uncached_missed": uncached_missed,
    }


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
