from __future__ import annotations

import math
import re
from datetime import timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st

from db import bet_exists, insert_bets, load_bets, load_hkjc_ht_poller_status, make_match_key
from ht_ft import (
    build_ht_context_flags,
    compute_empirical_2h_share,
    fetch_espn_match_ht_ft,
    fetch_espn_scoreboard_events,
    neutral_remaining_baseline,
    neutral_team_remaining_baselines,
    summarize_ht_game_states,
    upsert_ht_hkjc_snapshot,
)
from ht_model import (
    build_ht_corner_level_tables,
    evaluate_real_hkjc_ht_roi,
    normalize_hkjc_live_status,
    price_live_ht_fixture,
)
from model import (
    HKT_TZ,
    LEAGUE_CONFIG,
    PolyUNegBinCornerModel,
    _espn_team_matches,
    extract_tg_sup,
    get_team_venue_shots,
    get_team_venue_stats,
    normalize_team_name,
    now_hkt,
)


def _resolve_hkjc_big5_league(hk_row: dict, team_stats: dict) -> str | None:
    """
    Strictly classify HKJC matches into Big Five top-flight leagues only.
    Never falls back to historical team_stats when HKJC explicitly provides a non-Big-Five
    tournament code/name (e.g. ED1 English Championship, SF2, FF2, Cups).
    """
    tc = str(hk_row.get("tourn_code") or "").strip().upper()
    tn = str(hk_row.get("tournament") or "").strip().lower()
    code_map = {
        "EPL": "EPL",
        "SFL": "La Liga", "LAL": "La Liga", "SPD": "La Liga",
        "ISA": "Serie A",
        "GSL": "Bundesliga", "GD1": "Bundesliga", "BUN": "Bundesliga",
        "FFL": "Ligue 1", "FL1": "Ligue 1",
    }
    if tc in code_map:
        return code_map[tc]

    # Reject explicit 2nd-tier / cup / youth / women competitions immediately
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

    # If HKJC gave any tournament code or name and it didn't match Big Five top flight, stop here!
    if tc or tn:
        return None

    rh = str(hk_row.get("raw_home", "") or "")
    ra = str(hk_row.get("raw_away", "") or "")
    for lg_k, profs in team_stats.items():
        known_k = list(profs.keys())
        _, ok_h = normalize_team_name(rh, known_k)
        _, ok_a = normalize_team_name(ra, known_k)
        if ok_h and ok_a:
            return lg_k
    return None


def _resolve_part1_ft_anchor(
    lg_m: str,
    h_n: str,
    a_n: str,
    model,
    encoder,
    team_stats: dict,
    league_defaults: dict,
    fixtures_by_league: dict,
    daily_corner_scans: list,
) -> dict:
    """
    Resolve Part 1 FT anchor (mu_total, mu_home, mu_away, sup, kappa, kappa_team, tg, corner_line, source)
    from (1) cached upcoming fixture odds, (2) daily_corner_scans, or (3) Part 1 team-form fallback.
    """
    fx_cands = fixtures_by_league.get(lg_m, [])
    fx_m = next((f for f in fx_cands if f.get("home_team") == h_n and f.get("away_team") == a_n), None)
    if fx_m:
        try:
            tg, sup = extract_tg_sup(
                [fx_m["odds_h"], fx_m["odds_d"], fx_m["odds_a"]],
                [fx_m["odds_o"], fx_m["odds_u"]],
                goal_line=fx_m.get("goal_line", 2.5),
            )
            hf, ha, _, _ = get_team_venue_stats(team_stats, league_defaults, lg_m, h_n, side="H")
            af, aa, _, _ = get_team_venue_stats(team_stats, league_defaults, lg_m, a_n, side="A")
            hsf, hsa = get_team_venue_shots(team_stats, league_defaults, lg_m, h_n, side="H")
            asf, asa = get_team_venue_shots(team_stats, league_defaults, lg_m, a_n, side="A")
            pm = model.predict_fixture(
                encoder, lg_m, tg, sup, hf, ha, af, aa,
                home_shots_for=hsf, home_shots_ag=hsa,
                away_shots_for=asf, away_shots_ag=asa,
                league_defaults=league_defaults,
            )
            pm_cln = None
            for sc in daily_corner_scans:
                if isinstance(sc, dict) and sc.get("home_team") == h_n and sc.get("away_team") == a_n:
                    bp = sc.get("best_play") or {}
                    if bp.get("line") is not None:
                        pm_cln = float(bp["line"])
                    break
            return {
                "mu_total": round(float(pm["mu_total"]), 2),
                "mu_home": round(float(pm["mu_home"]), 2),
                "mu_away": round(float(pm["mu_away"]), 2),
                "sup": round(float(sup), 2),
                "kappa": round(float(pm["kappa"]), 2),
                "kappa_team": round(float(pm.get("kappa_team", 12.0)), 2),
                "tg": round(float(tg), 2),
                "corner_line": pm_cln,
                "source": "daily_cache",
            }
        except Exception:
            pass

    for sc in daily_corner_scans:
        if isinstance(sc, dict) and sc.get("home_team") == h_n and sc.get("away_team") == a_n:
            if sc.get("mu_total") is not None and sc.get("mu_home") is not None and sc.get("mu_away") is not None:
                bp = sc.get("best_play") or {}
                return {
                    "mu_total": round(float(sc["mu_total"]), 2),
                    "mu_home": round(float(sc["mu_home"]), 2),
                    "mu_away": round(float(sc["mu_away"]), 2),
                    "sup": round(float(sc["sup"]), 2) if sc.get("sup") is not None else 0.0,
                    "kappa": round(float(sc["kappa"]), 2) if sc.get("kappa") is not None else 55.0,
                    "kappa_team": round(float(sc["kappa_team"]), 2) if sc.get("kappa_team") is not None else 12.0,
                    "tg": round(float(sc["tg"]), 2) if sc.get("tg") is not None else 2.65,
                    "corner_line": float(bp["line"]) if bp.get("line") is not None else None,
                    "source": "daily_cache",
                }

    # Team-form fallback (neutral TG=2.65, SUP=0.0) so no live Big Five match shows blank FT anchor
    hf, ha, _, _ = get_team_venue_stats(team_stats, league_defaults, lg_m, h_n, side="H")
    af, aa, _, _ = get_team_venue_stats(team_stats, league_defaults, lg_m, a_n, side="A")
    hsf, hsa = get_team_venue_shots(team_stats, league_defaults, lg_m, h_n, side="H")
    asf, asa = get_team_venue_shots(team_stats, league_defaults, lg_m, a_n, side="A")
    pm = model.predict_fixture(
        encoder, lg_m, 2.65, 0.0, hf, ha, af, aa,
        home_shots_for=hsf, home_shots_ag=hsa,
        away_shots_for=asf, away_shots_ag=asa,
        league_defaults=league_defaults,
    )
    return {
        "mu_total": round(float(pm["mu_total"]), 2),
        "mu_home": round(float(pm["mu_home"]), 2),
        "mu_away": round(float(pm["mu_away"]), 2),
        "sup": 0.0,
        "kappa": round(float(pm["kappa"]), 2),
        "kappa_team": round(float(pm.get("kappa_team", 12.0)), 2),
        "tg": 2.65,
        "corner_line": None,
        "source": "team_form_fallback",
    }


def _parse_espn_clock_minute(short_detail: str, fallback_min: int) -> int:
    s = str(short_detail or "").strip().upper()
    if s in ("HT", "HALFTIME", "HALF TIME"):
        return 45
    m = re.match(r"^(\d+)", s)
    if m:
        return int(m.group(1))
    return int(fallback_min)


# ============================================================
# TAB 2: LIVE HALF-TIME CORNER SCANNER (PHASE 2)
# ============================================================

def render_tab_ht_live(
    *,
    df_ht: pd.DataFrame,
    ht_err: str | None,
    ht_bundle: dict,
    verified_n: int,
    hkjc_logged_n: int,
    f_2h_global: float,
    bundle: dict,
    model,
    encoder,
    team_stats: dict,
    league_defaults: dict,
    use_prod_model: bool,
    model_tag: str,
    flat_unit: float,
    bankroll: float,
    sizing_mode: str,
    min_ev_threshold: float,
    hkjc_gql_query: str,
    fetch_hkjc_chl_cached,
    fetch_espn_live_board_cached,
    fetch_espn_live_summary_cached,
    load_ht_ft_stats_cached,
    render_copyable_table,
    num_fmt,
):
    st.subheader("Live Half-Time Corner Scanner — FT Anchor + Phase 2 HT Model (0 API Credits)")

    if ht_err:
        st.warning(
            f"Supabase `match_ht_ft_stats` unavailable ({ht_err}). Live pricing falls back to Neutral 2H baseline."
        )
    elif ht_bundle.get("ready") and ht_bundle.get("stat_gate_passed"):
        hm = ht_bundle["metrics"]
        p2_tag = "Prod 100%" if use_prod_model else "Val 70%"
        st.success(
            f"**Phase 2 HT Model Active ({p2_tag}):** **{ht_bundle['anchored_n']:,}** anchored matches · "
            f"Holdout 2H O4.5 LL **{hm['ho_ll_45']:.4f}** vs Neutral **{hm['ho_neut_ll_45']:.4f}** "
            f"(**{hm['ho_ll_gain']:+.4f}**) · FT O9.5 LL **{hm['ho_ft_ll_95']:.4f}** vs Neutral **{hm['ho_neut_ft_ll_95']:.4f}** · "
            f"2H Share **{ht_bundle['prod_s_2h']*100:.1f}%** · "
            f"HKJC Live ROI Gate: **{hkjc_logged_n}/100** (statistical fair-line indicator — check live tempo before staking)."
        )
    elif ht_bundle.get("ready"):
        hm = ht_bundle["metrics"]
        st.warning(
            f"**Phase 2 Stat Gate Watching** ({ht_bundle['anchored_n']:,} anchored matches · "
            f"Holdout 2H O4.5 LL **{hm['ho_ll_45']:.4f}** vs Neutral **{hm['ho_neut_ll_45']:.4f}**): "
            f"Live table falls back to Neutral **{ht_bundle['prod_s_2h']*100:.1f}%** baseline until Holdout beats Neutral. "
            "See **Tab 5 (HT Model Validation)** for details."
        )
    else:
        st.info(
            f"Phase 2 HT Model waiting for data ({ht_bundle.get('reason', 'insufficient rows')}). "
            f"Using Neutral **{f_2h_global*100:.1f}%** 2H baseline until ready."
        )

    all_leagues_list = [lg for lg in ["EPL", "La Liga", "Serie A", "Bundesliga", "Ligue 1"] if lg in LEAGUE_CONFIG]
    if "t2_lg_chk_all" not in st.session_state:
        st.session_state["t2_lg_chk_all"] = True
    for _lg_opt in all_leagues_list:
        if f"t2_lg_chk_{_lg_opt}" not in st.session_state:
            st.session_state[f"t2_lg_chk_{_lg_opt}"] = True

    def _on_t2_select_all():
        val = bool(st.session_state["t2_lg_chk_all"])
        for _lg in all_leagues_list:
            st.session_state[f"t2_lg_chk_{_lg}"] = val

    def _on_t2_single_lg():
        st.session_state["t2_lg_chk_all"] = all(
            bool(st.session_state.get(f"t2_lg_chk_{_lg}", True)) for _lg in all_leagues_list
        )

    def _on_t2_reset():
        st.session_state["t2_lg_chk_all"] = True
        for _lg in all_leagues_list:
            st.session_state[f"t2_lg_chk_{_lg}"] = True
        st.session_state["t2_flt_pos_ev"] = False
        st.session_state["t2_flt_ht_only"] = False
        st.session_state["t2_show_pre"] = False

    live_hkjc_rows, live_hkjc_msg = fetch_hkjc_chl_cached(hkjc_gql_query or "")

    # Count live vs pre-match Big Five rows on HKJC
    big5_live_cnt = 0
    big5_pre_cnt = 0
    for _r in (live_hkjc_rows or []):
        if _resolve_hkjc_big5_league(_r, team_stats):
            _st_n = normalize_hkjc_live_status(_r.get("match_status"))
            if _st_n in ("FIRSTHALF", "HALFTIME", "SECONDHALF"):
                big5_live_cnt += 1
            elif _st_n == "PRE_MATCH":
                big5_pre_cnt += 1

    rc0, rc1 = st.columns([2.0, 3.6])
    with rc0:
        if st.button("🔄 Refresh Live HKJC & ESPN Stats (0 credits)", type="primary", width="stretch", key="t2_refresh_btn"):
            fetch_hkjc_chl_cached.clear()
            fetch_espn_live_board_cached.clear()
            fetch_espn_live_summary_cached.clear()
            load_ht_ft_stats_cached.clear()
            st.rerun()
    with rc1:
        st.caption(
            f"Live Big Five on HKJC (`CHL`): **{big5_live_cnt}** in-play · **{big5_pre_cnt}** upcoming pre-match | "
            f"Phase 2 Data: **{verified_n}** verified HT/FT · **{hkjc_logged_n}/100** HKJC live snapshots (**0 credits**)."
        )

    # Inline League Filter Checkboxes + Reset (identical UX to Tab 1)
    lg_cols = st.columns([1.15, 0.85, 0.95, 0.95, 1.15, 0.95, 0.9])
    with lg_cols[0]:
        st.checkbox("Select All", key="t2_lg_chk_all", on_change=_on_t2_select_all)
    for _i_lg, _lg_opt in enumerate(all_leagues_list):
        with lg_cols[_i_lg + 1]:
            st.checkbox(_lg_opt, key=f"t2_lg_chk_{_lg_opt}", on_change=_on_t2_single_lg)
    with lg_cols[-1]:
        st.button("Reset", width="stretch", on_click=_on_t2_reset, key="t2_lg_reset_btn")

    fc1, fc2, fc3 = st.columns([1.5, 1.6, 2.3])
    with fc1:
        only_pos_ev = st.checkbox("Positive Best EV% (> 0%)", value=False, key="t2_flt_pos_ev")
    with fc2:
        only_ht_now = st.checkbox("Half-Time Only (HT)", value=False, key="t2_flt_ht_only")
    with fc3:
        show_pre_preview = st.checkbox(
            "Also show upcoming pre-match HKJC rows (Preview)",
            value=False,
            key="t2_show_pre",
        )

    selected_leagues = [lg for lg in all_leagues_list if st.session_state.get(f"t2_lg_chk_{lg}", True)]

    logged_hkjc_keys: set[str] = set()
    synced_ft_keys: set[str] = set()
    if not df_ht.empty and "match_key" in df_ht.columns:
        if "hkjc_logged" in df_ht.columns:
            logged_hkjc_keys = set(
                df_ht.loc[df_ht["hkjc_logged"].fillna(False).astype(bool), "match_key"].astype(str).tolist()
            )
        if "ft_stats_synced" in df_ht.columns:
            synced_ft_keys = set(
                df_ht.loc[df_ht["ft_stats_synced"].fillna(False).astype(bool), "match_key"].astype(str).tolist()
            )

    # Identify live leagues needing ESPN red-card & clock enrichment (0 credits, 90s cached)
    now_utc_ts = pd.Timestamp.utcnow()
    espn_ymds = (
        now_utc_ts.strftime("%Y%m%d"),
        (now_utc_ts - pd.Timedelta(days=1)).strftime("%Y%m%d"),
    )
    live_leagues_active = set()
    for hk_r in (live_hkjc_rows or []):
        if normalize_hkjc_live_status(hk_r.get("match_status")) in ("FIRSTHALF", "HALFTIME", "SECONDHALF"):
            lg_x = _resolve_hkjc_big5_league(hk_r, team_stats)
            if lg_x and lg_x in selected_leagues:
                live_leagues_active.add(lg_x)

    espn_board_by_lg = {
        lg_k: fetch_espn_live_board_cached(lg_k, espn_ymds)
        for lg_k in sorted(live_leagues_active)
    }

    live_rows_all = []
    payload_by_mk: dict[str, dict] = {}
    bet_by_mk: dict[str, dict] = {}

    status_rank_map = {"HALFTIME": 0, "SECONDHALF": 1, "FIRSTHALF": 2, "PRE_MATCH": 3}

    for hk_r in (live_hkjc_rows or []):
        st_norm = normalize_hkjc_live_status(hk_r.get("match_status"))
        if st_norm == "FINISHED":
            continue
        is_ip = st_norm in ("FIRSTHALF", "HALFTIME", "SECONDHALF")
        if not is_ip and not show_pre_preview:
            continue
        lg_m = _resolve_hkjc_big5_league(hk_r, team_stats)
        if not lg_m or lg_m not in selected_leagues:
            continue

        known_lg = list(team_stats.get(lg_m, {}).keys())
        h_n, _ = normalize_team_name(str(hk_r.get("raw_home", hk_r.get("home", ""))), known_lg)
        a_n, _ = normalize_team_name(str(hk_r.get("raw_away", hk_r.get("away", ""))), known_lg)

        ko_ts = pd.to_datetime(hk_r.get("kickoff_time"), utc=True, errors="coerce")
        dt_utc_str = ko_ts.strftime("%Y-%m-%d") if pd.notna(ko_ts) else now_utc_ts.strftime("%Y-%m-%d")
        ko_hkt_str = ko_ts.tz_convert(HKT_TZ).strftime("%m-%d %H:%M") if pd.notna(ko_ts) else "—"
        match_date_hkt = ko_ts.tz_convert(HKT_TZ).strftime("%Y-%m-%d") if pd.notna(ko_ts) else now_hkt().strftime("%Y-%m-%d")
        mk_live = make_match_key(lg_m, dt_utc_str, h_n, a_n)

        # Part 1 FT anchor (cache -> daily_corner_scans -> team_form_fallback)
        anc = _resolve_part1_ft_anchor(
            lg_m, h_n, a_n,
            model=model,
            encoder=encoder,
            team_stats=team_stats,
            league_defaults=league_defaults,
            fixtures_by_league=st.session_state.get("fixtures_by_league", {}),
            daily_corner_scans=st.session_state.get("daily_corner_scans", []),
        )

        # Base HKJC live state (handles HKJC's real 'FIRSTHALFCOMPLETED' -> 'HALFTIME')
        st_raw = st_norm
        if st_raw == "HALFTIME":
            snap_per, est_min = "HALF_TIME", 45
        elif st_raw == "FIRSTHALF":
            snap_per = "FIRST_HALF"
            est_min = int(np.clip((now_utc_ts - ko_ts).total_seconds() / 60.0, 1, 45)) if pd.notna(ko_ts) else 30
        elif st_raw == "SECONDHALF":
            snap_per = "SECOND_HALF"
            est_min = int(np.clip((now_utc_ts - ko_ts).total_seconds() / 60.0 - 15.0, 46, 95)) if pd.notna(ko_ts) else 60
        else:
            snap_per, est_min = "PRE_MATCH", 0

        rh_s = hk_r.get("running_home_score")
        ra_s = hk_r.get("running_away_score")
        rh_c = hk_r.get("running_home_corners")
        ra_c = hk_r.get("running_away_corners")
        rc_tot = hk_r.get("running_corners")
        red_h = 0
        red_a = 0
        clock_lbl = ""
        espn_rec = None

        # Enrich live matches from ESPN (exact clock, red cards, missing corners)
        if is_ip:
            espn_hit = next(
                (
                    ev for ev in espn_board_by_lg.get(lg_m, [])
                    if _espn_team_matches(ev["home"], h_n) and _espn_team_matches(ev["away"], a_n)
                ),
                None,
            )
            if espn_hit:
                clock_lbl = str(espn_hit.get("short_detail") or "").strip()
                est_min = _parse_espn_clock_minute(clock_lbl, est_min)
                if clock_lbl.upper() in ("HT", "HALFTIME", "HALF TIME"):
                    st_raw = "HALFTIME"
                    snap_per = "HALF_TIME"
                    est_min = 45
                eid = str(espn_hit.get("event_id") or "")
                if eid:
                    espn_rec = fetch_espn_live_summary_cached(lg_m, eid, tuple(known_lg))
                    if isinstance(espn_rec, dict):
                        if espn_rec.get("match_period") == "STATUS_HALFTIME":
                            st_raw = "HALFTIME"
                            snap_per = "HALF_TIME"
                            est_min = 45
                        # Red cards (1H red for HT, or live red cards during play)
                        eh_r = espn_rec.get("ht_home_red") if st_raw == "HALFTIME" else espn_rec.get("_live_h_red")
                        ea_r = espn_rec.get("ht_away_red") if st_raw == "HALFTIME" else espn_rec.get("_live_a_red")
                        red_h = int(eh_r) if eh_r is not None else 0
                        red_a = int(ea_r) if ea_r is not None else 0
                        fr_min = espn_rec.get("first_red_card_minute")
                        fr_tm = str(espn_rec.get("first_red_card_team") or "").upper()
                        if fr_min is not None and int(fr_min) <= max(45, est_min):
                            if fr_tm == "H":
                                red_h = max(red_h, 1)
                            elif fr_tm == "A":
                                red_a = max(red_a, 1)
                        # Fill score/corners if HKJC omitted team split
                        if rh_s is None and espn_rec.get("_live_h_goals") is not None:
                            rh_s = int(espn_rec["_live_h_goals"])
                        if ra_s is None and espn_rec.get("_live_a_goals") is not None:
                            ra_s = int(espn_rec["_live_a_goals"])
                        if rh_c is None and espn_rec.get("_live_h_corners") is not None:
                            rh_c = int(espn_rec["_live_h_corners"])
                        if ra_c is None and espn_rec.get("_live_a_corners") is not None:
                            ra_c = int(espn_rec["_live_a_corners"])
                        if rc_tot is None and rh_c is not None and ra_c is not None:
                            rc_tot = int(rh_c) + int(ra_c)

        if only_ht_now and st_raw != "HALFTIME":
            continue

        # Apply any manual inline HKJC odds overrides from session state
        ov_in = st.session_state["ht_live_overrides"].get(mk_live, {})
        hk_line = float(ov_in["line"]) if pd.notna(ov_in.get("line")) else float(hk_r["hkjc_line"])
        hk_over = float(ov_in["over"]) if pd.notna(ov_in.get("over")) else (
            float(hk_r["hkjc_over"]) if hk_r.get("hkjc_over") else np.nan
        )
        hk_under = float(ov_in["under"]) if pd.notna(ov_in.get("under")) else (
            float(hk_r["hkjc_under"]) if hk_r.get("hkjc_under") else np.nan
        )

        hg_val = int(rh_s) if rh_s is not None else 0
        ag_val = int(ra_s) if ra_s is not None else 0

        priced = price_live_ht_fixture(
            ht_bundle=ht_bundle,
            pre_mu_home=anc["mu_home"],
            pre_mu_away=anc["mu_away"],
            pre_kappa=anc["kappa"],
            pre_sup=anc["sup"],
            match_status=st_raw,
            minute=est_min,
            home_goals=hg_val,
            away_goals=ag_val,
            curr_total_corners=int(rc_tot) if rc_tot is not None else None,
            curr_home_corners=int(rh_c) if rh_c is not None else None,
            curr_away_corners=int(ra_c) if ra_c is not None else None,
            home_red=red_h,
            away_red=red_a,
            hkjc_line=hk_line,
            hkjc_over=hk_over if pd.notna(hk_over) else None,
            hkjc_under=hk_under if pd.notna(hk_under) else None,
            use_prod=use_prod_model,
            flat_unit=flat_unit,
            bankroll=bankroll,
            sizing_mode=sizing_mode,
            min_ev_threshold=min_ev_threshold,
        )

        if only_pos_ev and not (pd.notna(priced["best_ev"]) and float(priced["best_ev"]) > 0.0):
            continue

        if st_raw == "HALFTIME":
            clock_cell = "🎯 HT (45')"
        elif st_raw == "SECONDHALF":
            clock_cell = f"🔵 2H ({clock_lbl or str(est_min) + chr(39)})"
        elif st_raw == "FIRSTHALF":
            clock_cell = f"🔵 1H ({clock_lbl or str(est_min) + chr(39)})"
        else:
            clock_cell = f"⚪ Pre {ko_hkt_str}"

        score_txt = f"{rh_s}-{ra_s}" if (rh_s is not None and ra_s is not None) else ("0-0" if not is_ip else "—")
        if rh_c is not None and ra_c is not None:
            corn_txt = f"{int(rh_c)+int(ra_c)} ({rh_c}-{ra_c})"
        elif rc_tot is not None:
            corn_txt = str(int(rc_tot))
        else:
            corn_txt = "0" if not is_ip else "—"

        red_txt = f"{red_h}-{red_a}" if (red_h > 0 or red_a > 0) else "0-0"
        anc_mark = "" if anc["source"] == "daily_cache" else " ~"
        pre_ft_cell = f"{anc['mu_total']:.2f} ({anc['mu_home']:.1f}/{anc['mu_away']:.1f}){anc_mark}"
        rem_2h_cell = f"{priced['rem_total']:.2f} ({priced['rem_home']:.1f}/{priced['rem_away']:.1f})"
        fair_ou_cell = (
            f"{priced['fair_over']:.2f} / {priced['fair_under']:.2f}"
            if (pd.notna(priced["fair_over"]) and pd.notna(priced["fair_under"]))
            else "—"
        )
        is_saved = mk_live in logged_hkjc_keys

        live_rows_all.append({
            "_mk": mk_live,
            "_is_inplay": is_ip,
            "_sort_rank": (status_rank_map.get(st_raw, 4), ko_hkt_str, lg_m, h_n),
            "Clock / Status": clock_cell,
            "League": lg_m,
            "Match": f"{h_n} vs {a_n}",
            "Score": score_txt,
            "Curr C": corn_txt,
            "Red": red_txt,
            "HT State": priced["ht_state_lbl"],
            "Signal": priced["signal"],
            "Best EV %": round(priced["best_ev"], 2) if pd.notna(priced["best_ev"]) else np.nan,
            "HKJC vs Fair": priced["hkjc_vs_fair"],
            "Pre FT μ (H/A)": pre_ft_cell,
            "SUP": round(anc["sup"], 2),
            "Rem 2H μ (H/A)": rem_2h_cell,
            "vs Neut": round(priced["delta_vs_neut"], 2),
            "Proj FT μ": round(priced["proj_ft_total"], 2),
            "Fair O/U": fair_ou_cell,
            "HKJC Line": round(hk_line, 2),
            "HKJC Over": round(hk_over, 2) if pd.notna(hk_over) else np.nan,
            "HKJC Under": round(hk_under, 2) if pd.notna(hk_under) else np.nan,
            "Even Stake": priced["staking"]["flat_stake"],
            "Conf Stake": priced["staking"]["conf_stake"],
            "Saved?": "✅" if is_saved else "—",
        })

        # Payload for 1-click Save to Supabase `match_ht_ft_stats`
        rec_save = {
            "match_key": mk_live,
            "league": lg_m,
            "match_date_utc": dt_utc_str,
            "home_team": h_n,
            "away_team": a_n,
            "match_period": st_raw or None,
            "pre_match_mu": anc["mu_total"],
            "pre_match_mu_home": anc["mu_home"],
            "pre_match_mu_away": anc["mu_away"],
            "pre_match_sup": anc["sup"],
            "pre_match_kappa": anc["kappa"],
            "pre_match_kappa_team": anc["kappa_team"],
            "pre_match_pinnacle_tg": anc["tg"],
            "pre_match_corner_line": anc["corner_line"],
            "anchor_source": anc["source"],
            "snapshot_period": snap_per,
            "snapshot_minute": int(est_min),
            "ht_hkjc_line": float(hk_line),
            "ht_hkjc_over": float(hk_over) if pd.notna(hk_over) else None,
            "ht_hkjc_under": float(hk_under) if pd.notna(hk_under) else None,
            "live_notes": f"Tab2 Live HT Scanner ({st_raw}, Proj FT {priced['proj_ft_total']:.2f})",
        }
        if st_raw in ("FIRSTHALF", "HALFTIME"):
            if rh_s is not None and ra_s is not None:
                rec_save["ht_home_goals"] = int(rh_s)
                rec_save["ht_away_goals"] = int(ra_s)
            if rh_c is not None and ra_c is not None:
                rec_save["ht_home_corners"] = int(rh_c)
                rec_save["ht_away_corners"] = int(ra_c)
            if red_h > 0 or red_a > 0:
                rec_save["ht_home_red"] = int(red_h)
                rec_save["ht_away_red"] = int(red_a)
        payload_by_mk[mk_live] = rec_save

        # Optional bet record payload for Tab 3 (`My HKJC Book`)
        if priced["best_side"] is not None and pd.notna(priced["best_odds"]):
            stk = priced["staking"]
            bet_by_mk[mk_live] = {
                "bet_source": "manual_hkjc",
                "match_key": make_match_key(lg_m, match_date_hkt, h_n, a_n),
                "match_date": match_date_hkt,
                "kickoff_hkt": f"{match_date_hkt} ({clock_cell})",
                "league": lg_m,
                "home_team": h_n,
                "away_team": a_n,
                "bet_side": priced["best_side"],
                "line": float(hk_line),
                "odds": float(priced["best_odds"]),
                "model_exp_corners": round(priced["proj_ft_total"], 2),
                "model_prob": round(float(priced["best_prob"]) * 100.0, 1),
                "model_ev_pct": round(float(priced["best_ev"]), 2),
                "tg": round(anc["tg"], 2),
                "sup": round(anc["sup"], 2),
                "confidence_tier": stk["confidence_tier"],
                "kelly_pct": stk["kelly_pct"],
                "flat_stake": stk["flat_stake"] if stk["is_play"] else round(float(flat_unit), 2),
                "conf_stake": stk["conf_stake"],
                "status": "Pending",
                "notes": (
                    f"[Phase 2 HT {clock_cell}] Score {score_txt} C={corn_txt} Red {red_txt} | "
                    f"Pre FT {anc['mu_total']:.2f} ({anc['mu_home']:.1f}/{anc['mu_away']:.1f}) | "
                    f"Rem 2H {priced['rem_total']:.2f} ({priced['delta_vs_neut']:+.2f} vs Neut)"
                ),
            }

    live_rows_all.sort(key=lambda r: r["_sort_rank"])

    if not selected_leagues:
        st.info("Select at least one league above to view live Half-Time corner lines.")
    elif not live_rows_all:
        st.info(
            "No Big Five matches are currently live in-play on HKJC (`CHL`). "
            "During live matches they appear here automatically with **FT Anchor + Phase 2 HT Model** suggestions — "
            "or tick **Also show upcoming pre-match** above / use the **Manual HT Scenario Checker** below."
        )
    else:
        df_live = pd.DataFrame(live_rows_all)
        mk_list = df_live["_mk"].tolist()
        display_cols = [c for c in df_live.columns if not str(c).startswith("_")]
        editable_cols = ["HKJC Line", "HKJC Over", "HKJC Under"]
        disabled_cols = [c for c in display_cols if c not in editable_cols]

        st.caption(
            "Compare **Pre FT μ (H/A)** (Part 1 anchor) alongside **Rem 2H μ (H/A)**, **vs Neut**, **Proj FT μ**, and **Fair O/U** "
            "(Phase 2 HT model). (`~` = team-form anchor without pre-match Odds API 1X2). "
            "Switch to **Select & Edit / Save (Checkboxes)** to save live HKJC snapshots (feeds 0/100 ROI gate) or record bets to Tab 3."
        )

        t2_mode = st.radio(
            "Live Table Mode",
            ["View (Copyable)", "Select & Edit / Save (Checkboxes)"],
            horizontal=True,
            label_visibility="collapsed",
            key="t2_table_mode",
        )

        if t2_mode == "View (Copyable)":
            render_copyable_table(
                df_live[display_cols],
                formatters={
                    "Best EV %": num_fmt(2, suffix="%", signed=True),
                    "SUP": num_fmt(2, signed=True),
                    "vs Neut": num_fmt(2, signed=True),
                    "Proj FT μ": num_fmt(2),
                    "HKJC Line": num_fmt(1),
                    "HKJC Over": num_fmt(2),
                    "HKJC Under": num_fmt(2),
                    "Even Stake": num_fmt(0, prefix="$"),
                    "Conf Stake": num_fmt(0, prefix="$"),
                },
                col_styles={
                    "Clock / Status": "white-space:nowrap;",
                    "League": "white-space:nowrap;",
                    "Match": "white-space:nowrap;",
                    "Score": "white-space:nowrap;",
                    "Curr C": "white-space:nowrap;",
                    "Red": "white-space:nowrap;",
                    "HKJC vs Fair": "white-space:nowrap;",
                    "Pre FT μ (H/A)": "white-space:nowrap;",
                    "Rem 2H μ (H/A)": "white-space:nowrap;",
                    "Fair O/U": "white-space:nowrap;",
                },
            )
            live_only_mks = [r["_mk"] for r in live_rows_all if r["_is_inplay"]]
            if live_only_mks and not ht_err:
                if st.button(
                    f"💾 Save All {len(live_only_mks)} Live HKJC Snapshot(s) to HT/FT Dataset",
                    type="primary",
                    width="stretch",
                    key="t2_view_save_all_btn",
                ):
                    ht_avail_cols = set(df_ht.columns.tolist()) if not df_ht.empty else None
                    ok_cnt = 0
                    for mk_i in live_only_mks:
                        ok_s, msg_s = upsert_ht_hkjc_snapshot(
                            payload_by_mk[mk_i],
                            ft_already_synced=(mk_i in synced_ft_keys),
                            available_cols=ht_avail_cols,
                        )
                        if ok_s:
                            ok_cnt += 1
                        else:
                            st.error(msg_s)
                    if ok_cnt > 0:
                        load_ht_ft_stats_cached.clear()
                        st.success(f"Saved {ok_cnt} live HKJC snapshot(s) to Supabase (`match_ht_ft_stats`).")
                        st.rerun()
        else:
            sel_all_t2 = st.checkbox(
                f"Select All Shown ({len(live_rows_all)} match(es))",
                value=False,
                key="t2_sel_all_shown",
            )
            ed_in = df_live[display_cols].copy().reset_index(drop=True)
            ed_in.insert(0, "Sel?", bool(sel_all_t2))
            edited_t2 = st.data_editor(
                ed_in,
                width="stretch",
                hide_index=True,
                column_order=["Sel?"] + display_cols,
                disabled=disabled_cols,
                column_config={
                    "Sel?": st.column_config.CheckboxColumn("Sel?", default=False),
                    "Best EV %": st.column_config.NumberColumn("Best EV %", format="%+.2f%%"),
                    "SUP": st.column_config.NumberColumn("SUP", format="%+.2f"),
                    "vs Neut": st.column_config.NumberColumn("vs Neut", format="%+.2f"),
                    "Proj FT μ": st.column_config.NumberColumn("Proj FT μ", format="%.2f"),
                    "HKJC Line": st.column_config.NumberColumn("HKJC Line", min_value=3.5, max_value=22.5, step=0.5, format="%.1f"),
                    "HKJC Over": st.column_config.NumberColumn("HKJC Over", min_value=1.01, max_value=15.0, step=0.01, format="%.2f"),
                    "HKJC Under": st.column_config.NumberColumn("HKJC Under", min_value=1.01, max_value=15.0, step=0.01, format="%.2f"),
                    "Even Stake": st.column_config.NumberColumn("Even Stake", format="$%.0f"),
                    "Conf Stake": st.column_config.NumberColumn("Conf Stake", format="$%.0f"),
                },
                key=f"t2_live_editor_{int(sel_all_t2)}_{len(mk_list)}_{int(only_pos_ev)}_{int(only_ht_now)}_{int(show_pre_preview)}",
            )
            chk_mask = edited_t2["Sel?"].fillna(False).astype(bool).tolist()
            checked_mks = [mk for mk, is_c in zip(mk_list, chk_mask) if is_c]
            checked_bets = [bet_by_mk[mk] for mk in checked_mks if mk in bet_by_mk]

            tb1, tb2, tb3 = st.columns([1.6, 2.2, 2.2])
            with tb1:
                if st.button("Apply Live Odds Edits", width="stretch", key="t2_apply_edits_btn"):
                    for mk_i, (_, erow) in zip(mk_list, edited_t2.reset_index(drop=True).iterrows()):
                        st.session_state["ht_live_overrides"][mk_i] = {
                            "line": float(erow["HKJC Line"]) if pd.notna(erow["HKJC Line"]) else np.nan,
                            "over": float(erow["HKJC Over"]) if pd.notna(erow["HKJC Over"]) else np.nan,
                            "under": float(erow["HKJC Under"]) if pd.notna(erow["HKJC Under"]) else np.nan,
                        }
                    st.rerun()
            with tb2:
                if st.button(
                    f"💾 Save Checked to HT/FT Dataset ({len(checked_mks)})",
                    type="primary",
                    width="stretch",
                    disabled=(len(checked_mks) == 0 or bool(ht_err)),
                    key="t2_save_snaps_btn",
                ):
                    ht_avail_cols = set(df_ht.columns.tolist()) if not df_ht.empty else None
                    ok_cnt = 0
                    ed_reset = edited_t2.reset_index(drop=True)
                    mk_to_idx = {mk: i for i, mk in enumerate(mk_list)}
                    for mk_i in checked_mks:
                        rec_i = dict(payload_by_mk[mk_i])
                        r_i = ed_reset.iloc[mk_to_idx[mk_i]]
                        if pd.notna(r_i["HKJC Line"]):
                            rec_i["ht_hkjc_line"] = float(r_i["HKJC Line"])
                        if pd.notna(r_i["HKJC Over"]):
                            rec_i["ht_hkjc_over"] = float(r_i["HKJC Over"])
                        if pd.notna(r_i["HKJC Under"]):
                            rec_i["ht_hkjc_under"] = float(r_i["HKJC Under"])
                        ok_s, msg_s = upsert_ht_hkjc_snapshot(
                            rec_i,
                            ft_already_synced=(mk_i in synced_ft_keys),
                            available_cols=ht_avail_cols,
                        )
                        if ok_s:
                            ok_cnt += 1
                        else:
                            st.error(msg_s)
                    if ok_cnt > 0:
                        load_ht_ft_stats_cached.clear()
                        st.success(f"Saved {ok_cnt} live HKJC snapshot(s) to Supabase (`match_ht_ft_stats`).")
                        st.rerun()
            with tb3:
                if st.button(
                    f"📝 Record Checked Live Bet(s) to Tab 3 ({len(checked_bets)})",
                    width="stretch",
                    disabled=(len(checked_bets) == 0),
                    key="t2_rec_bets_btn",
                ):
                    existing, l_err = load_bets()
                    if l_err:
                        st.warning(l_err)
                    new_picks = [p for p in checked_bets if not bet_exists(existing, p)]
                    skipped = len(checked_bets) - len(new_picks)
                    if new_picks:
                        cnt, msg = insert_bets(new_picks)
                        if cnt > 0:
                            st.success(f"{msg} (Skipped {skipped} duplicate(s).)")
                        else:
                            st.error(msg)
                    else:
                        st.info(f"All {len(checked_bets)} selected bet(s) are already in your ledger.")

    # ------------------------------------------------------------
    # Manual HT Scenario Checker (Auto-Expanded When No Games Live)
    # ------------------------------------------------------------
    st.markdown("---")
    with st.expander(
        "🧮 Manual HT Scenario Checker — Test Any Match (FT Anchor + Phase 2 HT Model)",
        expanded=(len(live_rows_all) == 0),
    ):
        st.caption(
            "Select any Big Five matchup (auto-fills your Part 1 FT anchor from cache or team form), enter the Half-Time score, "
            "1H corners, red cards, and live HKJC CHL line/odds to see the exact **Phase 2 2H Fair Odds & Suggestion**."
        )
        mc1, mc2, mc3 = st.columns([1.1, 1.5, 1.5])
        with mc1:
            man_lg = st.selectbox("League", all_leagues_list, index=0, key="t2_man_lg")
        man_teams = sorted(team_stats.get(man_lg, {}).keys())
        if len(man_teams) < 2:
            st.warning("Not enough teams loaded for this league.")
        else:
            with mc2:
                man_h = st.selectbox("Home Team", man_teams, index=0, key=f"t2_man_h_{man_lg}")
            with mc3:
                man_a = st.selectbox("Away Team", man_teams, index=1, key=f"t2_man_a_{man_lg}")

            if man_h == man_a:
                st.warning("Choose two different teams.")
            else:
                anc_m = _resolve_part1_ft_anchor(
                    man_lg, man_h, man_a,
                    model=model,
                    encoder=encoder,
                    team_stats=team_stats,
                    league_defaults=league_defaults,
                    fixtures_by_league=st.session_state.get("fixtures_by_league", {}),
                    daily_corner_scans=st.session_state.get("daily_corner_scans", []),
                )
                anc_src_lbl = "Daily Cache (Real 1X2/Totals)" if anc_m["source"] == "daily_cache" else "Team Form Fallback (Editable below)"
                st.caption(f"FT Anchor Source: **{anc_src_lbl}** · Pre-Match κ̂ = `{anc_m['kappa']:.1f}`")

                a1, a2, a3, a4 = st.columns(4)
                with a1:
                    in_mu_h = st.number_input(
                        f"Pre μ Home ({man_h})", 1.0, 12.0, float(anc_m["mu_home"]), 0.1,
                        key=f"t2_muh_{man_lg}_{man_h}_{man_a}",
                    )
                with a2:
                    in_mu_a = st.number_input(
                        f"Pre μ Away ({man_a})", 1.0, 12.0, float(anc_m["mu_away"]), 0.1,
                        key=f"t2_mua_{man_lg}_{man_h}_{man_a}",
                    )
                with a3:
                    in_sup = st.number_input(
                        "Pre-Match SUP", -3.0, 3.0, float(anc_m["sup"]), 0.1,
                        key=f"t2_sup_{man_lg}_{man_h}_{man_a}",
                    )
                with a4:
                    in_phase = st.selectbox("Live Phase", ["HALFTIME", "SECONDHALF", "FIRSTHALF"], index=0, key="t2_man_phase")

                g1, g2, g3, g4, g5, g6, g7 = st.columns(7)
                with g1:
                    in_hg = st.number_input("HT Home Goals", 0, 10, 0, 1, key="t2_man_hg")
                with g2:
                    in_ag = st.number_input("HT Away Goals", 0, 10, 1, 1, key="t2_man_ag")
                with g3:
                    in_hc = st.number_input("1H Home Corners", 0, 20, 3, 1, key="t2_man_hc")
                with g4:
                    in_ac = st.number_input("1H Away Corners", 0, 20, 1, 1, key="t2_man_ac")
                with g5:
                    in_hr = st.number_input("1H Home Red", 0, 3, 0, 1, key="t2_man_hr")
                with g6:
                    in_ar = st.number_input("1H Away Red", 0, 3, 0, 1, key="t2_man_ar")
                with g7:
                    def_min = 45 if in_phase == "HALFTIME" else (65 if in_phase == "SECONDHALF" else 30)
                    in_min = st.number_input("Minute", 1, 95, def_min, 1, key=f"t2_man_min_{in_phase}")

                k1, k2, k3 = st.columns(3)
                # Smart default line near rough projection
                rough_ft = int(in_hc) + int(in_ac) + (in_mu_h + in_mu_a) * f_2h_global
                def_ln = float(np.clip(math.floor(rough_ft) + 0.5, 4.5, 20.5))
                with k1:
                    in_hk_ln = st.number_input("HKJC Live Corner Line", 3.5, 22.5, def_ln, 0.5, key="t2_man_ln")
                with k2:
                    in_hk_o = st.number_input("HKJC Live Over Odds", 1.01, 15.0, 1.85, 0.01, key="t2_man_o")
                with k3:
                    in_hk_u = st.number_input("HKJC Live Under Odds", 1.01, 15.0, 1.85, 0.01, key="t2_man_u")

                mp = price_live_ht_fixture(
                    ht_bundle=ht_bundle,
                    pre_mu_home=in_mu_h,
                    pre_mu_away=in_mu_a,
                    pre_kappa=anc_m["kappa"],
                    pre_sup=in_sup,
                    match_status=in_phase,
                    minute=int(in_min),
                    home_goals=int(in_hg),
                    away_goals=int(in_ag),
                    curr_total_corners=int(in_hc) + int(in_ac),
                    curr_home_corners=int(in_hc),
                    curr_away_corners=int(in_ac),
                    home_red=int(in_hr),
                    away_red=int(in_ar),
                    hkjc_line=float(in_hk_ln),
                    hkjc_over=float(in_hk_o),
                    hkjc_under=float(in_hk_u),
                    use_prod=use_prod_model,
                    flat_unit=flat_unit,
                    bankroll=bankroll,
                    sizing_mode=sizing_mode,
                    min_ev_threshold=min_ev_threshold,
                )

                s1, s2, s3, s4, s5 = st.columns(5)
                s1.metric("Part 1 FT Anchor", f"{in_mu_h + in_mu_a:.2f}", f"H {in_mu_h:.2f} / A {in_mu_a:.2f}")
                s2.metric("Phase 2 Rem 2H Exp", f"{mp['rem_total']:.2f}", f"{mp['delta_vs_neut']:+.2f} vs Neutral")
                s3.metric("Projected FT Total", f"{mp['proj_ft_total']:.2f}", f"Curr {mp['curr_corners']} + Rem {mp['rem_total']:.2f}")
                s4.metric(
                    f"Best Side ({mp['best_side'] or '—'})",
                    f"{mp['best_prob']*100:.1f}%" if pd.notna(mp["best_prob"]) else "—",
                    f"Fair {mp['best_fair']:.2f} vs HKJC {mp['best_odds']:.2f}" if pd.notna(mp["best_fair"]) else "—",
                )
                s5.metric(
                    "Best EV% / Signal",
                    f"{mp['best_ev']:+.2f}%" if pd.notna(mp["best_ev"]) else "—",
                    mp["signal"],
                )

                l_col, r_col = st.columns(2)
                with l_col:
                    st.markdown("**Phase 2 FT-Aligned Fair Odds Ladder**")
                    render_copyable_table(
                        mp["ladder"],
                        formatters={
                            "FT Match Line": num_fmt(1),
                            "Rem Needed": num_fmt(1),
                            "P(Over) %": num_fmt(1, suffix="%"),
                            "Fair Over": num_fmt(2),
                            "P(Under) %": num_fmt(1, suffix="%"),
                            "Fair Under": num_fmt(2),
                        },
                    )
                with r_col:
                    st.markdown("**Phase 2 Team-Level 2H Breakdown (HC + AC)**")
                    kap_tm_2h = (
                        float(ht_bundle["prod_model"].kappa_team_)
                        if (ht_bundle.get("ready") and ht_bundle.get("prod_model") is not None)
                        else max(4.0, float(anc_m["kappa_team"]) * f_2h_global)
                    )
                    tm_rows = []
                    for side_nm, tm_nm, p_mu, c1_v, rem_v in (
                        ("Home", man_h, in_mu_h, int(in_hc), mp["rem_home"]),
                        ("Away", man_a, in_mu_a, int(in_ac), mp["rem_away"]),
                    ):
                        near_rem = max(0.5, math.floor(rem_v) + 0.5)
                        po_t, pu_t, _, fo_t, fu_t = PolyUNegBinCornerModel.fair_odds_for_line(rem_v, kap_tm_2h, near_rem)
                        tm_rows.append({
                            "Team": f"{tm_nm} ({side_nm[0]})",
                            "Pre μ": round(p_mu, 2),
                            "1H C": c1_v,
                            "Rem 2H μ": round(rem_v, 2),
                            "Proj FT": round(c1_v + rem_v, 2),
                            "Ref FT Line": c1_v + near_rem,
                            "Fair O/U": f"{fo_t:.2f} / {fu_t:.2f}" if (pd.notna(fo_t) and pd.notna(fu_t)) else "—",
                        })
                    render_copyable_table(
                        pd.DataFrame(tm_rows),
                        formatters={
                            "Pre μ": num_fmt(2),
                            "Rem 2H μ": num_fmt(2),
                            "Proj FT": num_fmt(2),
                            "Ref FT Line": num_fmt(1),
                        },
                    )

                man_flags = build_ht_context_flags(
                    {
                        "ht_home_goals": int(in_hg),
                        "ht_away_goals": int(in_ag),
                        "ht_home_corners": int(in_hc),
                        "ht_away_corners": int(in_ac),
                        "first_red_card_minute": 45 if (int(in_hr) > 0 or int(in_ar) > 0) else None,
                        "first_red_card_team": "H" if int(in_hr) > 0 else ("A" if int(in_ar) > 0 else None),
                    },
                    pre_sup=float(in_sup),
                    pre_mu=float(in_mu_h + in_mu_a),
                )
                st.caption(" · ".join(man_flags))

                if mp["best_side"] is not None and pd.notna(mp["best_odds"]):
                    stk_m = mp["staking"]
                    if st.button(
                        f"📝 Record {mp['best_side']} {float(in_hk_ln):.1f} @ {float(mp['best_odds']):.2f} to Tab 3 Ledger",
                        width="stretch",
                        key="t2_man_rec_btn",
                    ):
                        dt_today = now_hkt().strftime("%Y-%m-%d")
                        man_bet = {
                            "bet_source": "manual_hkjc",
                            "match_key": make_match_key(man_lg, dt_today, man_h, man_a),
                            "match_date": dt_today,
                            "kickoff_hkt": f"{dt_today} ({in_phase} {int(in_min)}')",
                            "league": man_lg,
                            "home_team": man_h,
                            "away_team": man_a,
                            "bet_side": mp["best_side"],
                            "line": float(in_hk_ln),
                            "odds": float(mp["best_odds"]),
                            "model_exp_corners": round(mp["proj_ft_total"], 2),
                            "model_prob": round(float(mp["best_prob"]) * 100.0, 1),
                            "model_ev_pct": round(float(mp["best_ev"]), 2),
                            "tg": round(anc_m["tg"], 2),
                            "sup": round(float(in_sup), 2),
                            "confidence_tier": stk_m["confidence_tier"],
                            "kelly_pct": stk_m["kelly_pct"],
                            "flat_stake": stk_m["flat_stake"] if stk_m["is_play"] else round(float(flat_unit), 2),
                            "conf_stake": stk_m["conf_stake"],
                            "status": "Pending",
                            "notes": (
                                f"[Phase 2 HT Manual {in_phase} {int(in_min)}'] Score {int(in_hg)}-{int(in_ag)} "
                                f"C={int(in_hc)}-{int(in_ac)} Red {int(in_hr)}-{int(in_ar)} | "
                                f"Pre FT {in_mu_h + in_mu_a:.2f} ({in_mu_h:.1f}/{in_mu_a:.1f}) | "
                                f"Rem 2H {mp['rem_total']:.2f} ({mp['delta_vs_neut']:+.2f} vs Neut)"
                            ),
                        }
                        existing, l_err = load_bets()
                        if l_err:
                            st.warning(l_err)
                        if bet_exists(existing, man_bet):
                            st.warning("This exact match, side, and line is already recorded in your ledger.")
                        else:
                            cnt, msg = insert_bets([man_bet])
                            if cnt > 0:
                                st.success(msg)
                            else:
                                st.error(msg)


# ============================================================
# TAB 5: HT MODEL VALIDATION & DATA LAB (PHASE 2 — MIRRORS TAB 4)
# ============================================================

def render_tab_ht_validation(
    *,
    df_ht: pd.DataFrame,
    ht_err: str | None,
    ht_bundle: dict,
    verified_n: int,
    hkjc_logged_n: int,
    f_2h_global: float,
    bundle: dict,
    model,
    encoder,
    team_stats: dict,
    league_defaults: dict,
    load_ht_ft_stats_cached,
    ht_validation_slice_checkboxes,
    render_copyable_table,
    num_fmt,
):
    st.subheader("Chronological Holdout Validation — Phase 2 Half-Time Model (2H Corners)")

    if ht_err:
        st.warning(
            f"Supabase `match_ht_ft_stats` not ready yet ({ht_err}). "
            "Run `match_ht_ft_stats_schema.sql` in Supabase SQL Editor once to enable Phase 2 validation."
        )

    # Row 1: Data Collection & Gate Progress (moved cleanly from old Tab 2)
    gate_lbl = (
        "🟢 Stat Gate PASS"
        if ht_bundle.get("stat_gate_passed")
        else ("🟡 Watching" if ht_bundle.get("ready") else "⏳ Collecting")
    )
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Verified HT/FT Rows", f"{verified_n} / 300", f"{ht_bundle.get('anchored_n', 0)} anchored to Part 1")
    g2.metric("Real HKJC Live Snapshots", f"{hkjc_logged_n} / 100", f"{min(100, int(hkjc_logged_n / 100 * 100))}% to ROI Gate")
    g3.metric(
        "Empirical 2H Corner Share",
        f"{f_2h_global * 100:.1f}%",
        "Empirical" if verified_n >= 50 else "Default 55%",
    )
    g4.metric("Phase 2 Stat Gate", gate_lbl, "Holdout vs Neutral 2H")

    # Real Live HKJC Half-Time ROI% Tracker (ROI Gate: 0 -> 100)
    real_roi = evaluate_real_hkjc_ht_roi(df_ht, ht_bundle, min_ev_pct=3.0)
    st.markdown("---")
    st.markdown(f"**0. Real Live HKJC Half-Time ROI% Audit (ROI Gate: {hkjc_logged_n} / 100)**")

    hb_row = load_hkjc_ht_poller_status()
    if isinstance(hb_row, dict) and isinstance(hb_row.get("payload"), dict):
        hb_ts = str(hb_row.get("scanned_at_hkt") or "—")
        hb_p = hb_row["payload"]
        hb_status = hb_p.get("http_status")
        hb_err = str(hb_p.get("error") or "").strip()
        hb_all = int(hb_p.get("all_matches") or 0)
        hb_chl = int(hb_p.get("chl_total") or 0)
        hb_ip = int(hb_p.get("big5_inplay") or 0)
        hb_up = int(hb_p.get("big5_upcoming_watch") or 0)
        hb_polls = int(hb_p.get("polls_in_run") or 0)
        hb_saved = int(hb_p.get("saved_this_run") or 0)
        if hb_status == 200:
            st.caption(
                f"🟢 **Auto HT Watcher Heartbeat:** Last check **{hb_ts}** · HKJC `HTTP 200 OK` "
                f"({hb_all} matches, {hb_chl} CHL, {hb_ip} Big5 live, {hb_up} upcoming) · "
                f"Polls: {hb_polls} · Saved last run: {hb_saved}"
            )
        else:
            st.warning(
                f"⚠️ **Auto HT Watcher Heartbeat ({hb_ts}):** HKJC returned `HTTP {hb_status}` "
                f"({hb_err or 'blocked/error'}). GitHub runner IP may be blocked by HKJC — "
                "use Tab 2's 1-click Save Checked button at Half-Time if needed."
            )
    else:
        st.caption(
            "⏳ **Auto HT Watcher Heartbeat:** Waiting for first run of `Smart Matchday HKJC Half-Time Watcher` "
            "(runs 6×/day 19:05–05:05 HKT, or click **Run workflow** once in GitHub Actions to verify `HTTP 200`)."
        )

    if real_roi["settled_n"] == 0:
        st.info(
            f"**{hkjc_logged_n} logged / 0 settled** live HKJC Half-Time snapshots so far. "
            "Your automated Smart Matchday HKJC Half-Time Watcher (polls every 3 min during Big Five hours, 0 API credits) "
            "captures live HKJC `HALFTIME` odds across all Big Five leagues, and ESPN auto-settles FT corners right after full time. "
            "Real Live HKJC ROI% will populate here automatically as soon as the first snapshot settles."
        )
    else:
        avg_m_txt = f"{real_roi['avg_margin_pct']:.2f}%" if pd.notna(real_roi["avg_margin_pct"]) else "—"
        st.caption(
            f"Graded strictly against **real live HKJC Half-Time CHL odds** settled by official ESPN FT corners "
            f"(**{real_roi['settled_n']}** settled, **{real_roi['pending_n']}** pending FT sync · "
            f"Measured HKJC Live Margin: **{avg_m_txt}** · Out-of-sample `Val 70%` weights applied post-train cutoff)."
        )
        render_copyable_table(
            real_roi["summary_df"],
            formatters={
                "Avg Odds": num_fmt(2),
                "Avg EV %": num_fmt(2, suffix="%", signed=True),
                "Flat P/L": num_fmt(2, prefix="$", signed=True),
                "Flat ROI %": num_fmt(2, suffix="%", signed=True),
            },
        )
        with st.expander(f"Settled Live HKJC Snapshot Log ({real_roi['settled_n']} match(es))", expanded=False):
            render_copyable_table(
                real_roi["matches_df"],
                formatters={
                    "Proj FT": num_fmt(2),
                    "HKJC Line": num_fmt(1),
                    "Odds": num_fmt(2),
                    "Model P%": num_fmt(1, suffix="%"),
                    "EV %": num_fmt(2, suffix="%", signed=True),
                    "Flat P/L": num_fmt(2, prefix="$", signed=True),
                },
            )
    st.markdown("---")

    if not ht_bundle.get("ready"):
        st.info(ht_bundle.get("reason", "Not enough anchored verified HT/FT rows yet to run Train/Holdout validation."))
    else:
        hm = ht_bundle["metrics"]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Holdout 2H MAE (Phase 2)", f"{hm['ho_mae']:.3f}", f"vs {hm['ho_neut_mae']:.3f} neutral ({hm['ho_mae_gain']:+.3f})")
        d2.metric("Holdout 2H O4.5 Log Loss", f"{hm['ho_ll_45']:.4f}", f"vs {hm['ho_neut_ll_45']:.4f} neutral ({hm['ho_ll_gain']:+.4f})")
        d3.metric("Holdout FT O9.5 Log Loss", f"{hm['ho_ft_ll_95']:.4f}", f"vs {hm['ho_neut_ft_ll_95']:.4f} neutral ({hm['ho_ft_ll_gain']:+.4f})")
        d4.metric(
            "Holdout Window (30%)",
            f"{ht_bundle['holdout_n']:,} matches",
            f"{ht_bundle['holdout_date_min']} to {ht_bundle['holdout_date_max']}",
        )

        st.caption(
            f"**Causal Phase 2 Architecture (Mirrors Tab 4):** Train 70% ({ht_bundle['train_n']:,} matches, "
            f"{ht_bundle['train_date_min']} → {ht_bundle['train_date_max']}, empirical 2H share **{ht_bundle['val_s_2h']*100:.1f}%**) "
            f"for 5 global stacked team-half weights (`2H_HC` & `2H_AC`) + 2-stage residual MLE (`κ̂_2H_tot`, `κ̂_2H_team`) | "
            f"Holdout 30% ({ht_bundle['holdout_n']:,} unseen future matches, {ht_bundle['holdout_date_min']} → {ht_bundle['holdout_date_max']}) "
            f"benchmarked directly against `Holdout Ref (Neutral 2H)`. "
            f"**Live Tab 2 Engine (Prod 100%):** refits on all **{ht_bundle['anchored_n']:,}** anchored matches "
            f"(2H share **{ht_bundle['prod_s_2h']*100:.1f}%**). As ESPN backfill grows toward 1,100 rows, these metrics update automatically."
        )

        st.markdown("**1. Train (70%) vs. Holdout (30% Unseen) vs. Neutral Baseline Summary**")
        render_copyable_table(
            ht_bundle["split_summary"],
            formatters={
                "Actual 2H": num_fmt(2),
                "Pred 2H": num_fmt(2),
                "Mean Bias": num_fmt(3, signed=True),
                "2H MAE": num_fmt(3),
                "2H RMSE": num_fmt(3),
                "2H Corr (r)": num_fmt(3),
                "2H O4.5 Brier": num_fmt(4),
                "2H O4.5 LL": num_fmt(4),
                "2H O4.5 AUC": num_fmt(4),
                "FT O9.5 LL": num_fmt(4),
                "FT O9.5 AUC": num_fmt(4),
            },
        )

        st.markdown("**Validation Detail Slice (Tick one or both; both checked = Combined 100%)**")
        ht_val_key, ht_val_label = ht_validation_slice_checkboxes("tab5_ht_val")

        if ht_val_key is None:
            st.info("Select **Train (70%)**, **Holdout (30% Unseen)**, or both to inspect league metrics, calibration, and 2H corner-level win rates.")
        else:
            lg_map = {
                "train": ht_bundle["league_train_summary"],
                "holdout": ht_bundle["league_holdout_summary"],
                "combined": ht_bundle["league_combined_summary"],
            }
            cal_map = {
                "train": ht_bundle["calibration_train_45"],
                "holdout": ht_bundle["calibration_holdout_45"],
                "combined": ht_bundle["calibration_combined_45"],
            }

            st.markdown(f"**2. League Performance vs. Neutral Baseline ({ht_val_label})**")
            render_copyable_table(
                lg_map[ht_val_key],
                formatters={
                    "Actual 2H": num_fmt(2),
                    "Pred 2H": num_fmt(2),
                    "Bias": num_fmt(3, signed=True),
                    "2H MAE": num_fmt(3),
                    "Neut MAE": num_fmt(3),
                    "2H O4.5 LL": num_fmt(4),
                    "ΔLL vs Neut": num_fmt(4, signed=True),
                    "2H Corr (r)": num_fmt(3),
                    "2H O4.5 AUC": num_fmt(4),
                    "FT O9.5 LL": num_fmt(4),
                    "FT ΔLL vs Neut": num_fmt(4, signed=True),
                },
            )

            st.markdown(f"**3. 2H Over 4.5 Calibration ({ht_val_label})**")
            render_copyable_table(
                cal_map[ht_val_key],
                formatters={
                    "Avg Pred %": num_fmt(1, suffix="%"),
                    "Actual Hit %": num_fmt(1, suffix="%"),
                    "Gap (Actual - Pred)": num_fmt(1, suffix="%", signed=True),
                },
            )

            st.markdown(f"**4. 2H Corner-Level Big (b) / Small (s) Win Rates & Sim ROI% ({ht_val_label})**")
            vig_lbl_ht = st.radio(
                "Synthetic Bookmaker Margin (for 2H Sim ROI%)",
                ["9% (Live HKJC-like)", "7% (Pre-Match HKJC)", "5% (Pinnacle-like)"],
                horizontal=True,
                key="tab5_vig_opt",
            )
            vig_ht = 0.05 if vig_lbl_ht.startswith("5%") else (0.09 if vig_lbl_ht.startswith("9%") else 0.07)
            st.caption(
                f"`Sim ROI%` benchmarks against static 2H base-rate odds `1 / (Raw% × {1 + vig_ht:.2f})`. "
                "Live HKJC also adjusts for Half-Time score, so true live profitability requires real HKJC snapshots (0/100 ROI gate)."
            )
            cl_ht_map = build_ht_corner_level_tables(ht_bundle["eval_predictions"], vig_margin=vig_ht)
            render_copyable_table(
                cl_ht_map[ht_val_key],
                formatters={"2H Line": num_fmt(1)},
            )

        st.download_button(
            "Download Phase 2 Train + Holdout Predictions (CSV)",
            ht_bundle["eval_predictions"].to_csv(index=False).encode("utf-8"),
            file_name=f"phase2_ht_validation_{now_hkt().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key="dl_phase2_ht_eval",
        )

        st.markdown("---")
        st.markdown("**5. Learned Global 2H Weights (`log λ_team_2H = log(s_2H · μ_pre_team) + Xβ`): Validation (70%) vs. Production (100%)**")
        render_copyable_table(
            ht_bundle["params_table"],
            formatters={
                "Val β (Train 70%)": num_fmt(4, signed=True),
                "Prod β (100%)": num_fmt(4, signed=True),
            },
        )

        st.markdown("**Conditional 2H Dispersion (κ̂) — 2-Stage Residual MLE (Total κ Capped at 42)**")
        render_copyable_table(
            ht_bundle["dispersion_table"],
            formatters={
                "Val κ̂ (Train 70%)": num_fmt(1),
                "Prod κ̂ (100%)": num_fmt(1),
                "Ref μ": num_fmt(1),
                "Prod VMR": num_fmt(3),
            },
        )

    # Section 6: Empirical HT Game-State Breakdown (moved cleanly from old Tab 2)
    if not df_ht.empty:
        st.markdown("---")
        ht_diag_df = summarize_ht_game_states(df_ht, f_2h=f_2h_global)
        if not ht_diag_df.empty:
            st.markdown("**6. Empirical HT Game-State Breakdown (Stacked Team-Halves — Diagnostic)**")
            st.caption(
                f"Stacks every verified match into 2 team-halves (Home & Away) using global 2H share **{f_2h_global*100:.1f}%** "
                "to audit the raw trailing/leading effect directly against Part 1 neutral expectations."
            )
            render_copyable_table(
                ht_diag_df,
                formatters={
                    "Avg 1H Corners": num_fmt(2),
                    "Actual 2H Corners": num_fmt(2),
                    "Pre-Match 2H Exp": num_fmt(2),
                    "Lift vs Neutral %": num_fmt(1, suffix="%", signed=True),
                },
            )

    # Section 7: Detailed ESPN HT Boxscore & Manual Team-Corner Logger (moved cleanly from old Tab 2)
    st.markdown("---")
    with st.expander("🔎 Detailed ESPN HT Boxscore & Optional Manual Team-Corner Logger (0 API Credits)", expanded=False):
        hc1, hc2 = st.columns([1.4, 2.2])
        with hc1:
            ht_league = st.selectbox(
                "ESPN Match League",
                ["Bundesliga", "La Liga", "Serie A", "EPL", "Ligue 1"],
                index=0,
                key="ht_league_sel",
            )
        with hc2:
            st.write("")
            if st.button("Load Today / Yesterday Matches (ESPN, 0 credits)", type="primary", width="stretch", key="ht_load_btn"):
                now_dt = now_hkt().date()
                loaded_evs = []
                seen_ids = set()
                with st.spinner(f"Loading {ht_league} matches from ESPN..."):
                    for off in (0, -1, 1):
                        ymd = (now_dt + pd.Timedelta(days=off)).strftime("%Y%m%d")
                        for ev in fetch_espn_scoreboard_events(ht_league, ymd):
                            eid = str(ev.get("id", ""))
                            if not eid or eid in seen_ids:
                                continue
                            seen_ids.add(eid)
                            comp = (ev.get("competitions") or [{}])[0]
                            st_type = (comp.get("status") or {}).get("type") or {}
                            comps = comp.get("competitors") or []
                            hc = next((c for c in comps if c.get("homeAway") == "home"), {})
                            ac = next((c for c in comps if c.get("homeAway") == "away"), {})
                            h_nm = (hc.get("team") or {}).get("displayName", "Home")
                            a_nm = (ac.get("team") or {}).get("displayName", "Away")
                            detail = st_type.get("shortDetail") or st_type.get("name") or ""
                            loaded_evs.append({
                                "event_id": eid,
                                "league": ht_league,
                                "home_disp": h_nm,
                                "away_disp": a_nm,
                                "label": f"[{detail}] {h_nm} vs {a_nm} ({str(ev.get('date',''))[:10]})",
                            })
                st.session_state["ht_events"] = loaded_evs
                st.session_state["ht_active_rec"] = None
                if not loaded_evs:
                    st.info(f"No {ht_league} matches found around today on ESPN.")

        ht_events = [e for e in st.session_state.get("ht_events", []) if e.get("league") == ht_league]
        if ht_events:
            sel_label = st.selectbox("Select Match", [e["label"] for e in ht_events], key="ht_match_sel")
            sel_ev = next(e for e in ht_events if e["label"] == sel_label)
            if st.button("Refresh Live Stats (ESPN, 0 credits)", width="stretch", key="ht_refresh_btn"):
                known_tm = list(team_stats.get(ht_league, {}).keys())
                with st.spinner("Fetching ESPN live boxscore & commentary splits..."):
                    rec = fetch_espn_match_ht_ft(ht_league, sel_ev["event_id"], known_teams=known_tm)
                if rec:
                    st.session_state["ht_active_rec"] = rec
                else:
                    st.error("Could not fetch ESPN summary for this match right now.")

        active_rec = st.session_state.get("ht_active_rec")
        if active_rec and active_rec.get("league") == ht_league:
            h_tm, a_tm = active_rec["home_team"], active_rec["away_team"]
            anc_r = _resolve_part1_ft_anchor(
                ht_league, h_tm, a_tm,
                model=model,
                encoder=encoder,
                team_stats=team_stats,
                league_defaults=league_defaults,
                fixtures_by_league=st.session_state.get("fixtures_by_league", {}),
                daily_corner_scans=st.session_state.get("daily_corner_scans", []),
            )
            pre_mu = anc_r["mu_total"]
            pre_mu_h = anc_r["mu_home"]
            pre_mu_a = anc_r["mu_away"]
            pre_sup = anc_r["sup"]
            pre_kap = anc_r["kappa"]
            pre_kap_tm = anc_r["kappa_team"]

            st.markdown(f"#### {h_tm} vs {a_tm} — `{active_rec.get('_clock_detail', '')}`")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Score (Live / FT)", f"{active_rec.get('_live_h_goals', '—')} - {active_rec.get('_live_a_goals', '—')}", f"HT: {active_rec.get('ht_home_goals', '—')}-{active_rec.get('ht_away_goals', '—')}")
            m2.metric("1H Corners", f"{active_rec.get('ht_home_corners', '—')} - {active_rec.get('ht_away_corners', '—')}", f"Live/FT: {active_rec.get('_live_h_corners', '—')}-{active_rec.get('_live_a_corners', '—')}")
            m3.metric("1H Blocked Shots", f"{active_rec.get('ht_blocked_h', '—')} - {active_rec.get('ht_blocked_a', '—')}", f"Saves: {active_rec.get('ht_saves_h', '—')}-{active_rec.get('ht_saves_a', '—')}")
            m4.metric("1H Red Cards", f"{active_rec.get('ht_home_red', 0) or 0} - {active_rec.get('ht_away_red', 0) or 0}", f"1st Red: {active_rec.get('first_red_card_minute') or '—'}'")
            m5.metric("Pre-Match Anchor", f"μ {pre_mu:.2f}", f"SUP {pre_sup:+.2f}")

            for fl in build_ht_context_flags(active_rec, pre_sup, pre_mu):
                st.write(f"- {fl}")

            f_2h_lg, _ = compute_empirical_2h_share(df_ht, league=ht_league, min_rows=50) if not df_ht.empty else (0.55, 0)
            ht_hc_val = active_rec.get("ht_home_corners")
            ht_ac_val = active_rec.get("ht_away_corners")
            c_1h_known = (int(ht_hc_val) + int(ht_ac_val)) if (ht_hc_val is not None and ht_ac_val is not None) else None
            neutral = neutral_remaining_baseline(pre_mu, pre_kap, f_2h=f_2h_lg, ht_total_corners=c_1h_known)
            default_hk_line = (
                float(np.clip(math.floor(neutral["expected_ft_total"]) + 0.5, 3.5, 20.5))
                if neutral["expected_ft_total"] is not None
                else 9.5
            )
            render_copyable_table(
                neutral["ladder"],
                formatters={
                    "FT Match Line": num_fmt(1),
                    "2H Needed": num_fmt(1),
                    "Line": num_fmt(1),
                    "P(Over) %": num_fmt(1, suffix="%"),
                    "Fair Over": num_fmt(2),
                    "P(Under) %": num_fmt(1, suffix="%"),
                    "Fair Under": num_fmt(2),
                },
            )
            tm_neutral_df = neutral_team_remaining_baselines(
                h_tm, a_tm, pre_mu_h, pre_mu_a, pre_kap_tm,
                f_2h=f_2h_lg, ht_home_corners=ht_hc_val, ht_away_corners=ht_ac_val,
            )
            render_copyable_table(
                tm_neutral_df,
                formatters={
                    "Pre μ": num_fmt(2),
                    "2H Exp (λ_2H)": num_fmt(2),
                    "FT Neutral Exp": num_fmt(2),
                    "Ref Line": num_fmt(1),
                    "P(Over) %": num_fmt(1, suffix="%"),
                    "Fair Over": num_fmt(2),
                    "Fair Under": num_fmt(2),
                },
            )

            st.markdown("#### Log Real Live HKJC Odds (Manual Snapshot + Optional Team Corners)")
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                snap_period = st.selectbox("Period", ["HALF_TIME", "FIRST_HALF", "SECOND_HALF"], key="ht_snap_period")
            with k2:
                snap_min = st.number_input("Minute", 0, 105, 45, 1, key="ht_snap_min")
            with k3:
                hk_line = st.number_input("Match Corner Line", 3.5, 20.5, default_hk_line, 0.5, key="ht_hk_line")
            with k4:
                hk_over = st.number_input("HKJC Over", 1.01, 15.0, 1.85, 0.01, key="ht_hk_over")
            with k5:
                hk_under = st.number_input("HKJC Under", 1.01, 15.0, 1.85, 0.01, key="ht_hk_under")

            t1, t2, t3, t4, t5, t6 = st.columns(6)
            ht_h_ln = t1.number_input("Home Line", 0.0, 15.0, 0.0, 0.5, key="ht_h_ln")
            ht_h_o = t2.number_input("Home Over", 0.0, 15.0, 0.0, 0.01, key="ht_h_o")
            ht_h_u = t3.number_input("Home Under", 0.0, 15.0, 0.0, 0.01, key="ht_h_u")
            ht_a_ln = t4.number_input("Away Line", 0.0, 15.0, 0.0, 0.5, key="ht_a_ln")
            ht_a_o = t5.number_input("Away Over", 0.0, 15.0, 0.0, 0.01, key="ht_a_o")
            ht_a_u = t6.number_input("Away Under", 0.0, 15.0, 0.0, 0.01, key="ht_a_u")
            live_note = st.text_input("Optional Live Notes", key="ht_live_note")

            if st.button("Log HT Snapshot to Supabase", type="primary", width="stretch", disabled=bool(ht_err), key="ht_log_btn"):
                save_rec = dict(active_rec)
                save_rec.update({
                    "pre_match_mu": pre_mu,
                    "pre_match_mu_home": pre_mu_h,
                    "pre_match_mu_away": pre_mu_a,
                    "pre_match_sup": pre_sup,
                    "pre_match_kappa": pre_kap,
                    "pre_match_kappa_team": pre_kap_tm,
                    "pre_match_pinnacle_tg": anc_r["tg"],
                    "pre_match_corner_line": anc_r["corner_line"],
                    "anchor_source": anc_r["source"],
                    "snapshot_period": snap_period,
                    "snapshot_minute": int(snap_min),
                    "ht_hkjc_line": float(hk_line),
                    "ht_hkjc_over": float(hk_over),
                    "ht_hkjc_under": float(hk_under),
                    "ht_home_corner_line": float(ht_h_ln) if ht_h_ln > 0 else None,
                    "ht_home_over": float(ht_h_o) if ht_h_o > 1.0 else None,
                    "ht_home_under": float(ht_h_u) if ht_h_u > 1.0 else None,
                    "ht_away_corner_line": float(ht_a_ln) if ht_a_ln > 0 else None,
                    "ht_away_over": float(ht_a_o) if ht_a_o > 1.0 else None,
                    "ht_away_under": float(ht_a_u) if ht_a_u > 1.0 else None,
                    "live_notes": live_note.strip() or None,
                })
                ft_already = False
                if not df_ht.empty and "match_key" in df_ht.columns:
                    hit = df_ht[df_ht["match_key"] == save_rec["match_key"]]
                    if not hit.empty:
                        ft_already = bool(hit["ft_stats_synced"].iloc[0])
                ht_avail_cols = set(df_ht.columns.tolist()) if not df_ht.empty else None
                ok_log, msg_log = upsert_ht_hkjc_snapshot(
                    save_rec, ft_already_synced=ft_already, available_cols=ht_avail_cols
                )
                if ok_log:
                    load_ht_ft_stats_cached.clear()
                    st.success(msg_log)
                    st.rerun()
                else:
                    st.error(msg_log)

    # Section 8: Recent match_ht_ft_stats Rows (moved cleanly from old Tab 2)
    if not df_ht.empty:
        st.markdown("---")
        st.markdown("**7. Recent `match_ht_ft_stats` Rows (Copyable)**")
        show_cols = [
            c for c in [
                "match_date_utc", "league", "home_team", "away_team",
                "ht_home_goals", "ht_away_goals", "ht_home_corners", "ht_away_corners",
                "ft_home_corners", "ft_away_corners", "second_half_corners", "split_verified",
                "first_goal_minute", "first_red_card_minute", "snapshot_minute",
                "ht_hkjc_line", "ht_hkjc_over", "ht_hkjc_under",
                "pre_match_mu", "pre_match_mu_home", "pre_match_mu_away", "pre_match_sup",
                "ft_stats_synced", "hkjc_logged",
            ] if c in df_ht.columns
        ]
        render_copyable_table(
            df_ht[show_cols].head(40),
            formatters={
                "pre_match_mu": num_fmt(2),
                "pre_match_mu_home": num_fmt(2),
                "pre_match_mu_away": num_fmt(2),
                "pre_match_sup": num_fmt(2, signed=True),
            },
        )
