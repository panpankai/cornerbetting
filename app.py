import html
import math
import re
from datetime import timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st

from db import (
    bet_exists,
    check_cloud_connection,
    delete_bets_batch,
    get_logged_auto_match_keys,
    insert_bets,
    load_bets,
    load_hkjc_prematch_cache,
    load_scan_snapshot,
    make_match_key,
    save_hkjc_prematch_cache,
    update_bet,
)
from ht_ft import (
    build_ht_context_flags,
    compute_empirical_2h_share,
    fetch_espn_match_ht_ft,
    fetch_espn_scoreboard_events,
    load_ht_ft_stats,
    neutral_remaining_baseline,
    neutral_team_remaining_baselines,
    summarize_ht_game_states,
    upsert_ht_hkjc_snapshot,
)
from model import (
    HKT_TZ,
    LEAGUE_CONFIG,
    _espn_team_matches,
    build_corner_level_tables,
    calculate_ev,
    calculate_staking,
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
    grade_bet_outcome,
    normalize_team_name,
    now_hkt,
    pick_best_corner_play,
    train_polyu_bundle,
)

st.set_page_config(page_title="Corner Edge — PolyU Quantitative Corner Model", layout="wide")


# ============================================================
# Copyable Pure-HTML Table Helpers (Ctrl+A Friendly, Theme-Safe)
# ============================================================

def _inject_copy_table_css():
    css = (
        "<style>"
        ".copy-table-wrap{overflow-x:auto;margin:0.35rem 0 0.85rem 0;}"
        ".copy-table{width:100%;border-collapse:collapse;font-size:0.84rem;line-height:1.35;}"
        ".copy-table th,.copy-table td{border:1px solid rgba(128,128,128,0.32);padding:6px 9px;text-align:left;vertical-align:top;}"
        ".copy-table th{background-color:rgba(128,128,128,0.16);color:inherit;font-weight:600;white-space:nowrap;}"
        ".copy-table tbody tr:nth-child(even){background-color:rgba(128,128,128,0.06);}"
        ".copy-table-empty{font-size:0.85rem;opacity:0.8;padding:4px 0;}"
        "</style>"
    )
    st.markdown(css, unsafe_allow_html=True)


def _fmt_cell_default(val) -> str:
    if val is None:
        return "—"
    if isinstance(val, (bool, np.bool_)):
        return "True" if val else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return "—"
        if fval == 0.0:
            return "0"
        if abs(fval) < 1.0:
            return f"{fval:.4f}".rstrip("0").rstrip(".")
        if abs(fval - round(fval)) < 1e-9 and abs(fval) >= 100.0:
            return str(int(round(fval)))
        return f"{fval:.2f}".rstrip("0").rstrip(".")
    try:
        if pd.isna(val):
            return "—"
    except Exception:
        pass
    return str(val)


def _num_fmt(decimals: int = 2, prefix: str = "", suffix: str = "", signed: bool = False):
    def _fn(v):
        if v is None or (isinstance(v, (float, np.floating)) and (math.isnan(float(v)) or math.isinf(float(v)))):
            return "—"
        try:
            if pd.isna(v):
                return "—"
            fv = float(v)
        except Exception:
            return str(v)
        spec = f"{'+' if signed else ''}.{decimals}f"
        return f"{prefix}{format(fv, spec)}{suffix}"

    return _fn


def render_copyable_table(
    df: pd.DataFrame,
    formatters: dict | None = None,
    row_style_fn=None,
    col_styles: dict | None = None,
):
    """Render a plain DOM HTML table so Ctrl+A selects all headers and rows without canvas clicking."""
    if df is None or df.empty:
        st.markdown('<div class="copy-table-empty">No rows to display.</div>', unsafe_allow_html=True)
        return
    formatters = formatters or {}
    col_styles = col_styles or {}
    cols = list(df.columns)
    thead_cells = "".join(
        f'<th style="{html.escape(col_styles[c], quote=True)}">{html.escape(str(c))}</th>'
        if c in col_styles
        else f"<th>{html.escape(str(c))}</th>"
        for c in cols
    )
    body_rows = []
    for _, row in df.iterrows():
        rstyle = row_style_fn(row) if row_style_fn else ""
        tr_attr = f' style="{html.escape(rstyle, quote=True)}"' if rstyle else ""
        tds = []
        for c in cols:
            v = row[c]
            txt = str(formatters[c](v)) if c in formatters else _fmt_cell_default(v)
            td_attr = f' style="{html.escape(col_styles[c], quote=True)}"' if c in col_styles else ""
            tds.append(f"<td{td_attr}>{html.escape(txt)}</td>")
        body_rows.append(f"<tr{tr_attr}>{''.join(tds)}</tr>")
    html_out = (
        f'<div class="copy-table-wrap">'
        f'<table class="copy-table"><thead><tr>{thead_cells}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody></table></div>'
    )
    st.markdown(html_out, unsafe_allow_html=True)


def _validation_slice_checkboxes(key_prefix: str) -> tuple[str | None, str]:
    """
    Two checkboxes: Train (50%) and Holdout (20% Unseen).
    If both are checked, returns ('combined', 'Combined (70% Train + Holdout)').
    """
    cc1, cc2, cc3 = st.columns([1.2, 1.5, 2.3])
    with cc1:
        show_trn = st.checkbox("Train (50%)", value=False, key=f"{key_prefix}_chk_trn")
    with cc2:
        show_ho = st.checkbox("Holdout (20% Unseen)", value=True, key=f"{key_prefix}_chk_ho")
    with cc3:
        if show_trn and show_ho:
            st.caption("Showing: **Combined (70% Train + Holdout)**")
            return "combined", "Combined (70% Train + Holdout)"
        if show_trn:
            st.caption("Showing: **Train (50%)**")
            return "train", "Train (50%)"
        if show_ho:
            st.caption("Showing: **Holdout (20% Unseen)**")
            return "holdout", "Holdout (20% Unseen)"
        st.caption("Select at least one slice.")
        return None, "None"


def _is_upcoming_fixture(fx: dict, now_local, post_ko_grace_hours: float = 3.0) -> bool:
    """Keep upcoming fixtures AND recently kicked-off matches (within ~3h) so unfinished live matches stay visible."""
    ko_dt = pd.to_datetime(fx.get("kickoff_hkt"), errors="coerce")
    if pd.isna(ko_dt):
        return True
    if ko_dt.tzinfo is None:
        ko_dt = ko_dt.tz_localize(HKT_TZ)
    return ko_dt.to_pydatetime() >= (now_local - timedelta(hours=post_ko_grace_hours))


@st.cache_data(ttl=120, show_spinner=False)
def _fetch_espn_live_board_cached(league_name: str, ymds: tuple[str, ...]) -> list[dict]:
    """Lightweight 2-min cached ESPN scoreboard status lookup (0 API credits) for in-play vs finished filtering."""
    out = []
    for ymd in ymds:
        for ev in fetch_espn_scoreboard_events(league_name, ymd):
            comp = (ev.get("competitions") or [{}])[0]
            comps_tm = comp.get("competitors") or []
            hc = next((c for c in comps_tm if c.get("homeAway") == "home"), None)
            ac = next((c for c in comps_tm if c.get("homeAway") == "away"), None)
            if not hc or not ac:
                continue
            st_type = (comp.get("status") or {}).get("type") or {}
            st_name = str(st_type.get("name", "")).upper()
            st_state = str(st_type.get("state", "")).lower()
            short_detail = str(st_type.get("shortDetail") or st_type.get("description") or "").strip()
            completed = bool(st_type.get("completed")) or st_name in (
                "STATUS_FULL_TIME",
                "STATUS_FINAL_AET",
                "STATUS_FINAL_PEN",
                "STATUS_POSTPONED",
                "STATUS_CANCELED",
            )
            out.append({
                "home": str((hc.get("team") or {}).get("displayName", "")).strip(),
                "away": str((ac.get("team") or {}).get("displayName", "")).strip(),
                "completed": completed,
                "state": st_state,
                "short_detail": short_detail,
            })
    return out


def _hydrate_from_daily_snapshot(force: bool = False) -> tuple[bool, str]:
    """Load pre-scanned fixtures & corner scans from Supabase cache (0 Odds API credits)."""
    if st.session_state.get("snapshot_hydrated") and not force:
        return True, ""

    snap, snap_err = load_scan_snapshot()
    st.session_state["snapshot_hydrated"] = True

    if snap_err:
        st.session_state["daily_scan_meta"] = {"error": snap_err}
        return False, snap_err

    if not snap or snap.get("payload") is None:
        st.session_state["daily_scan_meta"] = None
        st.session_state["daily_corner_scans"] = []
        return False, "No daily GitHub scan snapshot found in Supabase yet."

    payload = snap.get("payload")
    scanned_at = snap.get("scanned_at_hkt", "—")
    rem_credits = snap.get("credits_remaining")
    now_local = now_hkt()

    fx_by_lg = {}
    corner_scans = []

    if isinstance(payload, dict):
        raw_fx_map = payload.get("fixtures_by_league") or {}
        if isinstance(raw_fx_map, dict):
            fx_by_lg = raw_fx_map
        raw_scans = payload.get("corner_scans") or []
        if isinstance(raw_scans, list):
            corner_scans = raw_scans
    elif isinstance(payload, list):
        # Backwards-compatible with list-only snapshots
        corner_scans = payload

    total_loaded = 0
    for lg, fx_list in fx_by_lg.items():
        if not isinstance(fx_list, list):
            continue
        upcoming = [fx for fx in fx_list if isinstance(fx, dict) and _is_upcoming_fixture(fx, now_local)]
        if force or lg not in st.session_state["fixtures_by_league"] or not st.session_state["fixtures_by_league"][lg]:
            st.session_state["fixtures_by_league"][lg] = upcoming
            st.session_state["odds_api_meta"][lg] = {
                "fetched_at": f"{scanned_at} (Daily Cache)",
                "remaining": rem_credits,
                "last_cost": "0 (cached)",
                "source": "cache",
            }
        total_loaded += len(upcoming)

    st.session_state["daily_corner_scans"] = corner_scans
    st.session_state["daily_scan_meta"] = {
        "scanned_at_hkt": scanned_at,
        "credits_remaining": rem_credits,
        "total_fixtures": total_loaded,
        "total_corner_scans": len(corner_scans),
        "leagues_cached": sorted(fx_by_lg.keys()),
        "error": None,
    }
    return True, f"Loaded daily cache from {scanned_at} ({total_loaded} upcoming fixtures, 0 API credits)."


@st.cache_data(ttl=90, show_spinner=False)
def _fetch_hkjc_chl_cached(custom_query: str = "") -> tuple[list[dict], str]:
    """Cached 90s HKJC Corner Hi/Lo (CHL) GraphQL pull including live in-play lines (0 API credits)."""
    return fetch_hkjc_corners_beta(known_teams=None, custom_query=custom_query or None, preevent_only=False)


def _auto_hydrate_hkjc_odds(team_stats: dict, custom_query: str = "", force: bool = False) -> None:
    """
    Automatically fetch HKJC CHL lines across all loaded leagues on page open (0 API credits):
      - Pre-match (`PREEVENT`) lines are saved to Supabase (`hkjc_prematch`) so they stay frozen after kickoff.
      - In-play (`FIRSTHALF`/`HALFTIME`/`SECONDHALF`) matches update ONLY live `running_corners` for display
        and NEVER overwrite the original pre-match HKJC odds/Signal.
    """
    if st.session_state.get("hkjc_hydrated") and not force:
        return

    if force:
        _fetch_hkjc_chl_cached.clear()

    prematch_cache = load_hkjc_prematch_cache()
    hkjc_rows, hkjc_msg = _fetch_hkjc_chl_cached(custom_query or "")
    st.session_state["hkjc_hydrated"] = True

    if not hkjc_rows:
        st.session_state["hkjc_last_preview"] = []
        lvl = "warning" if ("403" in hkjc_msg or "400" in hkjc_msg or "schema" in hkjc_msg.lower()) else "info"
        st.session_state["hkjc_fetch_status"] = (lvl, hkjc_msg)
    else:
        st.session_state["hkjc_last_preview"] = hkjc_rows

    matched_by_lg: dict[str, int] = {}
    cache_dirty = False
    now_str = now_hkt().strftime("%Y-%m-%d %H:%M HKT")

    for lg, loaded_fx in st.session_state.get("fixtures_by_league", {}).items():
        if not loaded_fx:
            matched_by_lg[lg] = 0
            continue
        known_lg_teams = list(team_stats.get(lg, {}).keys())
        fx_lookup: dict[tuple[str, str], list[dict]] = {}
        for fx in loaded_fx:
            fx_lookup.setdefault((fx["home_team"], fx["away_team"]), []).append(fx)

        cnt = 0
        for row in (hkjc_rows or []):
            h_norm, _ = normalize_team_name(row.get("raw_home", row.get("home", "")), known_lg_teams)
            a_norm, _ = normalize_team_name(row.get("raw_away", row.get("away", "")), known_lg_teams)
            cands = fx_lookup.get((h_norm, a_norm), [])
            if not cands:
                continue
            target_fx = cands[0]
            ev_id = target_fx["event_id"]
            mk = make_match_key(lg, target_fx["match_date"], target_fx["home_team"], target_fx["away_team"])

            if row.get("is_inplay"):
                # Live match: capture running corners only; NEVER overwrite frozen pre-match HKJC odds!
                if row.get("running_corners") is not None:
                    st.session_state["hkjc_live_corners"][ev_id] = int(row["running_corners"])
                continue

            existing_in = st.session_state["hkjc_inputs"].get(ev_id, {})
            new_ln = float(row["hkjc_line"])
            new_o = float(row["hkjc_over"]) if row.get("hkjc_over") else np.nan
            new_u = float(row["hkjc_under"]) if row.get("hkjc_under") else np.nan

            # Persist pre-match HKJC odds to Supabase cache so they survive page reload after kickoff
            old_pm = prematch_cache.get(mk) or {}
            cand_pm = {
                "line": new_ln,
                "over": None if pd.isna(new_o) else new_o,
                "under": None if pd.isna(new_u) else new_u,
                "match_date": target_fx["match_date"],
                "home_team": target_fx["home_team"],
                "away_team": target_fx["away_team"],
                "league": lg,
                "updated_hkt": now_str,
            }
            if (
                old_pm.get("line") != cand_pm["line"]
                or old_pm.get("over") != cand_pm["over"]
                or old_pm.get("under") != cand_pm["under"]
            ):
                prematch_cache[mk] = cand_pm
                cache_dirty = True

            if not force and existing_in.get("manual"):
                cnt += 1
                continue
            st.session_state["hkjc_inputs"][ev_id] = {
                "line": new_ln,
                "over": new_o,
                "under": new_u,
                "manual": False,
            }
            cnt += 1

        # Restore frozen pre-match HKJC odds from Supabase for any already-live match (or reloaded session)
        for fx in loaded_fx:
            ev_id = fx["event_id"]
            cur_in = st.session_state["hkjc_inputs"].get(ev_id)
            if cur_in and (
                cur_in.get("manual")
                or (pd.notna(cur_in.get("over")) or pd.notna(cur_in.get("under")))
            ):
                continue
            mk = make_match_key(lg, fx["match_date"], fx["home_team"], fx["away_team"])
            pm_saved = prematch_cache.get(mk)
            if not isinstance(pm_saved, dict):
                # Fallback lookup by (home_team, away_team) within ±1 day (covers UTC/HKT date shifts & raw keys)
                fx_dt = pd.to_datetime(fx["match_date"], errors="coerce")
                for cand in prematch_cache.values():
                    if not isinstance(cand, dict) or cand.get("line") is None:
                        continue
                    ch, _ = normalize_team_name(str(cand.get("home_team", "")), known_lg_teams)
                    ca, _ = normalize_team_name(str(cand.get("away_team", "")), known_lg_teams)
                    if ch != fx["home_team"] or ca != fx["away_team"]:
                        continue
                    cdt = pd.to_datetime(cand.get("match_date"), errors="coerce")
                    if pd.notna(fx_dt) and pd.notna(cdt) and abs((fx_dt - cdt).days) <= 1:
                        pm_saved = cand
                        break
            if isinstance(pm_saved, dict) and pm_saved.get("line") is not None:
                st.session_state["hkjc_inputs"][ev_id] = {
                    "line": float(pm_saved["line"]),
                    "over": float(pm_saved["over"]) if pm_saved.get("over") is not None else np.nan,
                    "under": float(pm_saved["under"]) if pm_saved.get("under") is not None else np.nan,
                    "manual": False,
                }
                cnt += 1

        matched_by_lg[lg] = cnt

    if cache_dirty:
        save_hkjc_prematch_cache(prematch_cache, now_str)

    st.session_state["hkjc_matched_by_league"] = matched_by_lg
    tot_matched = sum(matched_by_lg.values())
    if hkjc_rows:
        st.session_state["hkjc_fetch_status"] = (
            "success" if tot_matched > 0 else "info",
            f"{hkjc_msg} Auto-matched {tot_matched} Big Five fixture(s).",
        )


_inject_copy_table_css()


# ============================================================
# Session State Boot
# ============================================================

if "fixtures_by_league" not in st.session_state:
    st.session_state["fixtures_by_league"] = {}

if "hkjc_inputs" not in st.session_state:
    st.session_state["hkjc_inputs"] = {}

if "hkjc_live_corners" not in st.session_state:
    st.session_state["hkjc_live_corners"] = {}

if "odds_api_meta" not in st.session_state:
    st.session_state["odds_api_meta"] = {}

if "hkjc_fetch_status" not in st.session_state:
    st.session_state["hkjc_fetch_status"] = None

if "hkjc_last_preview" not in st.session_state:
    st.session_state["hkjc_last_preview"] = []

if "hkjc_hydrated" not in st.session_state:
    st.session_state["hkjc_hydrated"] = False

if "hkjc_matched_by_league" not in st.session_state:
    st.session_state["hkjc_matched_by_league"] = {}

if "auto_scan_report" not in st.session_state:
    st.session_state["auto_scan_report"] = {}

if "snapshot_hydrated" not in st.session_state:
    st.session_state["snapshot_hydrated"] = False

if "daily_scan_meta" not in st.session_state:
    st.session_state["daily_scan_meta"] = None

if "daily_corner_scans" not in st.session_state:
    st.session_state["daily_corner_scans"] = []

if "ht_events" not in st.session_state:
    st.session_state["ht_events"] = []

if "ht_active_rec" not in st.session_state:
    st.session_state["ht_active_rec"] = None


# ============================================================
# Sidebar Controls
# ============================================================

st.sidebar.title("Corner Edge Engine")

st.sidebar.subheader("Live Prediction Engine")
model_mode = st.sidebar.radio(
    "Active Live Model (Tabs 1–2 & Auto Book)",
    ["Production (100% Up-to-Date)", "Validation Split (Causal 50%)"],
    index=0,
    help=(
        "Production trains through the latest match using causal 120d half-life decayed league anchors "
        "(recommended for live betting). Validation Split uses the Tab 4 model frozen at Train 50%."
    ),
)
use_prod_model = model_mode.startswith("Production")
model_tag = "Prod HC+AC" if use_prod_model else "Val HC+AC"

st.sidebar.subheader("Staking & Confidence Settings")
flat_unit = st.sidebar.number_input("Even (Flat) Bet Size ($)", min_value=10.0, max_value=10000.0, value=100.0, step=10.0)
sizing_mode = st.sidebar.radio("Confidence Bet Sizing", ["EV Tiers", "Quarter-Kelly"], horizontal=True)
bankroll = st.sidebar.number_input("Bankroll ($ for Quarter-Kelly)", min_value=200.0, max_value=500000.0, value=2000.0, step=100.0)
min_ev_threshold = st.sidebar.slider("Min +EV Edge Threshold (%)", 0.0, 15.0, 3.0, 0.5)
horizon_days = st.sidebar.slider("Fixture Horizon (Days)", 1, 14, 7, 1)

st.sidebar.markdown("---")
api_key = ""
hkjc_gql_query = ""
try:
    api_key = str(st.secrets.get("ODDS_API_KEY", "")).strip()
    hkjc_gql_query = str(st.secrets.get("HKJC_GQL_QUERY", "")).strip()
except Exception:
    api_key = ""
    hkjc_gql_query = ""

if not api_key:
    api_key = st.sidebar.text_input("The Odds API Key", type="password").strip()
else:
    st.sidebar.success("Odds API Key: Connected")

db_ok, db_msg = check_cloud_connection()
if db_ok:
    st.sidebar.success(f"Cloud DB: {db_msg}")
    _hydrate_from_daily_snapshot(force=False)
else:
    st.sidebar.error(f"Cloud DB Error: {db_msg}")

if st.sidebar.button("Refresh Model & Recheck Connections", width="stretch"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.session_state["snapshot_hydrated"] = False
    st.session_state["hkjc_hydrated"] = False
    st.rerun()


# ============================================================
# Load Historical Data & Train PolyU Model (Cached)
# ============================================================

with st.spinner("Loading Big Five historical corner data & training PolyU Negative Binomial models..."):
    raw_df, fetch_notes = fetch_all_football_data()

if raw_df.empty:
    st.error("Could not download historical CSVs from football-data.co.uk. Please retry shortly.")
    st.stop()

bundle = train_polyu_bundle(raw_df, len(raw_df), str(raw_df["Date"].max()))
val_model = bundle["model"]
val_encoder = bundle["encoder"]
model = bundle["prod_model"] if use_prod_model else val_model
encoder = bundle["prod_encoder"] if use_prod_model else val_encoder
team_stats = bundle["team_stats"]
league_defaults = bundle["league_defaults"]
prod_meta = bundle["prod_meta"]

# Auto-load live HKJC Corner Hi/Lo odds across all cached leagues on page open (0 API credits)
_auto_hydrate_hkjc_odds(team_stats, custom_query=hkjc_gql_query, force=False)

st.title("Corner Edge — Big Five Quantitative Corner Engine")
active_window = (
    f"{prod_meta['train_date_min']} → {prod_meta['train_date_max']} ({prod_meta['train_n']:,} matches, {prod_meta['anchor_mode']})"
    if use_prod_model
    else f"{bundle['metrics']['train_date_min']} → {bundle['metrics']['train_date_max']} ({bundle['metrics']['train_n']:,} matches)"
)
st.caption(
    f"Active Engine: **{model_tag}** ({active_window}) | "
    f"Updated {bundle['updated_at']}"
)

tab_slate, tab_ht, tab_ledger, tab_diag = st.tabs([
    "Upcoming Slate (+EV Scanner)",
    "Live HT Tracker (Phase 2)",
    "Bet Ledger, Auto-Settle & Drivers",
    "Model Validation",
])


# ============================================================
# TAB 1: UPCOMING SLATE & INLINE HKJC SCANNER
# ============================================================

def _ev_action_row_css(row) -> str:
    tag = str(row.get("HO Edge Tag", ""))
    if "🟢" in tag:
        return "background-color: #d4edda; color: #155724; font-weight: 600;"
    if "🔴" in tag:
        return "background-color: #f8d7da; color: #721c24; font-weight: 600;"
    return "background-color: #fff3cd; color: #856404; font-weight: 600;"


with tab_slate:
    st.subheader("Upcoming Fixtures — Fair Odds & Inline HKJC EV Scanner")

    dmeta = st.session_state.get("daily_scan_meta")
    if dmeta and not dmeta.get("error"):
        rem_txt = str(dmeta["credits_remaining"]) if dmeta.get("credits_remaining") is not None else "—"
        st.info(
            f"**Daily GitHub Auto-Cache Active (0 API credits used here):** Last scanned **{dmeta['scanned_at_hkt']}** · "
            f"**{dmeta['total_fixtures']}** upcoming fixture(s) cached across {len(dmeta.get('leagues_cached', []))} league(s) · "
            f"**{dmeta['total_corner_scans']}** EU corner scan(s) · Odds API credits left: **{rem_txt}**."
        )
    elif dmeta and dmeta.get("error"):
        st.caption(f"Daily cache unavailable ({dmeta['error']}).")

    all_leagues_list = [lg for lg in ["EPL", "La Liga", "Serie A", "Bundesliga", "Ligue 1"] if lg in LEAGUE_CONFIG]

    # Initialize checkbox states for the Select Leagues dropdown popover
    if "t1_lg_chk_all" not in st.session_state:
        st.session_state["t1_lg_chk_all"] = True
    for _lg_opt in all_leagues_list:
        if f"t1_lg_chk_{_lg_opt}" not in st.session_state:
            st.session_state[f"t1_lg_chk_{_lg_opt}"] = True

    def _on_t1_select_all():
        val = bool(st.session_state["t1_lg_chk_all"])
        for _lg in all_leagues_list:
            st.session_state[f"t1_lg_chk_{_lg}"] = val

    def _on_t1_single_lg():
        st.session_state["t1_lg_chk_all"] = all(
            bool(st.session_state.get(f"t1_lg_chk_{_lg}", True)) for _lg in all_leagues_list
        )

    def _on_t1_reset_leagues():
        st.session_state["t1_lg_chk_all"] = True
        for _lg in all_leagues_list:
            st.session_state[f"t1_lg_chk_{_lg}"] = True

    cur_selected_preview = [lg for lg in all_leagues_list if st.session_state.get(f"t1_lg_chk_{lg}", True)]
    if len(cur_selected_preview) == len(all_leagues_list):
        lg_drop_label = f"Select Leagues: All ({len(all_leagues_list)}/{len(all_leagues_list)})"
    elif len(cur_selected_preview) == 0:
        lg_drop_label = f"Select Leagues: None (0/{len(all_leagues_list)})"
    elif len(cur_selected_preview) <= 2:
        lg_drop_label = f"Select Leagues: {', '.join(cur_selected_preview)}"
    else:
        lg_drop_label = f"Select Leagues: {len(cur_selected_preview)}/{len(all_leagues_list)} Selected"

    fc0, fc1, fc2 = st.columns([1.8, 1.8, 2.8])
    with fc0:
        if st.button("🔄 Refresh Cache & HKJC Odds (0 credits)", type="primary", width="stretch"):
            _fetch_espn_live_board_cached.clear()
            if db_ok:
                _hydrate_from_daily_snapshot(force=True)
            _auto_hydrate_hkjc_odds(team_stats, custom_query=hkjc_gql_query, force=True)
            st.rerun()
    with fc1:
        with st.popover(lg_drop_label, width="stretch"):
            st.checkbox("Select All", key="t1_lg_chk_all", on_change=_on_t1_select_all)
            st.divider()
            for _lg_opt in all_leagues_list:
                st.checkbox(_lg_opt, key=f"t1_lg_chk_{_lg_opt}", on_change=_on_t1_single_lg)
            st.divider()
            st.button("Reset", width="stretch", on_click=_on_t1_reset_leagues, key="t1_lg_reset_btn")
    with fc2:
        tot_matched_hkjc = sum(st.session_state.get("hkjc_matched_by_league", {}).values())
        tot_hkjc_chl = len(st.session_state.get("hkjc_last_preview", []))
        rem_s = dmeta.get("credits_remaining") if (dmeta and not dmeta.get("error")) else None
        rem_part = f" | Credits Left: **{rem_s}**" if rem_s is not None else ""
        st.caption(
            f"Auto-loads Daily Cache + Frozen/Live HKJC CHL (**0 credits**) | "
            f"HKJC CHL: **{tot_matched_hkjc}** matched ({tot_hkjc_chl} live){rem_part}."
        )

    selected_leagues = [lg for lg in all_leagues_list if st.session_state.get(f"t1_lg_chk_{lg}", True)]

    if st.session_state["hkjc_fetch_status"]:
        lvl, msg = st.session_state["hkjc_fetch_status"]
        if lvl == "warning":
            st.warning(msg)

    # Combine cached fixtures across all selected leagues + keep unfinished/live matches visible
    now_filter = now_hkt()
    recent_ymds_by_lg: dict[str, set[str]] = {}
    parsed_fx_meta: list[tuple[str, dict, float | None, str]] = []
    for lg_k in selected_leagues:
        for fx in st.session_state["fixtures_by_league"].get(lg_k, []):
            ko_str = str(fx.get("kickoff_hkt") or "")
            ko_dt = pd.to_datetime(ko_str, errors="coerce")
            if pd.isna(ko_dt):
                parsed_fx_meta.append((lg_k, fx, None, "9999-99-99 99:99"))
                continue
            if ko_dt.tzinfo is None:
                ko_dt = ko_dt.tz_localize(HKT_TZ)
            ko_py = ko_dt.to_pydatetime()
            hrs_diff = (ko_py - now_filter).total_seconds() / 3600.0
            parsed_fx_meta.append((lg_k, fx, hrs_diff, ko_dt.strftime("%Y-%m-%d %H:%M")))
            if -3.0 <= hrs_diff < 0.0:
                ko_utc = ko_py.astimezone(timezone.utc)
                s_ymds = recent_ymds_by_lg.setdefault(lg_k, set())
                s_ymds.add(ko_utc.strftime("%Y%m%d"))
                s_ymds.add((ko_utc - timedelta(days=1)).strftime("%Y%m%d"))

    espn_live_by_lg = {
        lg_k: _fetch_espn_live_board_cached(lg_k, tuple(sorted(ymds)))
        for lg_k, ymds in recent_ymds_by_lg.items()
    }

    fixtures_with_lg: list[tuple[str, dict, str]] = []
    live_badge_by_ev: dict[str, str] = {}
    for lg_k, fx, hrs_diff, sort_ko in parsed_fx_meta:
        if hrs_diff is None:
            fixtures_with_lg.append((lg_k, fx, sort_ko))
            continue
        if 0.0 <= hrs_diff <= horizon_days * 24.0:
            fixtures_with_lg.append((lg_k, fx, sort_ko))
        elif -3.0 <= hrs_diff < 0.0:
            h_nm = str(fx.get("home_team", ""))
            a_nm = str(fx.get("away_team", ""))
            espn_hit = next(
                (
                    ev for ev in espn_live_by_lg.get(lg_k, [])
                    if _espn_team_matches(ev["home"], h_nm) and _espn_team_matches(ev["away"], a_nm)
                ),
                None,
            )
            if espn_hit is not None:
                if espn_hit["completed"]:
                    continue  # Match is confirmed finished on ESPN
                sd = espn_hit["short_detail"]
                badge = f"⚪ {sd or 'Pre'}" if espn_hit["state"] == "pre" else f"🔵 {sd or 'LIVE'}"
                live_badge_by_ev[fx["event_id"]] = badge
                fixtures_with_lg.append((lg_k, fx, sort_ko))
            elif hrs_diff >= -2.1:
                live_badge_by_ev[fx["event_id"]] = "🔵 LIVE"
                fixtures_with_lg.append((lg_k, fx, sort_ko))

    # Sort strictly chronologically by Kickoff (HKT) across all selected leagues
    fixtures_with_lg.sort(key=lambda item: (item[2], item[0], str(item[1].get("home_team", ""))))
    fixtures = [item[1] for item in fixtures_with_lg]
    fx_league_by_id = {item[1]["event_id"]: item[0] for item in fixtures_with_lg}

    if not fixtures and st.session_state["hkjc_last_preview"]:
        with st.expander(f"Preview Fetched HKJC CHL Lines ({len(st.session_state['hkjc_last_preview'])})", expanded=True):
            render_copyable_table(
                pd.DataFrame(st.session_state["hkjc_last_preview"])[
                    ["tournament", "raw_home", "raw_away", "hkjc_line", "hkjc_over", "hkjc_under"]
                ],
                formatters={
                    "hkjc_line": _num_fmt(1),
                    "hkjc_over": _num_fmt(2),
                    "hkjc_under": _num_fmt(2),
                },
            )

    if not selected_leagues:
        st.info("Select at least one league above to view upcoming fixtures.")
    elif not fixtures:
        st.info(
            f"No fixtures loaded for {', '.join(selected_leagues)} in the next {horizon_days} day(s). "
            "Try clicking **Refresh Cache & HKJC Odds** above or increasing **Fixture Horizon** in the sidebar."
        )
    else:
        slate_rows = []
        actionable_cards = []
        recordable_picks = []

        for fx_lg, fx, _ in fixtures_with_lg:
            ev_id = fx["event_id"]
            h_team = fx["home_team"]
            a_team = fx["away_team"]
            profiles = team_stats.get(fx_lg, {})

            tg, sup = extract_tg_sup(
                [fx["odds_h"], fx["odds_d"], fx["odds_a"]],
                [fx["odds_o"], fx["odds_u"]],
                goal_line=fx["goal_line"],
            )
            h_for, h_ag, h_ok, _ = get_team_venue_stats(team_stats, league_defaults, fx_lg, h_team, side="H")
            a_for, a_ag, a_ok, _ = get_team_venue_stats(team_stats, league_defaults, fx_lg, a_team, side="A")
            hs_for, hs_ag = get_team_venue_shots(team_stats, league_defaults, fx_lg, h_team, side="H")
            as_for, as_ag = get_team_venue_shots(team_stats, league_defaults, fx_lg, a_team, side="A")
            pred = model.predict_fixture(
                encoder, fx_lg, tg, sup, h_for, h_ag, a_for, a_ag,
                home_shots_for=hs_for, home_shots_ag=hs_ag,
                away_shots_for=as_for, away_shots_ag=as_ag,
                league_defaults=league_defaults,
            )

            _, _, _, f95_o, f95_u = model.fair_odds_for_line(pred["mu_total"], pred["kappa"], 9.5)
            _, _, _, f105_o, f105_u = model.fair_odds_for_line(pred["mu_total"], pred["kappa"], 10.5)

            saved = st.session_state["hkjc_inputs"].get(ev_id, {})
            hkjc_line = float(saved.get("line", 9.5))
            hkjc_over = saved.get("over", np.nan)
            hkjc_under = saved.get("under", np.nan)

            has_o = pd.notna(hkjc_over) and float(hkjc_over) > 1.0
            has_u = pd.notna(hkjc_under) and float(hkjc_under) > 1.0

            is_live_match = ev_id in live_badge_by_ev
            run_c = st.session_state["hkjc_live_corners"].get(ev_id)

            # Always evaluate Signal / HO Edge Tag / HO 20% Win% / HO Sim ROI / HKJC vs BE
            # using the original pre-match model & frozen pre-match HKJC odds (never altered by live odds).
            p_o, p_u, p_push = model.prob_ou(pred["mu_total"], pred["kappa"], hkjc_line)
            ev_o = calculate_ev(p_o, float(hkjc_over), p_push) if has_o else np.nan
            ev_u = calculate_ev(p_u, float(hkjc_under), p_push) if has_u else np.nan

            if has_o and (not has_u or ev_o >= ev_u):
                best_side, best_ev, best_prob, best_odds = "Over", ev_o, p_o, float(hkjc_over)
            elif has_u:
                best_side, best_ev, best_prob, best_odds = "Under", ev_u, p_u, float(hkjc_under)
            else:
                best_side, best_ev, best_prob, best_odds = None, np.nan, np.nan, np.nan

            ho_tag = "—"
            ho_wr_cell = "—"
            ho_sim_roi_cell = "—"
            odds_vs_be_cell = "—"
            ho_info = None

            if best_side is not None:
                ho_info = evaluate_holdout_play_worth(
                    bundle,
                    fx_lg,
                    hkjc_line,
                    best_side,
                    best_prob,
                    offered_odds=best_odds,
                    vig_margin=0.07,
                )
                ho_tag = ho_info["tag"]
                ho_wr_cell = ho_info["ho_wr_cell"]
                ho_sim_roi_cell = ho_info["ho_sim_roi_cell"]
                odds_vs_be_cell = ho_info["odds_vs_be_cell"]

                staking = calculate_staking(
                    best_prob, best_odds, best_ev, push_prob=p_push,
                    flat_unit=flat_unit, bankroll=bankroll,
                    sizing_mode=sizing_mode, min_ev_threshold=min_ev_threshold,
                )
                if staking["is_play"]:
                    signal = f"{ho_info['short_code']} BUY ({staking['confidence_tier']})"
                else:
                    signal = "PASS"
            else:
                staking = {"is_play": False, "confidence_tier": "Awaiting HKJC", "kelly_pct": 0.0, "flat_stake": 0.0, "conf_stake": 0.0}
                signal = "No Pre-Match HKJC" if is_live_match else "Awaiting HKJC"

            hp = profiles.get(h_team, {})
            ap = profiles.get(a_team, {})
            h_sh = hp.get("avg_shots_for", np.nan)
            a_sh = ap.get("avg_shots_for", np.nan)
            comb_shots = (h_sh + a_sh) if (pd.notna(h_sh) and pd.notna(a_sh)) else np.nan
            ht_vals = [v for v in (hp.get("ht_0_0_rate", np.nan), ap.get("ht_0_0_rate", np.nan)) if pd.notna(v)]
            avg_ht00 = float(np.mean(ht_vals) * 100.0) if ht_vals else np.nan

            match_disp = f"{h_team} vs {a_team}" + ("" if (h_ok and a_ok) else " *")
            ko_disp = fx["kickoff_hkt"]
            if is_live_match:
                c_part = f" · C={int(run_c)}" if run_c is not None else ""
                ko_disp = f"{ko_disp} ({live_badge_by_ev[ev_id]}{c_part})"

            slate_rows.append({
                "event_id": ev_id,
                "Kickoff (HKT)": ko_disp,
                "League": fx_lg,
                "Match": match_disp,
                "Signal": signal,
                "HO Edge Tag": ho_tag,
                "HO 20% Win%": ho_wr_cell,
                "HO Sim ROI": ho_sim_roi_cell,
                "HKJC vs BE": odds_vs_be_cell,
                "TG": round(tg, 2),
                "SUP": round(sup, 2),
                "Exp Total": round(pred["mu_total"], 2),
                "Fair 9.5 (O/U)": f"{f95_o:.2f} / {f95_u:.2f}" if pd.notna(f95_o) and pd.notna(f95_u) else "—",
                "Fair 10.5 (O/U)": f"{f105_o:.2f} / {f105_u:.2f}" if pd.notna(f105_o) and pd.notna(f105_u) else "—",
                "Comb Shots/G": round(comb_shots, 1) if pd.notna(comb_shots) else np.nan,
                "Avg HT 0-0 %": f"{avg_ht00:.0f}%" if pd.notna(avg_ht00) else "—",
                "HKJC Line": hkjc_line,
                "HKJC Over": float(hkjc_over) if has_o else np.nan,
                "HKJC Under": float(hkjc_under) if has_u else np.nan,
                "Best EV %": round(best_ev, 2) if pd.notna(best_ev) else np.nan,
                "Even Stake": staking["flat_stake"],
                "Conf Stake": staking["conf_stake"],
            })

            if staking["is_play"] and ho_info is not None and not is_live_match:
                actionable_cards.append({
                    "Kickoff (HKT)": ko_disp,
                    "League": fx_lg,
                    "Match": match_disp,
                    "Pick": f"{ho_info['short_code']} ({best_side} {hkjc_line:.1f})",
                    "HKJC Odds": round(best_odds, 2),
                    "Model P %": round(best_prob * 100.0, 1),
                    "Best EV %": round(best_ev, 2),
                    "HO Edge Tag": ho_info["tag"],
                    "HO 20% Win%": ho_info["ho_wr_cell"],
                    "HO Sim ROI": ho_info["ho_sim_roi_cell"],
                    "HKJC vs BE": ho_info["odds_vs_be_cell"],
                    "HO League Raw WR": ho_info["raw_wn"],
                    "Combined 70% WR": ho_info["combined_wn"],
                    "Even Stake": staking["flat_stake"],
                    "Conf Stake": staking["conf_stake"],
                })
                recordable_picks.append({
                    "bet_source": "manual_hkjc",
                    "match_key": make_match_key(fx_lg, fx["match_date"], h_team, a_team),
                    "match_date": fx["match_date"],
                    "kickoff_hkt": fx["kickoff_hkt"],
                    "league": fx_lg,
                    "home_team": h_team,
                    "away_team": a_team,
                    "bet_side": best_side,
                    "line": float(hkjc_line),
                    "odds": float(best_odds),
                    "model_exp_corners": round(pred["mu_total"], 2),
                    "model_prob": round(best_prob * 100.0, 1),
                    "model_ev_pct": round(best_ev, 2),
                    "tg": round(tg, 2),
                    "sup": round(sup, 2),
                    "confidence_tier": staking["confidence_tier"],
                    "kelly_pct": staking["kelly_pct"],
                    "flat_stake": staking["flat_stake"],
                    "conf_stake": staking["conf_stake"],
                    "status": "Pending",
                    "notes": f"HKJC Slate ({fx['odds_source']}) [{model_tag}] | H {pred['mu_home']:.2f}/A {pred['mu_away']:.2f} | {ho_info['worth_short']}",
                })

        df_slate = pd.DataFrame(slate_rows)
        event_ids = df_slate["event_id"].tolist()
        display_cols = [c for c in df_slate.columns if c != "event_id"]
        editable_cols = ["HKJC Line", "HKJC Over", "HKJC Under"]
        disabled_cols = [c for c in display_cols if c not in editable_cols]

        st.caption(
            "Compare **Fair 9.5 / 10.5 (O/U)** against HKJC's board. **View (Copyable)** renders plain HTML so `Ctrl+A` "
            "or dragging copies headers & rows directly; switch to **Edit HKJC Odds** to type lines/odds manually. (`*` = league-average fallback.)"
        )

        slate_mode = st.radio(
            "Slate Table Mode",
            ["View (Copyable)", "Edit HKJC Odds"],
            horizontal=True,
            label_visibility="collapsed",
            key="slate_mode_multi",
        )

        edited_slate = None
        if slate_mode == "View (Copyable)":
            render_copyable_table(
                df_slate[display_cols],
                formatters={
                    "TG": _num_fmt(2),
                    "SUP": _num_fmt(2, signed=True),
                    "Exp Total": _num_fmt(2),
                    "Comb Shots/G": _num_fmt(1),
                    "HKJC Line": _num_fmt(1),
                    "HKJC Over": _num_fmt(2),
                    "HKJC Under": _num_fmt(2),
                    "Best EV %": _num_fmt(2, suffix="%", signed=True),
                    "Even Stake": _num_fmt(0, prefix="$"),
                    "Conf Stake": _num_fmt(0, prefix="$"),
                },
                col_styles={
                    "Kickoff (HKT)": "white-space:nowrap;",
                    "League": "white-space:nowrap;",
                    "Exp Total": "white-space:nowrap;",
                    "HO 20% Win%": "white-space:nowrap;",
                    "HO Sim ROI": "white-space:nowrap;",
                    "HKJC vs BE": "white-space:nowrap;",
                },
            )
        else:
            edited_slate = st.data_editor(
                df_slate[display_cols],
                width="stretch",
                hide_index=True,
                disabled=disabled_cols,
                column_config={
                    "TG": st.column_config.NumberColumn("TG", format="%.2f"),
                    "SUP": st.column_config.NumberColumn("SUP", format="%+.2f"),
                    "Exp Total": st.column_config.NumberColumn("Exp Total", format="%.2f"),
                    "HKJC Line": st.column_config.NumberColumn("HKJC Line", min_value=5.5, max_value=16.5, step=0.5, format="%.1f"),
                    "HKJC Over": st.column_config.NumberColumn("HKJC Over", min_value=1.01, max_value=15.0, step=0.01, format="%.2f"),
                    "HKJC Under": st.column_config.NumberColumn("HKJC Under", min_value=1.01, max_value=15.0, step=0.01, format="%.2f"),
                    "Best EV %": st.column_config.NumberColumn("Best EV %", format="%+.2f%%"),
                    "Even Stake": st.column_config.NumberColumn("Even Stake", format="$%.0f"),
                    "Conf Stake": st.column_config.NumberColumn("Conf Stake", format="$%.0f"),
                },
                key="slate_editor_multi",
            )

        if slate_mode == "Edit HKJC Odds":
            b1, b2, b3 = st.columns([1.8, 2.2, 1.4])
            with b1:
                if st.button("Apply HKJC Odds & Recalculate EV", type="primary", width="stretch"):
                    ed_reset = edited_slate.reset_index(drop=True)
                    fx_by_id = {f["event_id"]: f for f in fixtures}
                    pm_cache = load_hkjc_prematch_cache() if db_ok else {}
                    pm_dirty = False
                    now_str = now_hkt().strftime("%Y-%m-%d %H:%M HKT")
                    for ev_id, (_, ed_row) in zip(event_ids, ed_reset.iterrows()):
                        has_manual_odds = pd.notna(ed_row["HKJC Over"]) or pd.notna(ed_row["HKJC Under"])
                        ln_v = float(ed_row["HKJC Line"]) if pd.notna(ed_row["HKJC Line"]) else 9.5
                        ov_v = float(ed_row["HKJC Over"]) if pd.notna(ed_row["HKJC Over"]) else np.nan
                        un_v = float(ed_row["HKJC Under"]) if pd.notna(ed_row["HKJC Under"]) else np.nan
                        st.session_state["hkjc_inputs"][ev_id] = {
                            "line": ln_v,
                            "over": ov_v,
                            "under": un_v,
                            "manual": bool(has_manual_odds),
                        }
                        if db_ok and has_manual_odds and ev_id in fx_by_id:
                            tfx = fx_by_id[ev_id]
                            tfx_lg = fx_league_by_id.get(ev_id, tfx.get("league", "EPL"))
                            mk = make_match_key(tfx_lg, tfx["match_date"], tfx["home_team"], tfx["away_team"])
                            pm_cache[mk] = {
                                "line": ln_v,
                                "over": None if pd.isna(ov_v) else ov_v,
                                "under": None if pd.isna(un_v) else un_v,
                                "match_date": tfx["match_date"],
                                "home_team": tfx["home_team"],
                                "away_team": tfx["away_team"],
                                "league": tfx_lg,
                                "updated_hkt": now_str,
                            }
                            pm_dirty = True
                    if pm_dirty:
                        save_hkjc_prematch_cache(pm_cache, now_str)
                    st.rerun()
        else:
            b2, b3 = st.columns([2.2, 1.4])

        with b2:
            if st.button(
                f"Record {len(recordable_picks)} Verified +EV Pick(s)",
                type="primary" if slate_mode == "View (Copyable)" else "secondary",
                width="stretch",
                disabled=len(recordable_picks) == 0,
            ):
                existing, load_err = load_bets()
                if load_err:
                    st.warning(load_err)
                new_picks = [p for p in recordable_picks if not bet_exists(existing, p)]
                skipped = len(recordable_picks) - len(new_picks)
                if new_picks:
                    cnt, msg = insert_bets(new_picks)
                    if cnt > 0:
                        st.success(f"{msg} (Skipped {skipped} duplicate(s).)")
                    else:
                        st.error(msg)
                else:
                    st.info(f"All {len(recordable_picks)} pick(s) are already in your ledger.")
        with b3:
            if st.button("Reset to Auto HKJC Odds", width="stretch"):
                for ev_id in event_ids:
                    st.session_state["hkjc_inputs"].pop(ev_id, None)
                _auto_hydrate_hkjc_odds(team_stats, custom_query=hkjc_gql_query, force=True)
                st.rerun()

        if actionable_cards:
            st.markdown(f"#### 🎯 Color-Coded Actionable +EV Plays ({len(actionable_cards)})")
            df_act = pd.DataFrame(actionable_cards).sort_values("Best EV %", ascending=False).reset_index(drop=True)
            render_copyable_table(
                df_act,
                formatters={
                    "HKJC Odds": _num_fmt(2),
                    "Model P %": _num_fmt(1, suffix="%"),
                    "Best EV %": _num_fmt(2, suffix="%", signed=True),
                    "Even Stake": _num_fmt(0, prefix="$"),
                    "Conf Stake": _num_fmt(0, prefix="$"),
                },
                col_styles={
                    "HO 20% Win%": "white-space:nowrap;",
                    "HO Sim ROI": "white-space:nowrap;",
                    "HKJC vs BE": "white-space:nowrap;",
                },
                row_style_fn=_ev_action_row_css,
            )

        # Cached daily EU/Pinnacle corner-odds scan results (0 API credits)
        cached_scans = [
            s for s in st.session_state.get("daily_corner_scans", [])
            if isinstance(s, dict) and s.get("league") in selected_leagues
        ]
        cached_scans.sort(key=lambda s: str(s.get("kickoff_hkt") or ""))
        if cached_scans:
            with st.expander(
                f"🤖 Daily GitHub Auto-Scan Corner Results ({len(cached_scans)} match(es), 0 credits)",
                expanded=True,
            ):
                cs_rows = []
                for s in cached_scans:
                    bp = s.get("best_play") or {}
                    play_str = (
                        f"{bp.get('bet_side')} {bp.get('line')} @ {bp.get('odds'):.2f} ({bp.get('source', 'EU')})"
                        if bp
                        else "—"
                    )
                    cs_rows.append({
                        "Kickoff (HKT)": s.get("kickoff_hkt", "—"),
                        "League": s.get("league", "—"),
                        "Match": f"{s.get('home_team', '')} vs {s.get('away_team', '')}",
                        "Exp Total": s.get("mu_total"),
                        "κ̂": s.get("kappa"),
                        "Decision": s.get("decision", "—"),
                        "EU Best Play": play_str,
                        "EV %": bp.get("model_ev_pct") if bp else np.nan,
                        "Model P %": bp.get("model_prob") if bp else np.nan,
                        "Holdout Ref": s.get("holdout_worth", "—"),
                    })
                render_copyable_table(
                    pd.DataFrame(cs_rows),
                    formatters={
                        "Exp Total": _num_fmt(2),
                        "κ̂": _num_fmt(1),
                        "EV %": _num_fmt(2, suffix="%", signed=True),
                        "Model P %": _num_fmt(1, suffix="%"),
                    },
                )

        st.markdown("---")
        with st.expander(
            f"Manual Auto Model Book Scanner — Pinnacle/EU Corners [{model_tag}] (1 credit / match / region)",
            expanded=False,
        ):
            st.caption(
                f"Optional manual trigger (GitHub Actions already runs near-closing auto-scanning every 2 hours). Uses **{model_tag}** to scan "
                f"`alternate_totals_corners` per event inside the kickoff window and log the best `+EV ≥ {min_ev_threshold:.1f}%` "
                "bet straight into **Auto Model Book (`auto_pinnacle`)**. Already-logged `match_key`s are skipped **before** calling the API."
            )
            ac1, ac2, ac3 = st.columns([1.8, 1.0, 1.0])
            with ac1:
                win_min, win_max = st.slider(
                    "Kickoff Lock-In Window (hours from now)",
                    min_value=0,
                    max_value=168,
                    value=(2, 24),
                    step=1,
                    key="auto_win_multi",
                )
            with ac2:
                corner_regions = st.selectbox(
                    "Odds API Region(s)",
                    ["eu", "eu,uk"],
                    index=0,
                    help="eu = 1 credit/match (Pinnacle priority). eu,uk = 2 credits/match.",
                    key="auto_reg_multi",
                )
            with ac3:
                auto_min_prob = st.number_input(
                    "Min Model Prob (%)",
                    min_value=0.0,
                    max_value=65.0,
                    value=40.0,
                    step=5.0,
                    help="Default 40% (and |line - μ| ≤ 1.5, max 65%) to avoid tail-line Winner's Curse.",
                    key="auto_minp_multi",
                )
            credit_per_match = len([r for r in corner_regions.split(",") if r.strip()])

            existing_auto_df, _ = load_bets()
            logged_auto_keys = get_logged_auto_match_keys(existing_auto_df)
            now_local = now_hkt()

            in_window = []
            already_logged = 0
            for fx_lg, fx, _ in fixtures_with_lg:
                mk = make_match_key(fx_lg, fx["match_date"], fx["home_team"], fx["away_team"])
                ko_dt = pd.to_datetime(fx["kickoff_hkt"], errors="coerce")
                if pd.isna(ko_dt):
                    continue
                if ko_dt.tzinfo is None:
                    ko_dt = ko_dt.tz_localize(HKT_TZ)
                hrs_away = (ko_dt.to_pydatetime() - now_local).total_seconds() / 3600.0
                if win_min <= hrs_away <= win_max:
                    if mk in logged_auto_keys:
                        already_logged += 1
                    else:
                        in_window.append((fx_lg, fx, mk, hrs_away))

            est_credits = len(in_window) * credit_per_match
            st.caption(
                f"In window ({win_min}h–{win_max}h): **{len(in_window) + already_logged}** match(es) | "
                f"Already locked in Auto Book (skipped, 0 credits): **{already_logged}** | "
                f"Eligible to scan: **{len(in_window)}** (**{est_credits} credit(s)**)."
            )

            if st.button(
                f"Run Auto-Scan ({len(in_window)} match(es), {est_credits} credits)",
                disabled=(not bool(api_key) or len(in_window) == 0),
                width="stretch",
                key="auto_scan_btn_multi",
            ):
                report_rows = []
                to_insert = []
                last_rem = None
                with st.spinner(f"Scanning alternate corner totals for {len(in_window)} match(es)..."):
                    for fx_lg, fx, mk, hrs_away in in_window:
                        h_team, a_team = fx["home_team"], fx["away_team"]
                        c_data, c_meta = fetch_event_corners_odds(
                            fx_lg, fx["event_id"], api_key, regions=corner_regions
                        )
                        if c_meta.get("remaining") is not None:
                            last_rem = c_meta["remaining"]
                            st.session_state["odds_api_meta"].setdefault(fx_lg, {}).update({
                                "remaining": c_meta["remaining"],
                                "last_cost": c_meta.get("last_cost"),
                                "fetched_at": now_hkt().strftime("%Y-%m-%d %H:%M HKT") + " (Live)",
                            })
                        if c_meta.get("error"):
                            report_rows.append({"League": fx_lg, "Match": f"{h_team} vs {a_team}", "Result": f"Error: {c_meta['error']}"})
                            continue
                        if not c_data:
                            report_rows.append({"League": fx_lg, "Match": f"{h_team} vs {a_team}", "Result": "No corner odds available"})
                            continue

                        tg, sup = extract_tg_sup(
                            [fx["odds_h"], fx["odds_d"], fx["odds_a"]],
                            [fx["odds_o"], fx["odds_u"]],
                            goal_line=fx["goal_line"],
                        )
                        h_for, h_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, fx_lg, h_team, side="H")
                        a_for, a_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, fx_lg, a_team, side="A")
                        hs_for, hs_ag = get_team_venue_shots(team_stats, league_defaults, fx_lg, h_team, side="H")
                        as_for, as_ag = get_team_venue_shots(team_stats, league_defaults, fx_lg, a_team, side="A")
                        pred = model.predict_fixture(
                            encoder, fx_lg, tg, sup, h_for, h_ag, a_for, a_ag,
                            home_shots_for=hs_for, home_shots_ag=hs_ag,
                            away_shots_for=as_for, away_shots_ag=as_ag,
                            league_defaults=league_defaults,
                        )

                        play = pick_best_corner_play(
                            pred["mu_total"],
                            pred["kappa"],
                            c_data["lines"],
                            min_ev_threshold=min_ev_threshold,
                            flat_unit=flat_unit,
                            bankroll=bankroll,
                            sizing_mode=sizing_mode,
                            min_model_prob=auto_min_prob,
                        )
                        if not play:
                            report_rows.append({
                                "League": fx_lg,
                                "Match": f"{h_team} vs {a_team}",
                                "Result": f"PASS (Exp {pred['mu_total']:.2f}, κ̂ {pred['kappa']:.1f}, Src: {c_data['source']})",
                            })
                            continue

                        ho_auto = evaluate_holdout_play_worth(
                            bundle,
                            fx_lg,
                            play["line"],
                            play["bet_side"],
                            play["model_prob"] / 100.0,
                            offered_odds=play["odds"],
                            vig_margin=0.05,
                        )
                        to_insert.append({
                            "bet_source": "auto_pinnacle",
                            "match_key": mk,
                            "match_date": fx["match_date"],
                            "kickoff_hkt": fx["kickoff_hkt"],
                            "league": fx_lg,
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
                            "notes": f"Auto ({play['source']}, {hrs_away:.1f}h pre-KO) [{model_tag}] | H {pred['mu_home']:.2f}/A {pred['mu_away']:.2f} | κ̂={pred['kappa']:.1f} | {ho_auto['worth_short']}",
                        })
                        report_rows.append({
                            "League": fx_lg,
                            "Match": f"{h_team} vs {a_team}",
                            "HO Edge": ho_auto["tag"],
                            "HO 20% Win%": ho_auto["ho_wr_cell"],
                            "HO 20% ROI%": ho_auto["ho_roi_cell"],
                            "Result": f"LOG {play['bet_side']} {play['line']} @ {play['odds']:.2f} ({play['model_ev_pct']:+.2f}% EV, P={play['model_prob']:.1f}%, κ̂={pred['kappa']:.1f})",
                        })

                inserted_cnt = 0
                if to_insert:
                    inserted_cnt, insert_msg = insert_bets(to_insert)
                else:
                    insert_msg = "No new +EV auto bets triggered."

                st.session_state["auto_scan_report"]["multi"] = {
                    "msg": insert_msg + (f" | API credits left: {last_rem}" if last_rem is not None else ""),
                    "rows": report_rows,
                }
                if inserted_cnt > 0:
                    st.success(st.session_state["auto_scan_report"]["multi"]["msg"])
                else:
                    st.info(st.session_state["auto_scan_report"]["multi"]["msg"])

            rep = st.session_state["auto_scan_report"].get("multi")
            if rep and rep.get("rows"):
                render_copyable_table(pd.DataFrame(rep["rows"]))


    st.markdown("---")
    with st.expander("🧮 Manual Match / What-If Calculator (Lineup, Weather, Off-Slate & Alt Lines)", expanded=False):
        st.caption("Tweak rolling team form for injuries/lineups, test custom TG/SUP odds, or log an off-slate match without spending API credits.")
        calc_league = st.selectbox("League", all_leagues_list, index=0, key="calc_lg_sel")
        teams = sorted(team_stats.get(calc_league, {}).keys())

        if len(teams) < 2:
            st.warning("Not enough teams loaded for this league.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                home_team = st.selectbox("Home Team", teams, index=0, key=f"calc_h_{calc_league}")
            with col2:
                away_team = st.selectbox("Away Team", teams, index=1, key=f"calc_a_{calc_league}")

            if home_team == away_team:
                st.warning("Please choose two different teams.")
            else:
                dh_for, dh_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, calc_league, home_team, side="H")
                da_for, da_ag, _, _ = get_team_venue_stats(team_stats, league_defaults, calc_league, away_team, side="A")

                st.markdown("**Venue-Shrunk Rolling Corner Form (Editable for Lineups/Injuries)**")
                v1, v2, v3, v4 = st.columns(4)
                with v1:
                    h_for = st.number_input(f"{home_team} Won (H)", 1.0, 12.0, round(float(dh_for), 2), 0.1, key=f"hf_{calc_league}_{home_team}")
                with v2:
                    h_ag = st.number_input(f"{home_team} Conc (H)", 1.0, 12.0, round(float(dh_ag), 2), 0.1, key=f"ha_{calc_league}_{home_team}")
                with v3:
                    a_for = st.number_input(f"{away_team} Won (A)", 1.0, 12.0, round(float(da_for), 2), 0.1, key=f"af_{calc_league}_{away_team}")
                with v4:
                    a_ag = st.number_input(f"{away_team} Conc (A)", 1.0, 12.0, round(float(da_ag), 2), 0.1, key=f"aa_{calc_league}_{away_team}")

                st.markdown("**Pre-Match 1X2 & Goals Odds**")
                o1, o2, o3, o4, o5, o6 = st.columns(6)
                with o1:
                    odds_h = st.number_input("Home Odds", 1.05, 30.0, 2.00, 0.01)
                with o2:
                    odds_d = st.number_input("Draw Odds", 1.50, 20.0, 3.50, 0.01)
                with o3:
                    odds_a = st.number_input("Away Odds", 1.05, 30.0, 3.40, 0.01)
                with o4:
                    g_line = st.number_input("Goal Line", 1.5, 4.5, 2.5, 0.25)
                with o5:
                    odds_o25 = st.number_input("Goals Over", 1.05, 6.0, 1.80, 0.01)
                with o6:
                    odds_u25 = st.number_input("Goals Under", 1.05, 6.0, 1.95, 0.01)

                tg_val, sup_val = extract_tg_sup([odds_h, odds_d, odds_a], [odds_o25, odds_u25], goal_line=g_line)
                hs_for, hs_ag = get_team_venue_shots(team_stats, league_defaults, calc_league, home_team, side="H")
                as_for, as_ag = get_team_venue_shots(team_stats, league_defaults, calc_league, away_team, side="A")
                pred = model.predict_fixture(
                    encoder, calc_league, tg_val, sup_val, h_for, h_ag, a_for, a_ag,
                    home_shots_for=hs_for, home_shots_ag=hs_ag,
                    away_shots_for=as_for, away_shots_ag=as_ag,
                    league_defaults=league_defaults,
                )

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Exp. Total Corners", f"{pred['mu_total']:.2f}", f"VMR {pred['vmr']:.3f}")
                m2.metric(f"{home_team} Exp.", f"{pred['mu_home']:.2f}")
                m3.metric(f"{away_team} Exp.", f"{pred['mu_away']:.2f}")
                m4.metric("Implied TG / SUP", f"{pred['TG']:.2f} / {pred['SUP']:+.2f}")
                m5.metric("Shape (κ̂)", f"{pred['kappa']:.1f}")

                st.markdown("**Model Fair Odds Ladder (Compare Directly vs. HKJC Board)**")
                ladder_df = model.fair_odds_ladder(pred["mu_total"], pred["kappa"], lines=(8.5, 9.5, 10.5, 11.5))
                render_copyable_table(
                    ladder_df,
                    formatters={
                        "Line": _num_fmt(1),
                        "P(Over) %": _num_fmt(1, suffix="%"),
                        "Fair Over": _num_fmt(2),
                        "P(Under) %": _num_fmt(1, suffix="%"),
                        "Fair Under": _num_fmt(2),
                    },
                )

                hp = team_stats.get(calc_league, {}).get(home_team, {})
                ap = team_stats.get(calc_league, {}).get(away_team, {})
                if hp and ap:
                    st.markdown("**Last-10-Match Corner Drivers Profile**")
                    prof_df = pd.DataFrame([
                        {
                            "Team": home_team,
                            "Corners For/G": hp.get("avg_corners_for", "—"),
                            "Corners Ag/G": hp.get("avg_corners_ag", "—"),
                            "Shots/G": hp["avg_shots_for"] if pd.notna(hp.get("avg_shots_for")) else "—",
                            "Blocked+OffT/G": hp["avg_blocked_off_shots"] if pd.notna(hp.get("avg_blocked_off_shots")) else "—",
                            "HT 0-0 %": f"{hp['ht_0_0_rate']*100:.0f}%" if pd.notna(hp.get("ht_0_0_rate")) else "—",
                            "Failed to Score %": f"{hp['no_goal_rate']*100:.0f}%" if pd.notna(hp.get("no_goal_rate")) else "—",
                        },
                        {
                            "Team": away_team,
                            "Corners For/G": ap.get("avg_corners_for", "—"),
                            "Corners Ag/G": ap.get("avg_corners_ag", "—"),
                            "Shots/G": ap["avg_shots_for"] if pd.notna(ap.get("avg_shots_for")) else "—",
                            "Blocked+OffT/G": ap["avg_blocked_off_shots"] if pd.notna(ap.get("avg_blocked_off_shots")) else "—",
                            "HT 0-0 %": f"{ap['ht_0_0_rate']*100:.0f}%" if pd.notna(ap.get("ht_0_0_rate")) else "—",
                            "Failed to Score %": f"{ap['no_goal_rate']*100:.0f}%" if pd.notna(ap.get("no_goal_rate")) else "—",
                        },
                    ])
                    render_copyable_table(
                        prof_df,
                        formatters={
                            "Corners For/G": _num_fmt(2),
                            "Corners Ag/G": _num_fmt(2),
                            "Shots/G": _num_fmt(1),
                            "Blocked+OffT/G": _num_fmt(1),
                        },
                    )

                st.markdown("---")
                st.markdown("**Check Exact Bookmaker / HKJC Line & Record Bet**")
                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    bet_date = st.date_input("Match Date (HKT)", value=now_hkt().date())
                with k2:
                    bet_side = st.selectbox("Side", ["Over", "Under"])
                with k3:
                    bet_line = st.number_input("Corner Line", 5.5, 16.5, 9.5, 0.5)
                with k4:
                    bet_odds = st.number_input("Offered HKJC Odds", 1.05, 8.00, 1.88, 0.01)

                p_o, p_u, p_push, f_o, f_u = model.fair_odds_for_line(pred["mu_total"], pred["kappa"], bet_line)
                sel_prob = p_o if bet_side == "Over" else p_u
                sel_fair = f_o if bet_side == "Over" else f_u
                ev_val = calculate_ev(sel_prob, bet_odds, p_push)
                staking = calculate_staking(
                    sel_prob, bet_odds, ev_val, push_prob=p_push,
                    flat_unit=flat_unit, bankroll=bankroll,
                    sizing_mode=sizing_mode, min_ev_threshold=min_ev_threshold,
                )
                ho_calc = evaluate_holdout_play_worth(
                    bundle, calc_league, bet_line, bet_side, sel_prob,
                    offered_odds=bet_odds, vig_margin=0.07,
                )

                s1, s2, s3, s4, s5 = st.columns(5)
                s1.metric(
                    "Model Win Prob",
                    f"{sel_prob*100:.1f}%",
                    f"Fair {sel_fair:.2f}" + (f" | Push {p_push*100:.1f}%" if p_push > 0 else ""),
                )
                s2.metric("Expected Value", f"{ev_val:+.2f}%", staking["confidence_tier"])
                s3.metric(
                    f"HO 20% Ref ({ho_calc['short_code']})",
                    ho_calc["model_wn"],
                    f"{ho_calc['ho_roi_cell']} | {ho_calc['tag']}",
                )
                s4.metric("Even (Flat) Stake", f"${staking['flat_stake']:.2f}")
                s5.metric(
                    f"Confidence Stake ({sizing_mode})",
                    f"${staking['conf_stake']:.2f}",
                    f"¼-Kelly: {staking['kelly_pct']:.2f}%",
                )

                notes_input = st.text_input("Pre-Match Notes (optional — e.g. wingers starting, weather, chasing must-win)")
                allow_below = False
                if not staking["is_play"]:
                    allow_below = st.checkbox(
                        f"Override PASS warning and record anyway (logs Flat ${flat_unit:.0f} / Confidence $0)",
                        value=False,
                    )

                if st.button(
                    "Record This Bet (Tracks Both Even & Confidence Sizing)",
                    type="primary",
                    width="stretch",
                    disabled=(not staking["is_play"] and not allow_below),
                ):
                    rec_flat = staking["flat_stake"] if staking["is_play"] else round(float(flat_unit), 2)
                    rec_conf = staking["conf_stake"] if staking["is_play"] else 0.0
                    rec_date_str = bet_date.strftime("%Y-%m-%d")
                    base_note = notes_input.strip() if notes_input else ""
                    full_note = f"{base_note} [{model_tag}] | H {pred['mu_home']:.2f}/A {pred['mu_away']:.2f} | {ho_calc['worth_short']}".strip()
                    rec = {
                        "bet_source": "manual_hkjc",
                        "match_key": make_match_key(calc_league, rec_date_str, home_team, away_team),
                        "match_date": rec_date_str,
                        "kickoff_hkt": rec_date_str,
                        "league": calc_league,
                        "home_team": home_team,
                        "away_team": away_team,
                        "bet_side": bet_side,
                        "line": float(bet_line),
                        "odds": float(bet_odds),
                        "model_exp_corners": round(pred["mu_total"], 2),
                        "model_prob": round(sel_prob * 100.0, 1),
                        "model_ev_pct": round(ev_val, 2),
                        "tg": round(pred["TG"], 2),
                        "sup": round(pred["SUP"], 2),
                        "confidence_tier": staking["confidence_tier"],
                        "kelly_pct": staking["kelly_pct"],
                        "flat_stake": rec_flat,
                        "conf_stake": rec_conf,
                        "status": "Pending",
                        "notes": full_note,
                    }
                    existing, _ = load_bets()
                    if bet_exists(existing, rec):
                        st.warning("This exact match, side, and line is already recorded in your ledger.")
                    else:
                        cnt, msg = insert_bets([rec])
                        if cnt > 0:
                            st.success(msg)
                        else:
                            st.error(msg)

    st.markdown("---")
    st.markdown("#### 📊 Win Rates Across Corner Levels (Big / Small — W/N % | Break-Even Odds)")
    if "t1_be_league" not in st.session_state or st.session_state["t1_be_league"] not in all_leagues_list:
        st.session_state["t1_be_league"] = all_leagues_list[0]
    be_cols = st.columns(len(all_leagues_list))
    for i_lg, lg_btn in enumerate(all_leagues_list):
        is_cur_be = (st.session_state["t1_be_league"] == lg_btn)
        if be_cols[i_lg].button(
            lg_btn,
            type="primary" if is_cur_be else "secondary",
            width="stretch",
            key=f"t1_be_btn_{lg_btn}",
        ):
            st.session_state["t1_be_league"] = lg_btn
            st.rerun()

    be_active_lg = st.session_state["t1_be_league"]
    cl_key, cl_label = _validation_slice_checkboxes("t1_cl_bottom")
    if cl_key is None:
        st.info("Tick **Train (50%)**, **Holdout (20% Unseen)**, or both to view win rates.")
    else:
        cl_map = {
            "train": bundle["corner_level_train"],
            "holdout": bundle["corner_level_holdout"],
            "combined": bundle["corner_level_combined"],
        }
        cl_lg = cl_map[cl_key]
        cl_lg = cl_lg[cl_lg["League"] == be_active_lg].drop(columns=["League"]).reset_index(drop=True)
        st.caption(f"Showing **{be_active_lg}** — {cl_label}")
        render_copyable_table(cl_lg, formatters={"Line": _num_fmt(1)})


# ============================================================
# TAB 3: BET LEDGER, AUTO-SETTLEMENT & CORNER DRIVER ANALYTICS
# ============================================================

def _summarize_book(label: str, df_sub: pd.DataFrame) -> dict:
    settled = df_sub[df_sub["status"].isin(["Win", "Loss", "Push"])] if not df_sub.empty else pd.DataFrame()
    pending_cnt = int((df_sub["status"] == "Pending").sum()) if not df_sub.empty else 0
    if settled.empty:
        return {
            "Book": label,
            "Settled": 0,
            "Pending": pending_cnt,
            "Win %": "—",
            "Flat P/L": "$0.00",
            "Flat ROI": "—",
            "Conf P/L": "$0.00",
            "Conf ROI": "—",
        }
    wins = int((settled["status"] == "Win").sum())
    losses = int((settled["status"] == "Loss").sum())
    win_rate = (wins / max(wins + losses, 1)) * 100.0
    f_stk = float(pd.to_numeric(settled["flat_stake"], errors="coerce").fillna(0).sum())
    f_pnl = float(pd.to_numeric(settled["flat_pnl"], errors="coerce").fillna(0).sum())
    c_stk = float(pd.to_numeric(settled["conf_stake"], errors="coerce").fillna(0).sum())
    c_pnl = float(pd.to_numeric(settled["conf_pnl"], errors="coerce").fillna(0).sum())
    return {
        "Book": label,
        "Settled": len(settled),
        "Pending": pending_cnt,
        "Win %": f"{win_rate:.1f}%",
        "Flat P/L": f"${f_pnl:+,.2f}",
        "Flat ROI": f"{(f_pnl / f_stk * 100.0):+.2f}%" if f_stk > 0 else "—",
        "Conf P/L": f"${c_pnl:+,.2f}",
        "Conf ROI": f"{(c_pnl / c_stk * 100.0):+.2f}%" if c_stk > 0 else "—",
    }


def _render_ledger_section(df_sub: pd.DataFrame, key_prefix: str, empty_msg: str, show_source: bool = False):
    if df_sub.empty:
        st.info(empty_msg)
        return

    avail_leagues = sorted(df_sub["league"].dropna().astype(str).unique().tolist())
    if len(avail_leagues) > 1:
        sel_leagues = st.multiselect(
            "Filter Leagues (updates P/L, ROI, charts & ledger below)",
            avail_leagues,
            default=avail_leagues,
            key=f"ledger_lg_filter_{key_prefix}",
        )
        df_sub = df_sub[df_sub["league"].astype(str).isin(sel_leagues)].copy()
        if df_sub.empty:
            st.info("Select at least one league above to view results.")
            return

    settled = df_sub[df_sub["status"].isin(["Win", "Loss", "Push"])].copy()
    pending_cnt = int((df_sub["status"] == "Pending").sum())

    st.markdown("#### Even (Flat) Betting vs. Confidence-Weighted Betting")
    if settled.empty:
        st.info(f"You have {pending_cnt} pending bet(s) in this book. Once settled, Flat vs. Confidence ROI and charts will appear here.")
    else:
        wins = int((settled["status"] == "Win").sum())
        losses = int((settled["status"] == "Loss").sum())
        pushes = int((settled["status"] == "Push").sum())
        decided = wins + losses
        win_rate = (wins / decided * 100.0) if decided > 0 else 0.0

        flat_staked = float(pd.to_numeric(settled["flat_stake"], errors="coerce").fillna(0).sum())
        flat_profit = float(pd.to_numeric(settled["flat_pnl"], errors="coerce").fillna(0).sum())
        flat_roi = (flat_profit / flat_staked * 100.0) if flat_staked > 0 else 0.0

        conf_staked = float(pd.to_numeric(settled["conf_stake"], errors="coerce").fillna(0).sum())
        conf_profit = float(pd.to_numeric(settled["conf_pnl"], errors="coerce").fillna(0).sum())
        conf_roi = (conf_profit / conf_staked * 100.0) if conf_staked > 0 else 0.0

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Settled / Pending", f"{len(settled)} / {pending_cnt}", f"{wins}W-{losses}L-{pushes}P")
        k2.metric("Win Rate", f"{win_rate:.1f}%")
        k3.metric("Even (Flat) P/L", f"${flat_profit:+,.2f}", f"ROI: {flat_roi:+.2f}%")
        k4.metric("Confidence P/L", f"${conf_profit:+,.2f}", f"ROI: {conf_roi:+.2f}%")
        k5.metric("Confidence vs. Even", f"{conf_roi - flat_roi:+.2f}% ROI", f"${conf_profit - flat_profit:+,.2f}")

        chrono = settled.sort_values(["match_date", "id"]).reset_index(drop=True)
        chrono["Bet #"] = np.arange(1, len(chrono) + 1)
        chrono["Even (Flat) Cum P/L"] = pd.to_numeric(chrono["flat_pnl"], errors="coerce").fillna(0).cumsum()
        chrono["Confidence Cum P/L"] = pd.to_numeric(chrono["conf_pnl"], errors="coerce").fillna(0).cumsum()
        st.line_chart(chrono.set_index("Bet #")[["Even (Flat) Cum P/L", "Confidence Cum P/L"]], width="stretch")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Performance by Confidence Tier**")
            tier_rows = []
            for tier, grp in settled.groupby("confidence_tier", dropna=False):
                w = int((grp["status"] == "Win").sum())
                l = int((grp["status"] == "Loss").sum())
                f_p = float(pd.to_numeric(grp["flat_pnl"], errors="coerce").fillna(0).sum())
                c_p = float(pd.to_numeric(grp["conf_pnl"], errors="coerce").fillna(0).sum())
                c_s = float(pd.to_numeric(grp["conf_stake"], errors="coerce").fillna(0).sum())
                tier_rows.append({
                    "Tier": tier if pd.notna(tier) else "Unlabeled",
                    "Bets": len(grp),
                    "Win %": f"{(w / max(w + l, 1)) * 100:.1f}%",
                    "Flat P/L": round(f_p, 2),
                    "Conf P/L": round(c_p, 2),
                    "Conf ROI %": round((c_p / c_s) * 100, 1) if c_s > 0 else 0.0,
                })
            render_copyable_table(
                pd.DataFrame(tier_rows),
                formatters={
                    "Flat P/L": _num_fmt(2, prefix="$", signed=True),
                    "Conf P/L": _num_fmt(2, prefix="$", signed=True),
                    "Conf ROI %": _num_fmt(1, suffix="%", signed=True),
                },
            )

        with c_right:
            st.markdown("**Post-Match Corner Drivers Breakdown**")
            driver_rows = []
            st_stats = settled.copy()
            st_stats["tot_shots"] = (
                pd.to_numeric(st_stats["home_shots"], errors="coerce")
                + pd.to_numeric(st_stats["away_shots"], errors="coerce")
            )
            st_stats["has_red"] = (
                pd.to_numeric(st_stats["home_red"], errors="coerce").fillna(0)
                + pd.to_numeric(st_stats["away_red"], errors="coerce").fillna(0)
            ) > 0

            def _add_driver(label, mask):
                sub = st_stats[mask]
                if sub.empty:
                    return
                w = int((sub["status"] == "Win").sum())
                l = int((sub["status"] == "Loss").sum())
                avg_c = float(pd.to_numeric(sub["actual_total_corners"], errors="coerce").mean())
                driver_rows.append({
                    "Game State / Driver": label,
                    "Matches": len(sub),
                    "Avg Corners": round(avg_c, 2) if pd.notna(avg_c) else "—",
                    "Bet Win %": f"{(w / max(w + l, 1)) * 100:.1f}%",
                })

            if st_stats["ht_no_goal"].notna().any():
                _add_driver("HT 0-0 (Goalless 1st Half)", st_stats["ht_no_goal"] == True)
                _add_driver("HT Goal Scored", st_stats["ht_no_goal"] == False)
            if st_stats["any_team_no_goal"].notna().any():
                _add_driver("At Least One Team No Goal", st_stats["any_team_no_goal"] == True)
                _add_driver("Both Teams Scored (BTTS)", st_stats["any_team_no_goal"] == False)
            if st_stats["tot_shots"].notna().any():
                _add_driver("High Shot Volume (26+ Shots)", st_stats["tot_shots"] >= 26)
                _add_driver("Low Shot Volume (Under 26 Shots)", st_stats["tot_shots"] < 26)
            if st_stats["home_red"].notna().any():
                _add_driver("Red Card in Match", st_stats["has_red"])

            if driver_rows:
                render_copyable_table(
                    pd.DataFrame(driver_rows),
                    formatters={"Avg Corners": _num_fmt(2)},
                )
            else:
                st.caption("Match stats will populate automatically when bets settle.")

        def _roi_breakdown(df_in: pd.DataFrame, group_col: str, label: str) -> pd.DataFrame:
            rows = []
            grp_iter = (
                df_in.groupby(group_col, dropna=False, observed=True)
                if isinstance(df_in[group_col].dtype, pd.CategoricalDtype)
                else df_in.groupby(group_col, dropna=False)
            )
            for key_val, grp in grp_iter:
                if grp.empty:
                    continue
                w = int((grp["status"] == "Win").sum())
                l = int((grp["status"] == "Loss").sum())
                f_s = float(pd.to_numeric(grp["flat_stake"], errors="coerce").fillna(0).sum())
                f_p = float(pd.to_numeric(grp["flat_pnl"], errors="coerce").fillna(0).sum())
                c_s = float(pd.to_numeric(grp["conf_stake"], errors="coerce").fillna(0).sum())
                c_p = float(pd.to_numeric(grp["conf_pnl"], errors="coerce").fillna(0).sum())
                rows.append({
                    label: "Unlabeled" if pd.isna(key_val) else str(key_val),
                    "Bets": len(grp),
                    "Win %": f"{(w / max(w + l, 1)) * 100:.1f}%",
                    "Flat P/L": round(f_p, 2),
                    "Flat ROI %": round((f_p / f_s) * 100.0, 1) if f_s > 0 else 0.0,
                    "Conf ROI %": round((c_p / c_s) * 100.0, 1) if c_s > 0 else 0.0,
                })
            return pd.DataFrame(rows).sort_values("Flat ROI %", ascending=False).reset_index(drop=True)

        st.markdown("**Real Settled ROI% Breakdown (Actual Logged Odds)**")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.caption("By League")
            render_copyable_table(
                _roi_breakdown(settled, "league", "League"),
                formatters={
                    "Flat P/L": _num_fmt(2, prefix="$", signed=True),
                    "Flat ROI %": _num_fmt(1, suffix="%", signed=True),
                    "Conf ROI %": _num_fmt(1, suffix="%", signed=True),
                },
            )
        with r2:
            st.caption("By Corner Line")
            render_copyable_table(
                _roi_breakdown(settled, "line", "Line"),
                formatters={
                    "Flat P/L": _num_fmt(2, prefix="$", signed=True),
                    "Flat ROI %": _num_fmt(1, suffix="%", signed=True),
                    "Conf ROI %": _num_fmt(1, suffix="%", signed=True),
                },
            )
        with r3:
            st.caption("By Odds Band")
            odds_num = pd.to_numeric(settled["odds"], errors="coerce")
            settled_ob = settled.copy()
            settled_ob["odds_band"] = pd.cut(
                odds_num,
                bins=[0.0, 1.65, 1.85, 2.05, 100.0],
                labels=["< 1.65", "1.65–1.85", "1.85–2.05", "2.05+"],
                include_lowest=True,
            )
            render_copyable_table(
                _roi_breakdown(settled_ob, "odds_band", "Odds Band"),
                formatters={
                    "Flat P/L": _num_fmt(2, prefix="$", signed=True),
                    "Flat ROI %": _num_fmt(1, suffix="%", signed=True),
                    "Conf ROI %": _num_fmt(1, suffix="%", signed=True),
                },
            )

    st.markdown("---")
    st.markdown("#### Full Bet Ledger & Tactical Stats Editor")
    st.caption(
        "**View (Copyable)** renders plain HTML so `Ctrl+A` or dragging copies all headers & rows directly; "
        "switch to **Edit / Delete** to update scores, wing L/R %, notes, or tick **Del?** to remove mis-inputs."
    )

    date_counts = df_sub["match_date"].astype(str).value_counts().sort_index(ascending=False)
    date_options = ["All Dates"] + list(date_counts.index)
    f_col1, f_col2 = st.columns([2, 1.5])
    with f_col1:
        date_choice = st.selectbox(
            "Group / Filter by Match Date",
            date_options,
            format_func=lambda d: f"All Dates ({len(df_sub)} bets)" if d == "All Dates" else f"{d} ({date_counts[d]} bet(s))",
            key=f"date_filter_{key_prefix}",
        )
    with f_col2:
        ledger_mode = st.radio(
            "Ledger Mode",
            ["View (Copyable)", "Edit / Delete"],
            horizontal=True,
            key=f"ledger_mode_{key_prefix}",
        )

    view_df = df_sub if date_choice == "All Dates" else df_sub[df_sub["match_date"].astype(str) == date_choice]
    view_df = view_df.sort_values(["match_date", "id"], ascending=[False, False]).reset_index(drop=True)

    display_cols = ["id"] + (["bet_source"] if show_source else []) + [
        "match_date", "league", "home_team", "away_team",
        "bet_side", "line", "odds", "model_exp_corners", "model_ev_pct",
        "confidence_tier", "flat_stake", "conf_stake", "status",
        "actual_total_corners", "flat_pnl", "conf_pnl",
        "ht_score", "ft_score", "home_shots", "away_shots",
        "home_wing_lr", "away_wing_lr",
        "home_dangerous_attacks", "away_dangerous_attacks", "notes",
    ]
    disabled_cols = ["id"] + (["bet_source"] if show_source else []) + [
        "match_date", "league", "home_team", "away_team",
        "model_exp_corners", "model_ev_pct",
        "confidence_tier", "flat_stake", "conf_stake", "flat_pnl", "conf_pnl",
    ]

    if ledger_mode == "View (Copyable)":
        render_copyable_table(
            view_df[display_cols],
            formatters={
                "line": _num_fmt(1),
                "odds": _num_fmt(2),
                "model_exp_corners": _num_fmt(2),
                "model_ev_pct": _num_fmt(2, suffix="%", signed=True),
                "flat_stake": _num_fmt(2, prefix="$"),
                "conf_stake": _num_fmt(2, prefix="$"),
                "flat_pnl": _num_fmt(2, prefix="$", signed=True),
                "conf_pnl": _num_fmt(2, prefix="$", signed=True),
            },
            col_styles={
                "match_date": "white-space:nowrap;",
                "home_team": "white-space:nowrap;",
                "away_team": "white-space:nowrap;",
                "confidence_tier": "white-space:nowrap;",
                "notes": "min-width:340px;white-space:normal;",
            },
        )
        st.download_button(
            "Export CSV",
            view_df.to_csv(index=False).encode("utf-8"),
            file_name=f"corner_edge_{key_prefix}_{now_hkt().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key=f"dl_btn_{key_prefix}",
        )
        return

    select_all_del = st.checkbox(
        "Check all shown (for Rescore / Delete)",
        value=False,
        key=f"sel_all_del_{key_prefix}_{date_choice}",
    )
    edit_df = view_df[display_cols].copy().reset_index(drop=True)
    edit_df.insert(0, "Sel?", bool(select_all_del))

    edited = st.data_editor(
        edit_df,
        width="stretch",
        hide_index=True,
        disabled=disabled_cols,
        column_config={
            "Sel?": st.column_config.CheckboxColumn("Sel?", default=False),
            "bet_source": st.column_config.TextColumn("Book"),
            "bet_side": st.column_config.SelectboxColumn("Side", options=["Over", "Under"]),
            "line": st.column_config.NumberColumn("Line", min_value=5.5, max_value=16.5, step=0.5, format="%.1f"),
            "odds": st.column_config.NumberColumn("Odds", min_value=1.01, max_value=20.0, step=0.01, format="%.2f"),
            "status": st.column_config.SelectboxColumn("Status", options=["Pending", "Win", "Loss", "Push", "Void"]),
            "actual_total_corners": st.column_config.NumberColumn("Actual Corners", step=1),
            "home_wing_lr": st.column_config.TextColumn("Home Wing L/R"),
            "away_wing_lr": st.column_config.TextColumn("Away Wing L/R"),
            "home_dangerous_attacks": st.column_config.NumberColumn("H Dang. Atk", step=1),
            "away_dangerous_attacks": st.column_config.NumberColumn("A Dang. Atk", step=1),
        },
        key=f"bet_ledger_editor_{key_prefix}_{date_choice}_{int(select_all_del)}",
    )

    checked_mask = edited["Sel?"].fillna(False).astype(bool)
    checked_ids = edited.loc[checked_mask, "id"].tolist()

    b_save, b_rescore, b_del, b_dl = st.columns([1.6, 2.0, 2.2, 1.2])
    with b_save:
        if st.button("Save Table Edits", type="primary", width="stretch", key=f"save_edits_{key_prefix}"):
            editable_fields = [
                "bet_side", "line", "odds",
                "status", "actual_total_corners", "ht_score", "ft_score",
                "home_shots", "away_shots", "home_wing_lr", "away_wing_lr",
                "home_dangerous_attacks", "away_dangerous_attacks", "notes",
            ]
            updated_rows = 0
            for idx in range(len(edited)):
                orig = edit_df.iloc[idx]
                curr = edited.iloc[idx]
                changes = {}
                for col in editable_fields:
                    v_orig = orig[col]
                    v_curr = curr[col]
                    both_na = pd.isna(v_orig) and pd.isna(v_curr)
                    if not both_na and v_orig != v_curr:
                        changes[col] = v_curr

                if changes:
                    f_stk = float(curr["flat_stake"] or 0.0)
                    c_stk = float(curr["conf_stake"] or 0.0)
                    regrade_trigger = any(k in changes for k in ("actual_total_corners", "bet_side", "line", "odds"))
                    if regrade_trigger and pd.notna(curr["actual_total_corners"]) and pd.notna(curr["line"]) and pd.notna(curr["odds"]):
                        grade = grade_bet_outcome(
                            str(curr["bet_side"]),
                            float(curr["line"]),
                            int(curr["actual_total_corners"]),
                            float(curr["odds"]),
                            f_stk,
                            c_stk,
                        )
                        changes.update(grade)
                    elif "status" in changes:
                        st_val = changes["status"]
                        if st_val == "Win":
                            changes["flat_pnl"] = round(f_stk * (float(curr["odds"]) - 1.0), 2) if f_stk else 0.0
                            changes["conf_pnl"] = round(c_stk * (float(curr["odds"]) - 1.0), 2) if c_stk else 0.0
                        elif st_val == "Loss":
                            changes["flat_pnl"] = round(-f_stk, 2) if f_stk else 0.0
                            changes["conf_pnl"] = round(-c_stk, 2) if c_stk else 0.0
                        elif st_val in ("Push", "Void"):
                            changes["flat_pnl"] = 0.0
                            changes["conf_pnl"] = 0.0
                        else:
                            changes["flat_pnl"] = None
                            changes["conf_pnl"] = None

                    ok, err_msg = update_bet(int(curr["id"]), changes)
                    if ok:
                        updated_rows += 1
                    else:
                        st.error(err_msg)

            if updated_rows > 0:
                st.success(f"Saved edits for {updated_rows} bet(s).")
                st.rerun()
            else:
                st.info("No changes detected.")

    with b_rescore:
        if checked_ids:
            if st.button(
                f"🔄 Rescore Checked ({len(checked_ids)})",
                width="stretch",
                help=(
                    f"Recomputes model_exp_corners, model_prob, model_ev_pct, confidence_tier & conf_stake "
                    f"with active [{model_tag}] (saving any line/odds edits too)."
                ),
                key=f"rescore_btn_{key_prefix}",
            ):
                orig_by_id = {int(r["id"]): r for _, r in view_df.iterrows()}
                rescored_cnt = 0
                for _, curr in edited[checked_mask].iterrows():
                    bid = int(curr["id"])
                    orig_r = orig_by_id.get(bid, curr)
                    lg_r = str(curr["league"])
                    h_r = str(curr["home_team"])
                    a_r = str(curr["away_team"])
                    side_r = str(curr["bet_side"])
                    if pd.isna(curr["line"]) or pd.isna(curr["odds"]) or float(curr["odds"]) <= 1.01:
                        st.warning(f"Skipped bet id {bid}: invalid line or odds.")
                        continue
                    ln_r = float(curr["line"])
                    odds_r = float(curr["odds"])
                    tg_raw = orig_r.get("tg", np.nan)
                    sup_raw = orig_r.get("sup", np.nan)
                    tg_r = float(tg_raw) if pd.notna(tg_raw) else 2.65
                    sup_r = float(sup_raw) if pd.notna(sup_raw) else 0.0

                    hf, ha, _, _ = get_team_venue_stats(team_stats, league_defaults, lg_r, h_r, side="H")
                    af, aa, _, _ = get_team_venue_stats(team_stats, league_defaults, lg_r, a_r, side="A")
                    hsf, hsa = get_team_venue_shots(team_stats, league_defaults, lg_r, h_r, side="H")
                    asf, asa = get_team_venue_shots(team_stats, league_defaults, lg_r, a_r, side="A")
                    pr = model.predict_fixture(
                        encoder, lg_r, tg_r, sup_r, hf, ha, af, aa,
                        home_shots_for=hsf, home_shots_ag=hsa,
                        away_shots_for=asf, away_shots_ag=asa,
                        league_defaults=league_defaults,
                    )
                    p_o, p_u, p_push = model.prob_ou(pr["mu_total"], pr["kappa"], ln_r)
                    sel_p = p_o if side_r == "Over" else p_u
                    ev_new = calculate_ev(sel_p, odds_r, p_push)
                    f_stk = float(curr["flat_stake"]) if pd.notna(curr["flat_stake"]) and float(curr["flat_stake"]) > 0 else float(flat_unit)
                    stk = calculate_staking(
                        sel_p, odds_r, ev_new, push_prob=p_push,
                        flat_unit=f_stk, bankroll=bankroll,
                        sizing_mode=sizing_mode, min_ev_threshold=min_ev_threshold,
                    )
                    base_n = re.sub(r"(?:\s*\|\s*)?\[Rescored[^\]]*\]", "", str(curr.get("notes") or "")).strip()
                    new_note = (
                        f"{base_n} | [Rescored {model_tag} H {pr['mu_home']:.2f}/A {pr['mu_away']:.2f}]"
                        if base_n
                        else f"[Rescored {model_tag} H {pr['mu_home']:.2f}/A {pr['mu_away']:.2f}]"
                    )
                    upd = {
                        "bet_side": side_r,
                        "line": ln_r,
                        "odds": odds_r,
                        "model_exp_corners": round(pr["mu_total"], 2),
                        "model_prob": round(sel_p * 100.0, 1),
                        "model_ev_pct": round(ev_new, 2),
                        "confidence_tier": stk["confidence_tier"],
                        "kelly_pct": stk["kelly_pct"],
                        "conf_stake": stk["conf_stake"],
                        "notes": new_note,
                    }
                    if pd.notna(curr["actual_total_corners"]):
                        grade = grade_bet_outcome(
                            side_r, ln_r, int(curr["actual_total_corners"]), odds_r, f_stk, stk["conf_stake"]
                        )
                        upd.update(grade)
                    ok, err_msg = update_bet(bid, upd)
                    if ok:
                        rescored_cnt += 1
                    else:
                        st.error(err_msg)
                if rescored_cnt > 0:
                    st.success(f"Rescored {rescored_cnt} bet(s) using [{model_tag}].")
                    st.rerun()
        else:
            st.caption("Tick **Sel?** to rescore or delete rows.")

    with b_del:
        if checked_ids:
            confirm_del = st.checkbox(
                f"Confirm deleting {len(checked_ids)} checked bet(s)",
                value=False,
                key=f"confirm_del_{key_prefix}_{date_choice}",
            )
            if st.button(
                f"Delete Checked ({len(checked_ids)})",
                width="stretch",
                disabled=not confirm_del,
                key=f"del_btn_{key_prefix}",
            ):
                ok, msg = delete_bets_batch(checked_ids)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
        else:
            st.caption("Edit `line`/`odds` directly above, then click **Save** or **Rescore**.")

    with b_dl:
        st.download_button(
            "Export CSV",
            view_df.to_csv(index=False).encode("utf-8"),
            file_name=f"corner_edge_{key_prefix}_{now_hkt().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            width="stretch",
            key=f"dl_btn_{key_prefix}",
        )


with tab_ledger:
    st.subheader("Bet Tracking, Auto-Settlement & Performance Comparison")
    df_bets, load_err = load_bets()
    if load_err:
        st.error(load_err)

    a1, a2 = st.columns([2, 3])
    with a1:
        settle_clicked = st.button("Check & Auto-Settle Finished Bets (All Books)", type="primary", width="stretch")
    with a2:
        st.caption(
            "Checks **football-data.co.uk** first, then falls back to key-free **ESPN** live match stats for same-day "
            "auto-settlement (corners, HT/FT goals, shots, SoT, red cards). Grades Pending bets across **both** books."
        )

    if settle_clicked:
        if df_bets.empty:
            st.info("No bets recorded yet.")
        else:
            pending = df_bets[df_bets["status"] == "Pending"]
            if pending.empty:
                st.info("No Pending bets to settle.")
            else:
                settled_fd = 0
                settled_espn = 0
                still_pending = 0
                leagues_needed = pending["league"].dropna().unique().tolist()
                results_by_league = {}
                espn_cache = {}

                with st.spinner("Fetching latest match results (football-data.co.uk + ESPN fallback)..."):
                    for lg in leagues_needed:
                        if lg in LEAGUE_CONFIG:
                            results_by_league[lg] = fetch_latest_results_fresh(lg)

                    for _, row in pending.iterrows():
                        lg = row["league"]
                        res_df = results_by_league.get(lg, pd.DataFrame())
                        src_used = "football-data"
                        match_updates = find_match_result_for_bet(row, res_df)
                        if not match_updates:
                            match_updates = find_espn_result_for_bet(row, espn_cache=espn_cache)
                            src_used = "ESPN"
                        if match_updates:
                            ok, _ = update_bet(int(row["id"]), match_updates)
                            if ok:
                                if src_used == "ESPN":
                                    settled_espn += 1
                                else:
                                    settled_fd += 1
                        else:
                            still_pending += 1

                settled_count = settled_fd + settled_espn
                if settled_count > 0:
                    st.success(
                        f"Auto-settled {settled_count} bet(s) "
                        f"({settled_fd} football-data.co.uk, {settled_espn} ESPN same-day fallback)! "
                        f"({still_pending} still pending.)"
                    )
                    st.rerun()
                else:
                    st.info(
                        f"0 bets settled ({still_pending} still pending). Neither football-data.co.uk nor ESPN "
                        "has completed corner stats for these matches yet — or enter actual corners manually below."
                    )

    if df_bets.empty:
        st.info("No bets recorded yet. Record manual HKJC bets or run the Auto Model Book scanner from Tab 1.")
    else:
        bet_src = (
            df_bets["bet_source"].fillna("manual_hkjc")
            if "bet_source" in df_bets.columns
            else pd.Series("manual_hkjc", index=df_bets.index)
        )
        df_manual = df_bets[bet_src == "manual_hkjc"].copy()
        df_auto = df_bets[bet_src == "auto_pinnacle"].copy()

        st.markdown("### Book-by-Book Comparison")
        render_copyable_table(
            pd.DataFrame([
                _summarize_book("My HKJC Book (Manual)", df_manual),
                _summarize_book("Auto Model Book (Pinnacle/EU)", df_auto),
                _summarize_book("Combined (All Books)", df_bets),
            ])
        )

        sub_manual, sub_auto, sub_all = st.tabs([
            f"My HKJC Book ({len(df_manual)})",
            f"Auto Model Book ({len(df_auto)})",
            f"Combined ({len(df_bets)})",
        ])
        with sub_manual:
            _render_ledger_section(
                df_manual,
                key_prefix="manual_hkjc",
                empty_msg="No manual HKJC bets recorded yet. Log bets from Tab 1 or Tab 2.",
                show_source=False,
            )
        with sub_auto:
            _render_ledger_section(
                df_auto,
                key_prefix="auto_pinnacle",
                empty_msg="No automated Pinnacle/EU bets yet. Daily GitHub Actions will log them automatically, or open 'Manual Auto Model Book Scanner' in Tab 1.",
                show_source=False,
            )
        with sub_all:
            _render_ledger_section(
                df_bets,
                key_prefix="combined",
                empty_msg="No bets recorded yet.",
                show_source=True,
            )


# ============================================================
# TAB 4: MODEL VALIDATION & DISPERSION DIAGNOSTICS
# ============================================================

with tab_diag:
    st.subheader("Chronological Holdout Validation (Big Five Leagues)")
    mt = bundle["metrics"]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Holdout MAE (Model)", f"{mt['mae_model']:.3f}", f"vs {mt['mae_baseline']:.3f} league mean")
    d2.metric("Over 9.5 Brier Score", f"{mt['brier_95']:.4f}")
    d3.metric("Over 9.5 Log Loss", f"{mt['logloss_95']:.4f}")
    d4.metric(
        "Holdout Window",
        f"{mt['test_n']:,} matches",
        f"{mt['test_date_min']} to {mt['test_date_max']}",
    )
    st.caption(
        f"**Causal Validation Architecture (Matches Production):** Warm-up 30% ({mt['pre_n']:,} matches, {mt['pre_date_min']} → {mt['pre_date_max']}) | "
        f"Train 50% ({mt['train_n']:,} matches, {mt['train_date_min']} → {mt['train_date_max']}) for β / κ̂ & Signal Tiers | "
        f"Holdout 20% ({mt['test_n']:,} unseen future matches, {mt['test_date_min']} → {mt['test_date_max']}) scored with strictly past **120d HL** weekly offsets "
        f"(vs. `Holdout Ref (Frozen 30%)` baseline). "
        f"**Live Production Engine:** causal **{prod_meta['anchor_mode']}** trained on {prod_meta['train_n']:,} matches "
        f"({prod_meta['train_date_min']} → {prod_meta['train_date_max']}). "
        "Live Tier (70% Hist) drives auto-scanning (`🟢 Strong`: AUC≥0.58 & r≥0.14 & |gap|<3% · `🟡 Watch / Weak` · `🔴 Low-Signal`: AUC<0.55 or r<0.08); "
        "`Train-50% Tier` is shown alongside for zero-peeking filter auditing."
    )

    st.markdown("**1. Train (50%) vs. Holdout (20%) vs. Combined (70%) Summary**")
    render_copyable_table(
        bundle["split_summary"],
        formatters={
            "Actual Avg": _num_fmt(2),
            "Pred Avg": _num_fmt(2),
            "Mean Bias": _num_fmt(3, signed=True),
            "Model MAE": _num_fmt(3),
            "League-Mean MAE": _num_fmt(3),
            "RMSE": _num_fmt(3),
            "O9.5 Brier": _num_fmt(4),
            "O9.5 Log Loss": _num_fmt(4),
            "O9.5 AUC": _num_fmt(4),
        },
    )

    st.markdown("**Validation Detail Slice (Tick one or both; both checked = Combined 70%)**")
    val_key, val_label = _validation_slice_checkboxes("tab4_val")

    if val_key is None:
        st.info("Select **Train (50%)**, **Holdout (20% Unseen)**, or both to inspect league metrics, calibration, and corner-level win rates.")
    else:
        lg_eval_map = {
            "train": bundle["league_train_summary"],
            "holdout": bundle["league_holdout_summary"],
            "combined": bundle["league_combined_summary"],
        }
        cal_eval_map = {
            "train": bundle["calibration_train_95"],
            "holdout": bundle["calibration_95"],
            "combined": bundle["calibration_combined_95"],
        }
        cl_eval_map = {
            "train": bundle["corner_level_train"],
            "holdout": bundle["corner_level_holdout"],
            "combined": bundle["corner_level_combined"],
        }

        st.markdown(f"**2. League Performance, Bias & Signal Tier ({val_label})**")
        render_copyable_table(
            lg_eval_map[val_key],
            formatters={
                "Actual Avg": _num_fmt(2),
                "Pred Avg": _num_fmt(2),
                "Mean Bias": _num_fmt(3, signed=True),
                "Model MAE": _num_fmt(3),
                "Base MAE": _num_fmt(3),
                "O9.5 Log Loss": _num_fmt(4),
                "Corr (r)": _num_fmt(3),
                "O9.5 AUC": _num_fmt(4),
            },
        )

        st.markdown(f"**3. Over 9.5 Calibration ({val_label})**")
        render_copyable_table(
            cal_eval_map[val_key],
            formatters={
                "Avg Pred %": _num_fmt(1, suffix="%"),
                "Actual Hit %": _num_fmt(1, suffix="%"),
                "Gap (Actual - Pred)": _num_fmt(1, suffix="%", signed=True),
            },
        )

        st.markdown(f"**4. Corner-Level Big (b) / Small (s) Win Rates & Sim ROI% ({val_label})**")
        vc1, vc2 = st.columns([1.4, 2.0])
        with vc1:
            vig_label = st.radio(
                "Synthetic Bookmaker Margin (for Sim ROI%)",
                ["5% (Pinnacle-like)", "7% (HKJC-like)"],
                horizontal=True,
                key="tab4_vig_opt",
            )
            vig_margin = 0.05 if vig_label.startswith("5%") else 0.07
        with vc2:
            lg_filter = st.multiselect(
                "Filter Leagues",
                list(LEAGUE_CONFIG.keys()),
                default=list(LEAGUE_CONFIG.keys()),
                key="tab4_cl_lg_filter",
            )
        st.caption(
            f"`Sim ROI%` benchmarks against synthetic static league-average odds `1 / (Raw% × {1 + vig_margin:.2f})` "
            "(no historical corner odds in football-data.co.uk). Real market ROI% lives in **Tab 3 (Bet Ledger)**."
        )
        cl_map_vig = build_corner_level_tables(bundle["eval_predictions"], vig_margin=vig_margin)
        cl_df = cl_map_vig[val_key]
        render_copyable_table(
            cl_df[cl_df["League"].isin(lg_filter)].reset_index(drop=True),
            formatters={"Line": _num_fmt(1)},
        )

    with st.expander("Multi-Line Accuracy (Over 8.5, 9.5, 10.5, 11.5) — Train vs. Holdout"):
        render_copyable_table(
            bundle["multiline_summary"],
            formatters={
                "Line": _num_fmt(1),
                "Actual Over %": _num_fmt(1, suffix="%"),
                "Avg Pred Over %": _num_fmt(1, suffix="%"),
                "Gap %": _num_fmt(1, suffix="%", signed=True),
                "Brier Score": _num_fmt(4),
                "Naive Brier": _num_fmt(4),
                "Log Loss": _num_fmt(4),
                "Naive Log Loss": _num_fmt(4),
                "ROC-AUC": _num_fmt(4),
            },
        )

    st.download_button(
        "Download Full Train + Holdout Predictions (CSV)",
        bundle["eval_predictions"].to_csv(index=False).encode("utf-8"),
        file_name=f"polyu_train_holdout_eval_{now_hkt().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        key="dl_train_holdout_eval",
    )

    st.markdown("---")
    st.markdown("**5. League Anchors: Pre-Train (30%) vs. Flat 550d vs. Decayed 120d HL (Active Production Offset)**")
    render_copyable_table(
        bundle["anchor_comparison"],
        formatters={
            "Pre-Train μ (30%)": _num_fmt(2),
            "Flat 550d μ": _num_fmt(2),
            "Decayed 120d HL μ": _num_fmt(2),
            "Shift (Decayed - Pre)": _num_fmt(2, signed=True),
            "Pre-Train κ": _num_fmt(1),
            "Flat 550d κ": _num_fmt(1),
            "Prod Cond. κ": _num_fmt(1),
        },
    )

    st.markdown("**6. League Corner Summary (Avg/VMR: Full 2023–2026 | Enc. Kappa & Active Prod Anchor)**")
    render_copyable_table(
        bundle["league_summary"],
        formatters={
            "Avg Corners": _num_fmt(2),
            "Var/Mean (VMR)": _num_fmt(3),
            "Enc. Kappa (30%)": _num_fmt(1),
            "Prod Anchor μ": _num_fmt(2),
            "Prod Kappa": _num_fmt(1),
        },
    )

    st.markdown("**Average Corners by Season (Year-by-Year)**")
    ssn_cols = [c for c in bundle["season_pivot"].columns if c != "League"]
    render_copyable_table(
        bundle["season_pivot"],
        formatters={c: _num_fmt(2) for c in ssn_cols},
    )
    with st.expander("Detailed Season-by-Season Matches, Avg Corners & VMR"):
        render_copyable_table(
            bundle["season_summary"],
            formatters={
                "Avg Corners": _num_fmt(2),
                "Var/Mean (VMR)": _num_fmt(3),
            },
        )

    st.markdown("**Team-Corner Mean Weights ($\\log \\lambda_H, \\log \\lambda_A \\rightarrow \\lambda_{\\text{tot}} = \\lambda_H + \\lambda_A$): Validation (30/50) vs. Production (100%)**")
    st.caption(
        f"Shared 8-param NB model fitted on 2×N stacked HC/AC rows with score-state neutralization "
        f"(Val γ = `{prod_meta.get('gamma_val', 0.0):+.4f}`, Prod γ = `{prod_meta.get('gamma_prod', 0.0):+.4f}`) "
        f"and causal exposure-weighted opponent adjustment (`[0.80, 1.25]`)."
    )
    render_copyable_table(
        pd.DataFrame({
            "Feature": ["intercept"] + val_model.mean_features,
            "Val β (30/50)": np.round(val_model.beta_, 4),
            "Prod β (100%)": np.round(bundle["prod_model"].beta_, 4),
        }),
        formatters={
            "Val β (30/50)": _num_fmt(4, signed=True),
            "Prod β (100%)": _num_fmt(4, signed=True),
        },
    )

    st.markdown("**Conditional Dispersion (κ̂) by League — 2-Stage Residual MLE (Total κ Capped at 80)**")
    render_copyable_table(
        bundle["cond_kappa_summary"],
        formatters={
            "Val Cond. κ (Train 50%)": _num_fmt(1),
            "Prod Cond. κ (100%)": _num_fmt(1),
            "Team Cond. κ (Prod)": _num_fmt(1),
            "Val VMR (at μ)": _num_fmt(3),
            "Prod VMR (at μ)": _num_fmt(3),
        },
    )


# ============================================================
# TAB 2: LIVE HALF-TIME (HT) TRACKER & PHASE 2 LOGGER
# ============================================================

with tab_ht:
    st.subheader("Live Half-Time Tracker & Phase 2 Data Collector (0 API Credits)")
    st.caption(
        "Collects **HT/FT corner stats** via key-free **ESPN** + manual **real live HKJC odds** into the isolated "
        "`match_ht_ft_stats` table. No live `+EV%` badges are shown until Phase 2 gates pass "
        "(**300+** verified HT/FT stats rows for statistical tests; **100+** logged HKJC odds rows for live profitability)."
    )

    df_ht, ht_err = load_ht_ft_stats(limit=2000)
    if ht_err:
        st.warning(
            f"Supabase `match_ht_ft_stats` not ready yet ({ht_err}). "
            "Run `match_ht_ft_stats_schema.sql` in Supabase SQL Editor once to enable logging."
        )
        verified_n = 0
        hkjc_logged_n = 0
        f_2h_global, _ = 0.55, 0
    else:
        verified_n = int(df_ht.get("split_verified", pd.Series(False, index=df_ht.index)).fillna(False).astype(bool).sum()) if not df_ht.empty else 0
        hkjc_logged_n = int(df_ht.get("hkjc_logged", pd.Series(False, index=df_ht.index)).fillna(False).astype(bool).sum()) if not df_ht.empty else 0
        f_2h_global, _ = compute_empirical_2h_share(df_ht, league=None, min_rows=50)

    g1, g2, g3 = st.columns(3)
    g1.metric("Verified HT/FT Rows", f"{verified_n} / 300", f"{min(100, int(verified_n / 300 * 100))}% to Stat Gate")
    g2.metric("Real HKJC Live Snapshots", f"{hkjc_logged_n} / 100", f"{min(100, int(hkjc_logged_n / 100 * 100))}% to ROI Gate")
    g3.metric(
        "2H Corner Share (Big Five)",
        f"{f_2h_global * 100:.1f}%",
        "Empirical" if verified_n >= 50 else "Default 55% (<50 rows)",
    )

    # ------------------------------------------------------------
    # 1-Click Live HKJC Corner Snapshot Board (Zero Manual Typing)
    # ------------------------------------------------------------
    st.markdown("---")
    st.markdown("#### ⚡ 1-Click Live HKJC Corner Snapshot Board (0 API Credits)")
    st.caption(
        "Auto-fetches live in-play Big Five HKJC Corner Hi/Lo (`CHL`) odds, scores, and corners. "
        "Tick **Save?** on any match (ideally at Half-Time) and click **Save Checked** — no typing needed."
    )

    lb1, lb2 = st.columns([1.8, 2.6])
    with lb1:
        if st.button("🔄 Refresh Live HKJC Board (0 credits)", type="primary", width="stretch", key="ht_hkjc_refresh_btn"):
            _fetch_hkjc_chl_cached.clear()
            st.rerun()
    with lb2:
        show_pre_hkjc = st.checkbox(
            "Also show upcoming pre-match HKJC CHL rows (preview only)",
            value=False,
            key="ht_hkjc_show_pre",
        )

    def _resolve_hkjc_big5_league(hk_row: dict) -> str | None:
        tc = str(hk_row.get("tourn_code") or "").strip().upper()
        tn = str(hk_row.get("tournament") or "").strip().lower()
        code_map = {
            "EPL": "EPL",
            "SFL": "La Liga", "LAL": "La Liga", "SPD": "La Liga",
            "ISA": "Serie A",
            "GSL": "Bundesliga", "BUN": "Bundesliga",
            "FFL": "Ligue 1", "FL1": "Ligue 1",
        }
        if tc in code_map:
            return code_map[tc]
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
        rh = str(hk_row.get("raw_home", "") or "")
        ra = str(hk_row.get("raw_away", "") or "")
        for lg_k, profs in team_stats.items():
            known_k = list(profs.keys())
            _, ok_h = normalize_team_name(rh, known_k)
            _, ok_a = normalize_team_name(ra, known_k)
            if ok_h and ok_a:
                return lg_k
        return None

    live_hkjc_rows, live_hkjc_msg = _fetch_hkjc_chl_cached(hkjc_gql_query or "")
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

    board_display = []
    board_payloads = []
    now_utc_ts = pd.Timestamp.utcnow()
    for hk_r in (live_hkjc_rows or []):
        is_ip = bool(hk_r.get("is_inplay", False))
        if not is_ip and not show_pre_hkjc:
            continue
        lg_m = _resolve_hkjc_big5_league(hk_r)
        if not lg_m:
            continue
        known_lg = list(team_stats.get(lg_m, {}).keys())
        h_n, _ = normalize_team_name(str(hk_r.get("raw_home", hk_r.get("home", ""))), known_lg)
        a_n, _ = normalize_team_name(str(hk_r.get("raw_away", hk_r.get("away", ""))), known_lg)

        ko_ts = pd.to_datetime(hk_r.get("kickoff_time"), utc=True, errors="coerce")
        dt_utc_str = ko_ts.strftime("%Y-%m-%d") if pd.notna(ko_ts) else now_utc_ts.strftime("%Y-%m-%d")
        mk_live = make_match_key(lg_m, dt_utc_str, h_n, a_n)

        # Look up pre-match HC+AC anchors from loaded cache / daily_corner_scans
        pm_tot = pm_h = pm_a = pm_sup = pm_kap = pm_ktm = pm_tg = pm_cln = None
        anc_s = None
        fx_cands = st.session_state.get("fixtures_by_league", {}).get(lg_m, [])
        fx_m = next((f for f in fx_cands if f.get("home_team") == h_n and f.get("away_team") == a_n), None)
        if fx_m:
            try:
                _tg, _sup = extract_tg_sup(
                    [fx_m["odds_h"], fx_m["odds_d"], fx_m["odds_a"]],
                    [fx_m["odds_o"], fx_m["odds_u"]],
                    goal_line=fx_m.get("goal_line", 2.5),
                )
                _hf, _ha, _, _ = get_team_venue_stats(team_stats, league_defaults, lg_m, h_n, side="H")
                _af, _aa, _, _ = get_team_venue_stats(team_stats, league_defaults, lg_m, a_n, side="A")
                _hsf, _hsa = get_team_venue_shots(team_stats, league_defaults, lg_m, h_n, side="H")
                _asf, _asa = get_team_venue_shots(team_stats, league_defaults, lg_m, a_n, side="A")
                _pm = model.predict_fixture(
                    encoder, lg_m, _tg, _sup, _hf, _ha, _af, _aa,
                    home_shots_for=_hsf, home_shots_ag=_hsa, away_shots_for=_asf, away_shots_ag=_asa,
                    league_defaults=league_defaults,
                )
                pm_tot = round(_pm["mu_total"], 2)
                pm_h = round(_pm["mu_home"], 2)
                pm_a = round(_pm["mu_away"], 2)
                pm_sup = round(_sup, 2)
                pm_kap = round(_pm["kappa"], 2)
                pm_ktm = round(_pm.get("kappa_team", 12.0), 2)
                pm_tg = round(_tg, 2)
                anc_s = "daily_cache"
            except Exception:
                pass
        if pm_tot is None:
            for sc in st.session_state.get("daily_corner_scans", []):
                if isinstance(sc, dict) and sc.get("home_team") == h_n and sc.get("away_team") == a_n:
                    if sc.get("mu_total") is not None:
                        pm_tot = round(float(sc["mu_total"]), 2)
                        pm_h = round(float(sc["mu_home"]), 2) if sc.get("mu_home") is not None else None
                        pm_a = round(float(sc["mu_away"]), 2) if sc.get("mu_away") is not None else None
                        pm_sup = round(float(sc["sup"]), 2) if sc.get("sup") is not None else None
                        pm_kap = round(float(sc["kappa"]), 2) if sc.get("kappa") is not None else None
                        pm_ktm = round(float(sc["kappa_team"]), 2) if sc.get("kappa_team") is not None else None
                        pm_tg = round(float(sc["tg"]), 2) if sc.get("tg") is not None else None
                        anc_s = "daily_cache"
                        bp = sc.get("best_play") or {}
                        if bp.get("line") is not None:
                            pm_cln = float(bp["line"])
                    break

        st_raw = str(hk_r.get("match_status") or "").upper()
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

        rh_s, ra_s = hk_r.get("running_home_score"), hk_r.get("running_away_score")
        rh_c, ra_c = hk_r.get("running_home_corners"), hk_r.get("running_away_corners")
        rc_tot = hk_r.get("running_corners")
        score_txt = f"{rh_s}-{ra_s}" if (rh_s is not None and ra_s is not None) else "—"
        if rh_c is not None and ra_c is not None:
            corn_txt = f"{int(rh_c)+int(ra_c)} ({rh_c}-{ra_c})"
        elif rc_tot is not None:
            corn_txt = str(rc_tot)
        else:
            corn_txt = "—"

        is_saved = mk_live in logged_hkjc_keys
        board_display.append({
            "Save?": False,
            "League": lg_m,
            "Match": f"{h_n} vs {a_n}",
            "Status": f"🔵 {st_raw}" if is_ip else "Pre-Match",
            "Min": est_min,
            "Score": score_txt,
            "Corners": corn_txt,
            "Pre μ": pm_tot if pm_tot is not None else np.nan,
            "HKJC Line": float(hk_r["hkjc_line"]),
            "HKJC Over": float(hk_r["hkjc_over"]) if hk_r.get("hkjc_over") else np.nan,
            "HKJC Under": float(hk_r["hkjc_under"]) if hk_r.get("hkjc_under") else np.nan,
            "Logged?": "✅ Saved" if is_saved else "—",
        })
        rec_save = {
            "match_key": mk_live,
            "league": lg_m,
            "match_date_utc": dt_utc_str,
            "home_team": h_n,
            "away_team": a_n,
            "match_period": st_raw or None,
            "pre_match_mu": pm_tot,
            "pre_match_mu_home": pm_h,
            "pre_match_mu_away": pm_a,
            "pre_match_sup": pm_sup,
            "pre_match_kappa": pm_kap,
            "pre_match_kappa_team": pm_ktm,
            "pre_match_pinnacle_tg": pm_tg,
            "pre_match_corner_line": pm_cln,
            "anchor_source": anc_s,
            "snapshot_period": snap_per,
            "snapshot_minute": est_min,
            "ht_hkjc_line": float(hk_r["hkjc_line"]),
            "ht_hkjc_over": float(hk_r["hkjc_over"]) if hk_r.get("hkjc_over") else None,
            "ht_hkjc_under": float(hk_r["hkjc_under"]) if hk_r.get("hkjc_under") else None,
            "live_notes": f"1-click HKJC board ({st_raw or 'LIVE'})",
        }
        if st_raw in ("FIRSTHALF", "HALFTIME"):
            if rh_s is not None and ra_s is not None:
                rec_save["ht_home_goals"] = int(rh_s)
                rec_save["ht_away_goals"] = int(ra_s)
            if rh_c is not None and ra_c is not None:
                rec_save["ht_home_corners"] = int(rh_c)
                rec_save["ht_away_corners"] = int(ra_c)
        board_payloads.append((mk_live, is_ip, rec_save))

    if not board_display:
        st.info(
            "No Big Five matches are currently live in-play on HKJC (`CHL`). "
            "During live games they appear here automatically for 1-click checkbox saving "
            "(tick **Also show upcoming pre-match** above to preview upcoming HKJC lines)."
        )
    else:
        df_board = pd.DataFrame(board_display)
        ed_board = st.data_editor(
            df_board,
            width="stretch",
            hide_index=True,
            disabled=["League", "Match", "Status", "Score", "Corners", "Pre μ", "HKJC Line", "HKJC Over", "HKJC Under", "Logged?"],
            column_config={
                "Save?": st.column_config.CheckboxColumn("Save?", default=False),
                "Min": st.column_config.NumberColumn("Min", min_value=0, max_value=110, step=1),
                "Pre μ": st.column_config.NumberColumn("Pre μ", format="%.2f"),
                "HKJC Line": st.column_config.NumberColumn("HKJC Line", format="%.1f"),
                "HKJC Over": st.column_config.NumberColumn("HKJC Over", format="%.2f"),
                "HKJC Under": st.column_config.NumberColumn("HKJC Under", format="%.2f"),
            },
            key=f"ht_hkjc_board_ed_{int(show_pre_hkjc)}",
        )
        sel_idx = ed_board.index[ed_board["Save?"].fillna(False).astype(bool)].tolist()
        if st.button(
            f"💾 Save Checked Live HKJC Snapshot(s) ({len(sel_idx)})",
            type="primary",
            width="stretch",
            disabled=(len(sel_idx) == 0 or bool(ht_err)),
            key="ht_hkjc_board_save_btn",
        ):
            ht_avail_cols = set(df_ht.columns.tolist()) if not df_ht.empty else None
            saved_ok = 0
            for idx_i in sel_idx:
                mk_i, _, rec_i = board_payloads[idx_i]
                rec_i = dict(rec_i)
                ed_min = ed_board.loc[idx_i, "Min"]
                if pd.notna(ed_min):
                    rec_i["snapshot_minute"] = int(ed_min)
                ok_s, msg_s = upsert_ht_hkjc_snapshot(
                    rec_i,
                    ft_already_synced=(mk_i in synced_ft_keys),
                    available_cols=ht_avail_cols,
                )
                if ok_s:
                    saved_ok += 1
                else:
                    st.error(msg_s)
            if saved_ok > 0:
                st.success(f"Saved {saved_ok} HKJC snapshot(s) directly to Supabase (`match_ht_ft_stats`).")
                st.rerun()

    st.markdown("---")
    st.markdown("#### 🔎 Detailed ESPN HT Boxscore & Optional Team-Corner Logger")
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
        sel_label = st.selectbox(
            "Select Match",
            [e["label"] for e in ht_events],
            key="ht_match_sel",
        )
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
        # Attach pre-match anchor from loaded cache if available, otherwise compute from team stats + default odds
        cached_fx_list = st.session_state.get("fixtures_by_league", {}).get(ht_league, [])
        fx_hit = next(
            (fx for fx in cached_fx_list if fx.get("home_team") == h_tm and fx.get("away_team") == a_tm),
            None,
        )
        pre_mu = pre_mu_h = pre_mu_a = pre_sup = pre_kap = pre_kap_tm = pre_tg = pre_corner_line = None
        anchor_src = None
        if fx_hit:
            pre_tg, pre_sup = extract_tg_sup(
                [fx_hit["odds_h"], fx_hit["odds_d"], fx_hit["odds_a"]],
                [fx_hit["odds_o"], fx_hit["odds_u"]],
                goal_line=fx_hit["goal_line"],
            )
            hf, ha, _, _ = get_team_venue_stats(team_stats, league_defaults, ht_league, h_tm, side="H")
            af, aa, _, _ = get_team_venue_stats(team_stats, league_defaults, ht_league, a_tm, side="A")
            hsf, hsa = get_team_venue_shots(team_stats, league_defaults, ht_league, h_tm, side="H")
            asf, asa = get_team_venue_shots(team_stats, league_defaults, ht_league, a_tm, side="A")
            pm = model.predict_fixture(
                encoder, ht_league, pre_tg, pre_sup, hf, ha, af, aa,
                home_shots_for=hsf, home_shots_ag=hsa, away_shots_for=asf, away_shots_ag=asa,
                league_defaults=league_defaults,
            )
            pre_mu = round(pm["mu_total"], 2)
            pre_mu_h = round(pm["mu_home"], 2)
            pre_mu_a = round(pm["mu_away"], 2)
            pre_sup = round(pre_sup, 2)
            pre_kap = round(pm["kappa"], 2)
            pre_kap_tm = round(pm.get("kappa_team", 12.0), 2)
            pre_tg = round(pre_tg, 2)
            anchor_src = "daily_cache"
            for sc in st.session_state.get("daily_corner_scans", []):
                if isinstance(sc, dict) and sc.get("home_team") == h_tm and sc.get("away_team") == a_tm:
                    bp = sc.get("best_play") or {}
                    if bp.get("line") is not None:
                        pre_corner_line = float(bp["line"])
                    break
        else:
            # Fallback to daily_corner_scans if kickoff already passed and fixture rotated out
            for sc in st.session_state.get("daily_corner_scans", []):
                if isinstance(sc, dict) and sc.get("home_team") == h_tm and sc.get("away_team") == a_tm:
                    if sc.get("mu_total") is not None:
                        pre_mu = round(float(sc["mu_total"]), 2)
                        pre_mu_h = round(float(sc["mu_home"]), 2) if sc.get("mu_home") is not None else None
                        pre_mu_a = round(float(sc["mu_away"]), 2) if sc.get("mu_away") is not None else None
                        pre_sup = round(float(sc["sup"]), 2) if sc.get("sup") is not None else None
                        pre_kap = round(float(sc["kappa"]), 2) if sc.get("kappa") is not None else None
                        pre_kap_tm = round(float(sc["kappa_team"]), 2) if sc.get("kappa_team") is not None else None
                        pre_tg = round(float(sc["tg"]), 2) if sc.get("tg") is not None else None
                        anchor_src = "daily_cache"
                        bp = sc.get("best_play") or {}
                        if bp.get("line") is not None:
                            pre_corner_line = float(bp["line"])
                    break

        st.markdown(f"#### {h_tm} vs {a_tm} — `{active_rec.get('_clock_detail', '')}`")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Score (Live / FT)", f"{active_rec.get('_live_h_goals', '—')} - {active_rec.get('_live_a_goals', '—')}", f"HT: {active_rec.get('ht_home_goals', '—')}-{active_rec.get('ht_away_goals', '—')}")
        m2.metric("1H Corners", f"{active_rec.get('ht_home_corners', '—')} - {active_rec.get('ht_away_corners', '—')}", f"Live/FT: {active_rec.get('_live_h_corners', '—')}-{active_rec.get('_live_a_corners', '—')}")
        m3.metric("1H Blocked Shots", f"{active_rec.get('ht_blocked_h', '—')} - {active_rec.get('ht_blocked_a', '—')}", f"Saves: {active_rec.get('ht_saves_h', '—')}-{active_rec.get('ht_saves_a', '—')}")
        m4.metric("1H Red Cards", f"{active_rec.get('ht_home_red', 0) or 0} - {active_rec.get('ht_away_red', 0) or 0}", f"1st Red: {active_rec.get('first_red_card_minute') or '—'}'")
        m5.metric("Pre-Match Anchor", f"μ {pre_mu:.2f}" if pre_mu is not None else "No Cache", f"SUP {pre_sup:+.2f}" if pre_sup is not None else "Optional manual below")

        # Plain-English Context Flags
        for fl in build_ht_context_flags(active_rec, pre_sup, pre_mu):
            st.write(f"- {fl}")

        # Neutral Remaining-Time Baseline (aligned with HKJC Full-Time Match Total Corner lines)
        ht_lg_info = bundle["league_info"].get(ht_league, {})
        f_2h_lg, _ = compute_empirical_2h_share(df_ht, league=ht_league, min_rows=50) if not df_ht.empty else (0.55, 0)
        mu_for_base = pre_mu if pre_mu is not None else float(ht_lg_info.get("prod_mu", 9.8))
        kap_for_base = pre_kap if pre_kap is not None else float(ht_lg_info.get("prod_kappa", 55.0))
        ht_hc_val = active_rec.get("ht_home_corners")
        ht_ac_val = active_rec.get("ht_away_corners")
        c_1h_known = (
            int(ht_hc_val) + int(ht_ac_val)
            if (ht_hc_val is not None and ht_ac_val is not None)
            else None
        )
        neutral = neutral_remaining_baseline(
            mu_for_base, kap_for_base, f_2h=f_2h_lg, ht_total_corners=c_1h_known
        )
        if neutral["expected_ft_total"] is not None:
            st.caption(
                f"**Neutral HT → FT Match Total Baseline (compare directly vs. HKJC Live CHL):** "
                f"Exp FT Total = **{neutral['expected_ft_total']:.2f}** "
                f"(1H actual **{c_1h_known}** + λ_2H **{neutral['lambda_rem']:.2f}** from μ_pre {mu_for_base:.2f} × "
                f"{f_2h_lg*100:.1f}% 2H share, κ_2H = {neutral['kappa_rem']:.1f})"
            )
            ht_ladder_fmt = {
                "FT Match Line": _num_fmt(1),
                "2H Needed": _num_fmt(1),
                "P(Over) %": _num_fmt(1, suffix="%"),
                "Fair Over": _num_fmt(2),
                "P(Under) %": _num_fmt(1, suffix="%"),
                "Fair Under": _num_fmt(2),
            }
            default_hk_line = float(np.clip(math.floor(neutral["expected_ft_total"]) + 0.5, 3.5, 20.5))
        else:
            st.caption(
                f"**Neutral 2H Baseline (no live adjustment):** λ_2H = **{neutral['lambda_rem']:.2f}** "
                f"(μ_pre {mu_for_base:.2f} × {f_2h_lg*100:.1f}% 2H share, κ_2H = {neutral['kappa_rem']:.1f})"
            )
            ht_ladder_fmt = {
                "Line": _num_fmt(1),
                "P(Over) %": _num_fmt(1, suffix="%"),
                "Fair Over": _num_fmt(2),
                "P(Under) %": _num_fmt(1, suffix="%"),
                "Fair Under": _num_fmt(2),
            }
            default_hk_line = 9.5
        render_copyable_table(neutral["ladder"], formatters=ht_ladder_fmt)

        if pre_mu_h is not None and pre_mu_a is not None:
            kap_tm_use = pre_kap_tm if pre_kap_tm is not None else float(ht_lg_info.get("prod_team_kappa", 12.0))
            tm_neutral_df = neutral_team_remaining_baselines(
                h_tm,
                a_tm,
                pre_mu_h,
                pre_mu_a,
                kap_tm_use,
                f_2h=f_2h_lg,
                ht_home_corners=ht_hc_val,
                ht_away_corners=ht_ac_val,
            )
            st.caption(
                f"**Calibrated Team-Corner Neutral Baseline (HC+AC Model, κ_team = {kap_tm_use:.1f}):** "
                "Reference for optional HKJC Team Corner Hi/Lo snapshots below."
            )
            render_copyable_table(
                tm_neutral_df,
                formatters={
                    "Pre μ": _num_fmt(2),
                    "2H Exp (λ_2H)": _num_fmt(2),
                    "FT Neutral Exp": _num_fmt(2),
                    "Ref Line": _num_fmt(1),
                    "P(Over) %": _num_fmt(1, suffix="%"),
                    "Fair Over": _num_fmt(2),
                    "Fair Under": _num_fmt(2),
                },
            )

        st.markdown("#### Log Real Live HKJC Odds (Manual Snapshot)")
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

        with st.expander("Optional: Team Corner Live Lines (Recommended — Highest Trailing-Favorite Signal)"):
            t1, t2, t3, t4, t5, t6 = st.columns(6)
            ht_h_ln = t1.number_input("Home Line", 0.0, 15.0, 0.0, 0.5, key="ht_h_ln")
            ht_h_o = t2.number_input("Home Over", 0.0, 15.0, 0.0, 0.01, key="ht_h_o")
            ht_h_u = t3.number_input("Home Under", 0.0, 15.0, 0.0, 0.01, key="ht_h_u")
            ht_a_ln = t4.number_input("Away Line", 0.0, 15.0, 0.0, 0.5, key="ht_a_ln")
            ht_a_o = t5.number_input("Away Over", 0.0, 15.0, 0.0, 0.01, key="ht_a_o")
            ht_a_u = t6.number_input("Away Under", 0.0, 15.0, 0.0, 0.01, key="ht_a_u")

        live_note = st.text_input("Optional Live Notes (e.g. heavy rain, dominant wingers, chasing must-win)", key="ht_live_note")

        if st.button("Log HT Snapshot to Supabase", type="primary", width="stretch", disabled=bool(ht_err), key="ht_log_btn"):
            save_rec = dict(active_rec)
            save_rec.update({
                "pre_match_mu": pre_mu,
                "pre_match_mu_home": pre_mu_h,
                "pre_match_mu_away": pre_mu_a,
                "pre_match_sup": pre_sup,
                "pre_match_kappa": pre_kap,
                "pre_match_kappa_team": pre_kap_tm,
                "pre_match_pinnacle_tg": pre_tg,
                "pre_match_corner_line": pre_corner_line,
                "anchor_source": anchor_src,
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
                st.success(msg_log)
                st.rerun()
            else:
                st.error(msg_log)

    if not df_ht.empty:
        st.markdown("---")
        f_2h_all, _ = compute_empirical_2h_share(df_ht, league=None, min_rows=50)
        ht_diag_df = summarize_ht_game_states(df_ht, f_2h=f_2h_all)
        if not ht_diag_df.empty:
            st.markdown("#### Empirical HT Game-State Breakdown (Stacked Team-Halves — Diagnostic Only)")
            st.caption(
                f"Stacks every verified match into 2 team-halves (Home & Away) using global 2H share **{f_2h_all*100:.1f}%**. "
                "Read-only tracker for the Phase 2 team-level 2H model (no live +EV badges until 300+ verified matches & 100+ HKJC snapshots)."
            )
            render_copyable_table(
                ht_diag_df,
                formatters={
                    "Avg 1H Corners": _num_fmt(2),
                    "Actual 2H Corners": _num_fmt(2),
                    "Pre-Match 2H Exp": _num_fmt(2),
                    "Lift vs Neutral %": _num_fmt(1, suffix="%", signed=True),
                },
            )

        st.markdown("#### Recent `match_ht_ft_stats` Rows (Copyable)")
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
                "pre_match_mu": _num_fmt(2),
                "pre_match_mu_home": _num_fmt(2),
                "pre_match_mu_away": _num_fmt(2),
                "pre_match_sup": _num_fmt(2, signed=True),
            },
        )
