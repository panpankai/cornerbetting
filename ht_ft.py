from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import requests

from db import _clean_value, _get_supabase_creds, _headers, make_match_key
from model import (
    LEAGUE_CONFIG,
    PolyUNegBinCornerModel,
    TEAM_NAME_ALIASES,
    _clean_name_key,
    _espn_stat_map,
    _espn_team_matches,
    _to_opt_int,
    normalize_team_name,
)

HT_FT_TABLE = "match_ht_ft_stats"

# Columns owned by automated ESPN HT/FT sync (Tab 5 HKJC logger must never overwrite these once synced)
SYNC_OWNED_COLS = {
    "match_key",
    "espn_event_id",
    "league",
    "match_date_utc",
    "home_team",
    "away_team",
    "match_period",
    "first_goal_minute",
    "first_goal_team",
    "first_red_card_minute",
    "first_red_card_team",
    "ht_home_goals",
    "ht_away_goals",
    "ht_home_corners",
    "ht_away_corners",
    "ht_home_red",
    "ht_away_red",
    "ht_shots_h",
    "ht_shots_a",
    "ht_sot_h",
    "ht_sot_a",
    "ht_blocked_h",
    "ht_blocked_a",
    "ht_saves_h",
    "ht_saves_a",
    "ft_home_goals",
    "ft_away_goals",
    "ft_home_corners",
    "ft_away_corners",
    "second_half_corners",
    "sh_home_corners",
    "sh_away_corners",
    "ft_home_red",
    "ft_away_red",
    "ft_shots_h",
    "ft_shots_a",
    "ft_sot_h",
    "ft_sot_a",
    "ft_blocked_h",
    "ft_blocked_a",
    "ft_saves_h",
    "ft_saves_a",
    "ft_crosses_h",
    "ft_crosses_a",
    "split_verified",
    "ft_stats_synced",
    "updated_at_utc",
}

ANCHOR_COLS = {
    "pre_match_mu",
    "pre_match_mu_home",
    "pre_match_mu_away",
    "pre_match_sup",
    "pre_match_kappa",
    "pre_match_kappa_team",
    "pre_match_pinnacle_tg",
    "pre_match_corner_line",
    "anchor_source",
}

# Columns owned exclusively by Tab 5 manual live HKJC entry (nightly sync must never overwrite these)
HKJC_OWNED_COLS = {
    "snapshot_period",
    "snapshot_minute",
    "ht_hkjc_line",
    "ht_hkjc_over",
    "ht_hkjc_under",
    "ht_home_corner_line",
    "ht_home_over",
    "ht_home_under",
    "ht_away_corner_line",
    "ht_away_over",
    "ht_away_under",
    "live_notes",
    "hkjc_logged",
    "logged_at_utc",
}

DEFAULT_EMPIRICAL_2H_SHARE = 0.55


class EspnRateLimitError(RuntimeError):
    """Raised when ESPN CDN returns HTTP 403/429 even after header fallback."""


def _espn_get_json(url: str, params: dict, raise_on_limit: bool = False) -> dict | None:
    """
    GET an ESPN JSON endpoint with lightweight User-Agent and a single default-requests-header
    retry if ESPN's CDN returns HTTP 403/429. Raises EspnRateLimitError when `raise_on_limit=True`.
    """
    last_status = None
    for hdrs in ({"User-Agent": "Mozilla/5.0"}, None):
        try:
            r = requests.get(url, params=params, headers=hdrs, timeout=15)
        except Exception:
            return None
        last_status = r.status_code
        if r.status_code == 200:
            try:
                return r.json()
            except Exception:
                return None
        if r.status_code not in (403, 429):
            return None
    if raise_on_limit and last_status in (403, 429):
        raise EspnRateLimitError(f"ESPN CDN returned HTTP {last_status} for {url} ({params})")
    return None


def _parse_clock_minute(clock_str) -> int | None:
    """Parse ESPN clock display like \"18'\" or \"45'+2'\" -> base integer minute (18, 45)."""
    if not clock_str:
        return None
    m = re.match(r"^\s*(\d+)", str(clock_str))
    return int(m.group(1)) if m else None


def _resolve_team_side(play_team_name: str, home_display: str, away_display: str, text: str = "") -> str | None:
    """Resolve commentary event team to 'H' or 'A'."""
    if play_team_name:
        if _espn_team_matches(home_display, play_team_name):
            return "H"
        if _espn_team_matches(away_display, play_team_name):
            return "A"
    # Rare fallback when play.team is absent: check text prefix
    if text:
        t_clean = _clean_name_key(text)
        h_clean = _clean_name_key(TEAM_NAME_ALIASES.get(_clean_name_key(home_display), home_display))
        a_clean = _clean_name_key(TEAM_NAME_ALIASES.get(_clean_name_key(away_display), away_display))
        h_pos = t_clean.find(h_clean) if h_clean else -1
        a_pos = t_clean.find(a_clean) if a_clean else -1
        if h_pos >= 0 and (a_pos < 0 or h_pos < a_pos):
            return "H"
        if a_pos >= 0 and (h_pos < 0 or a_pos < h_pos):
            return "A"
    return None


def _canonical_name(raw_name: str, known_teams=None) -> str:
    norm, ok = normalize_team_name(raw_name, known_teams)
    if ok:
        return norm
    key = _clean_name_key(raw_name)
    return TEAM_NAME_ALIASES.get(key, str(raw_name).strip())


def fetch_espn_scoreboard_events(league_name: str, ymd: str, raise_on_limit: bool = False) -> list[dict]:
    """Fetch ESPN public soccer scoreboard events for one YYYYMMDD date (0 API keys)."""
    cfg = LEAGUE_CONFIG.get(league_name) or {}
    slug = cfg.get("espn_slug")
    if not slug:
        return []
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
    data = _espn_get_json(url, {"dates": ymd}, raise_on_limit=raise_on_limit)
    if not isinstance(data, dict):
        return []
    return data.get("events", []) or []


def parse_espn_summary_ht_ft(
    sdata: dict,
    league_name: str,
    event_id: str,
    known_teams=None,
) -> dict | None:
    """
    Parse an ESPN /summary JSON payload into a match_ht_ft_stats row.
    Computes 1H/2H corners, 1H shots/SoT/blocked/saves/reds, exact first goal & red card minutes,
    and sets split_verified = (1H + 2H == boxscore FT corners for both H and A).
    """
    header = sdata.get("header") or {}
    comps = header.get("competitions") or []
    if not comps:
        return None
    hcomp = comps[0]
    competitors = hcomp.get("competitors") or []
    h_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
    a_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
    if not h_comp or not a_comp:
        return None

    home_disp = str((h_comp.get("team") or {}).get("displayName", "")).strip()
    away_disp = str((a_comp.get("team") or {}).get("displayName", "")).strip()
    if not home_disp or not away_disp:
        return None

    home_canon = _canonical_name(home_disp, known_teams)
    away_canon = _canonical_name(away_disp, known_teams)

    raw_date = str(hcomp.get("date") or header.get("date") or "")[:10]
    if not raw_date:
        return None

    st_type = (hcomp.get("status") or {}).get("type") or {}
    match_period = str(st_type.get("name", "")).strip().upper()
    is_finished = bool(st_type.get("completed")) and match_period in (
        "STATUS_FULL_TIME",
        "STATUS_FINAL_AET",
        "STATUS_FINAL_PEN",
    )

    # Boxscore totals (live or FT)
    ft_h_corners = ft_a_corners = None
    ft_shots_h = ft_shots_a = None
    ft_sot_h = ft_sot_a = None
    ft_blocked_h = ft_blocked_a = None
    ft_saves_h = ft_saves_a = None
    ft_red_h = ft_red_a = None
    ft_crosses_h = ft_crosses_a = None

    for tb in ((sdata.get("boxscore") or {}).get("teams") or []):
        tmap = _espn_stat_map(tb.get("statistics"))
        ha = tb.get("homeAway")
        if ha == "home":
            ft_h_corners = _to_opt_int(tmap.get("wonCorners"))
            ft_shots_h = _to_opt_int(tmap.get("totalShots"))
            ft_sot_h = _to_opt_int(tmap.get("shotsOnTarget"))
            ft_blocked_h = _to_opt_int(tmap.get("blockedShots"))
            ft_saves_h = _to_opt_int(tmap.get("saves"))
            ft_red_h = _to_opt_int(tmap.get("redCards"))
            ft_crosses_h = _to_opt_int(tmap.get("totalCrosses"))
        elif ha == "away":
            ft_a_corners = _to_opt_int(tmap.get("wonCorners"))
            ft_shots_a = _to_opt_int(tmap.get("totalShots"))
            ft_sot_a = _to_opt_int(tmap.get("shotsOnTarget"))
            ft_blocked_a = _to_opt_int(tmap.get("blockedShots"))
            ft_saves_a = _to_opt_int(tmap.get("saves"))
            ft_red_a = _to_opt_int(tmap.get("redCards"))
            ft_crosses_a = _to_opt_int(tmap.get("totalCrosses"))

    ft_h_goals = _to_opt_int(h_comp.get("score"))
    ft_a_goals = _to_opt_int(a_comp.get("score"))

    # Official HT goals from header linescores (period 1)
    ht_h_goals = ht_a_goals = None
    h_ls = h_comp.get("linescores") or []
    a_ls = a_comp.get("linescores") or []
    if h_ls and isinstance(h_ls[0], dict):
        ht_h_goals = _to_opt_int(h_ls[0].get("displayValue"))
    if a_ls and isinstance(a_ls[0], dict):
        ht_a_goals = _to_opt_int(a_ls[0].get("displayValue"))

    # Parse commentary for 1H/2H splits + exact first goal / red card timing
    comm = sdata.get("commentary") or []
    ht_hc = ht_ac = 0
    sh_hc = sh_ac = 0
    ht_blk_h = ht_blk_a = 0
    ht_sav_h = ht_sav_a = 0
    ht_sh_h = ht_sh_a = 0
    ht_sot_h = ht_sot_a = 0
    ht_red_h = ht_red_a = 0
    first_goal_min = first_goal_team = None
    first_red_min = first_red_team = None
    has_period_info = False

    for c in comm:
        txt = str(c.get("text", "")).strip()
        if not txt:
            continue
        play = c.get("play") or {}
        period_num = (play.get("period") or {}).get("number")
        clock_disp = (c.get("time") or {}).get("displayValue") or (play.get("clock") or {}).get("displayValue")
        minute_val = _parse_clock_minute(clock_disp)
        if period_num in (1, 2):
            has_period_info = True
        elif minute_val is not None:
            # Base minute <= 45 includes 1H stoppage time ("45'+2'"); 46..90 includes 2H + 90'+ stoppage
            if minute_val <= 45:
                period_num = 1
                has_period_info = True
            elif minute_val <= 90:
                period_num = 2
                has_period_info = True

        play_team_name = str((play.get("team") or {}).get("displayName", "")).strip()
        side = _resolve_team_side(play_team_name, home_disp, away_disp, txt)

        low = txt.lower()
        if txt.startswith("Corner,") and side in ("H", "A"):
            if period_num == 1:
                if side == "H":
                    ht_hc += 1
                else:
                    ht_ac += 1
            elif period_num == 2:
                if side == "H":
                    sh_hc += 1
                else:
                    sh_ac += 1
        elif txt.startswith("Attempt blocked.") and side in ("H", "A"):
            if period_num == 1:
                if side == "H":
                    ht_blk_h += 1
                    ht_sh_h += 1
                else:
                    ht_blk_a += 1
                    ht_sh_a += 1
        elif txt.startswith("Attempt saved.") and side in ("H", "A"):
            if period_num == 1:
                if side == "H":
                    ht_sh_h += 1
                    ht_sot_h += 1
                    ht_sav_a += 1  # Save belongs to opposing goalkeeper
                else:
                    ht_sh_a += 1
                    ht_sot_a += 1
                    ht_sav_h += 1
        elif txt.startswith("Attempt missed.") and side in ("H", "A"):
            if period_num == 1:
                if side == "H":
                    ht_sh_h += 1
                else:
                    ht_sh_a += 1
        elif txt.startswith("Goal!"):
            if minute_val is not None and (first_goal_min is None or minute_val < first_goal_min):
                first_goal_min = minute_val
                first_goal_team = side
            if period_num == 1 and side in ("H", "A") and "own goal" not in low:
                if side == "H":
                    ht_sh_h += 1
                    ht_sot_h += 1
                else:
                    ht_sh_a += 1
                    ht_sot_a += 1

        # Red card detection (direct red or second yellow)
        if ("red card" in low or "second yellow card" in low) and "shown" in low:
            if side in ("H", "A"):
                if period_num == 1:
                    if side == "H":
                        ht_red_h += 1
                    else:
                        ht_red_a += 1
                if minute_val is not None and (first_red_min is None or minute_val < first_red_min):
                    first_red_min = minute_val
                    first_red_team = side

    # Cross-check keyEvents for any red cards missed in commentary
    for ke in (sdata.get("keyEvents") or []):
        ktype = str((ke.get("type") or {}).get("text", "")).lower()
        ktxt = str(ke.get("text", "")).lower()
        if "red card" in ktype or "second yellow" in ktype or "red card" in ktxt:
            kteam = str((ke.get("team") or {}).get("displayName", "")).strip()
            kside = _resolve_team_side(kteam, home_disp, away_disp, ktxt)
            kmin = _parse_clock_minute((ke.get("clock") or {}).get("displayValue"))
            if kmin is not None and (first_red_min is None or kmin < first_red_min):
                first_red_min = kmin
                first_red_team = kside

    # Strict integrity check: commentary 1H + 2H corners must equal official boxscore FT corners
    split_verified = False
    if is_finished and has_period_info and ft_h_corners is not None and ft_a_corners is not None:
        split_verified = (ht_hc + sh_hc == ft_h_corners) and (ht_ac + sh_ac == ft_a_corners)

    second_half_corners = None
    if is_finished and ft_h_corners is not None and ft_a_corners is not None and split_verified:
        second_half_corners = (ft_h_corners + ft_a_corners) - (ht_hc + ht_ac)

    # Fall back to boxscore when inspecting a live 1H/HT match that lacks commentary period tags
    use_ht_vals = has_period_info or (match_period in ("STATUS_FIRST_HALF", "STATUS_HALFTIME"))
    out_ht_hc = ht_hc if use_ht_vals else None
    out_ht_ac = ht_ac if use_ht_vals else None

    if match_period == "STATUS_HALFTIME" and ft_h_corners is not None and ft_a_corners is not None:
        # At Half-Time, boxscore totals ARE the official 1H totals (preserve 0 values cleanly)
        out_ht_hc = ft_h_corners
        out_ht_ac = ft_a_corners
        ht_sh_h = ft_shots_h if ft_shots_h is not None else ht_sh_h
        ht_sh_a = ft_shots_a if ft_shots_a is not None else ht_sh_a
        ht_sot_h = ft_sot_h if ft_sot_h is not None else ht_sot_h
        ht_sot_a = ft_sot_a if ft_sot_a is not None else ht_sot_a
        ht_blk_h = ft_blocked_h if ft_blocked_h is not None else ht_blk_h
        ht_blk_a = ft_blocked_a if ft_blocked_a is not None else ht_blk_a
        ht_sav_h = ft_saves_h if ft_saves_h is not None else ht_sav_h
        ht_sav_a = ft_saves_a if ft_saves_a is not None else ht_sav_a
        ht_red_h = ft_red_h if ft_red_h is not None else ht_red_h
        ht_red_a = ft_red_a if ft_red_a is not None else ht_red_a
        if ht_h_goals is None:
            ht_h_goals = ft_h_goals
        if ht_a_goals is None:
            ht_a_goals = ft_a_goals

    now_utc_iso = pd.Timestamp.utcnow().isoformat()
    match_key = make_match_key(league_name, raw_date, home_canon, away_canon)

    return {
        "match_key": match_key,
        "espn_event_id": str(event_id),
        "league": league_name,
        "match_date_utc": raw_date,
        "home_team": home_canon,
        "away_team": away_canon,
        "match_period": match_period,
        "first_goal_minute": first_goal_min,
        "first_goal_team": first_goal_team,
        "first_red_card_minute": first_red_min,
        "first_red_card_team": first_red_team,
        "ht_home_goals": ht_h_goals,
        "ht_away_goals": ht_a_goals,
        "ht_home_corners": out_ht_hc,
        "ht_away_corners": out_ht_ac,
        "ht_home_red": ht_red_h if use_ht_vals else None,
        "ht_away_red": ht_red_a if use_ht_vals else None,
        "ht_shots_h": ht_sh_h if use_ht_vals else None,
        "ht_shots_a": ht_sh_a if use_ht_vals else None,
        "ht_sot_h": ht_sot_h if use_ht_vals else None,
        "ht_sot_a": ht_sot_a if use_ht_vals else None,
        "ht_blocked_h": ht_blk_h if use_ht_vals else None,
        "ht_blocked_a": ht_blk_a if use_ht_vals else None,
        "ht_saves_h": ht_sav_h if use_ht_vals else None,
        "ht_saves_a": ht_sav_a if use_ht_vals else None,
        "ft_home_goals": ft_h_goals if is_finished else None,
        "ft_away_goals": ft_a_goals if is_finished else None,
        "ft_home_corners": ft_h_corners if is_finished else None,
        "ft_away_corners": ft_a_corners if is_finished else None,
        "second_half_corners": second_half_corners,
        "sh_home_corners": sh_hc if (is_finished and split_verified) else None,
        "sh_away_corners": sh_ac if (is_finished and split_verified) else None,
        "ft_home_red": ft_red_h if is_finished else None,
        "ft_away_red": ft_red_a if is_finished else None,
        "ft_shots_h": ft_shots_h if is_finished else None,
        "ft_shots_a": ft_shots_a if is_finished else None,
        "ft_sot_h": ft_sot_h if is_finished else None,
        "ft_sot_a": ft_sot_a if is_finished else None,
        "ft_blocked_h": ft_blocked_h if is_finished else None,
        "ft_blocked_a": ft_blocked_a if is_finished else None,
        "ft_saves_h": ft_saves_h if is_finished else None,
        "ft_saves_a": ft_saves_a if is_finished else None,
        "ft_crosses_h": ft_crosses_h if is_finished else None,
        "ft_crosses_a": ft_crosses_a if is_finished else None,
        "split_verified": bool(split_verified),
        "ft_stats_synced": bool(is_finished and ft_h_corners is not None and ft_a_corners is not None),
        "updated_at_utc": now_utc_iso,
        # Extra live display helpers (stripped before DB upsert)
        "_clock_detail": str(st_type.get("shortDetail") or st_type.get("detail") or match_period),
        "_live_h_corners": ft_h_corners,
        "_live_a_corners": ft_a_corners,
        "_live_h_goals": ft_h_goals,
        "_live_a_goals": ft_a_goals,
        "_live_h_shots": ft_shots_h,
        "_live_a_shots": ft_shots_a,
        "_live_h_blocked": ft_blocked_h,
        "_live_a_blocked": ft_blocked_a,
        "_live_h_saves": ft_saves_h,
        "_live_a_saves": ft_saves_a,
        "_live_h_red": ft_red_h,
        "_live_a_red": ft_red_a,
    }


def fetch_espn_match_ht_ft(
    league_name: str,
    event_id: str,
    known_teams=None,
    raise_on_limit: bool = False,
) -> dict | None:
    """Fetch ESPN /summary for one match and parse HT/FT + live corner stats (0 API keys)."""
    cfg = LEAGUE_CONFIG.get(league_name) or {}
    slug = cfg.get("espn_slug")
    if not slug or not event_id:
        return None
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary"
    data = _espn_get_json(url, {"event": str(event_id)}, raise_on_limit=raise_on_limit)
    if not isinstance(data, dict):
        return None
    return parse_espn_summary_ht_ft(data, league_name, str(event_id), known_teams=known_teams)


# ============================================================
# Non-Destructive Supabase Persistence (match_ht_ft_stats)
# ============================================================

def _strip_private_keys(rec: dict, allowed: set[str]) -> dict:
    return {k: _clean_value(v) for k, v in rec.items() if k in allowed and not str(k).startswith("_")}


def load_ht_ft_stats(limit: int = 2000) -> tuple[pd.DataFrame, str | None]:
    """Paginated read from Supabase (1,000 rows/page) so >1,000 HT/FT rows never truncate silently."""
    url, key = _get_supabase_creds()
    if not url or not key:
        return pd.DataFrame(), "Missing Supabase credentials."
    target = max(1, int(limit))
    page_size = 1000
    rows: list[dict] = []
    offset = 0
    try:
        while len(rows) < target:
            ask = min(page_size, target - len(rows))
            resp = requests.get(
                f"{url}/rest/v1/{HT_FT_TABLE}",
                headers=_headers(key),
                params={
                    "select": "*",
                    "order": "match_date_utc.desc",
                    "limit": str(ask),
                    "offset": str(offset),
                },
                timeout=15,
            )
            if resp.status_code != 200:
                if rows:
                    break
                return pd.DataFrame(), f"Supabase read error ({resp.status_code}): {resp.text[:220]}"
            batch = resp.json() or []
            if not batch:
                break
            rows.extend(batch)
            if len(batch) < ask:
                break
            offset += len(batch)
        return pd.DataFrame(rows), None
    except Exception as e:
        if rows:
            return pd.DataFrame(rows), None
        return pd.DataFrame(), f"Supabase read error: {e}"


def get_synced_ft_match_keys(df_ht: pd.DataFrame) -> set[str]:
    if df_ht.empty or "match_key" not in df_ht.columns:
        return set()
    mask = df_ht.get("ft_stats_synced", pd.Series(False, index=df_ht.index)).fillna(False).astype(bool)
    return set(df_ht.loc[mask, "match_key"].astype(str).tolist())


def patch_ht_ft_anchors(
    anchor_patches: list[dict],
    available_cols: set[str] | None = None,
) -> tuple[int, str]:
    """
    Non-destructively backfill missing pre-match anchor columns (`pre_match_mu`, `pre_match_mu_home`,
    `pre_match_mu_away`, `pre_match_kappa`, `pre_match_kappa_team`, `pre_match_sup`,
    `pre_match_pinnacle_tg`, `pre_match_corner_line`, `anchor_source`) onto
    existing `match_ht_ft_stats` rows by `match_key` without touching any HT/FT or HKJC columns.
    """
    if not anchor_patches:
        return 0, "No missing pre-match anchors to patch."
    url, key = _get_supabase_creds()
    if not url or not key:
        return 0, "Missing Supabase credentials."

    allowed_anchor = ANCHOR_COLS if not available_cols else (ANCHOR_COLS & set(available_cols))
    now_iso = pd.Timestamp.utcnow().isoformat()
    ok_cnt = 0
    errors = []
    for item in anchor_patches:
        mk = str(item.get("match_key") or "").strip()
        if not mk:
            continue
        body = {
            k: _clean_value(v)
            for k, v in item.items()
            if k in allowed_anchor and _clean_value(v) is not None
        }
        if not body:
            continue
        body["updated_at_utc"] = now_iso
        try:
            resp = requests.patch(
                f"{url}/rest/v1/{HT_FT_TABLE}",
                headers=_headers(key, prefer="return=minimal"),
                params={"match_key": f"eq.{mk}"},
                json=body,
                timeout=15,
            )
            if resp.status_code in (200, 204):
                ok_cnt += 1
            else:
                errors.append(f"{mk}: HTTP {resp.status_code}")
        except Exception as e:
            errors.append(f"{mk}: {e}")

    if errors and ok_cnt == 0:
        return 0, f"Anchor patch failed: {' | '.join(errors[:5])}"
    if errors:
        return ok_cnt, f"Patched {ok_cnt}/{len(anchor_patches)} anchor row(s). Errors: {' | '.join(errors[:3])}"
    return ok_cnt, f"Backfilled pre-match anchors on {ok_cnt} existing row(s)."


def upsert_ht_ft_stats_from_sync(
    records: list[dict],
    existing_keys: set[str] | None = None,
    available_cols: set[str] | None = None,
) -> tuple[int, str]:
    """
    Non-destructive upsert used by GitHub Actions / backfill_ht_ft.py.
    Only sends SYNC_OWNED_COLS (+ ANCHOR_COLS), so existing manual ht_hkjc_* columns are never overwritten.
    """
    if not records:
        return 0, "No HT/FT records to upsert."
    url, key = _get_supabase_creds()
    if not url or not key:
        return 0, "Missing Supabase credentials."

    allowed = SYNC_OWNED_COLS | ANCHOR_COLS
    if available_cols:
        allowed = allowed & set(available_cols)
    cleaned = [_strip_private_keys(r, allowed) for r in records]
    # Remove None anchors on existing rows so live anchors written by Tab 5 are preserved
    if existing_keys:
        for row in cleaned:
            if row.get("match_key") in existing_keys:
                for ak in ANCHOR_COLS:
                    if row.get(ak) is None:
                        row.pop(ak, None)

    # PostgREST requires every object in a bulk JSON array to share the exact same key set (else HTTP 400 PGRST102).
    # Group rows by sorted key signature before upserting each homogeneous batch.
    batches: dict[tuple[str, ...], list[dict]] = {}
    for row in cleaned:
        sig = tuple(sorted(row.keys()))
        batches.setdefault(sig, []).append(row)

    total_ok = 0
    errors = []
    for sig, batch_rows in batches.items():
        try:
            resp = requests.post(
                f"{url}/rest/v1/{HT_FT_TABLE}",
                headers=_headers(key, prefer="resolution=merge-duplicates,return=minimal"),
                params={"on_conflict": "match_key"},
                json=batch_rows,
                timeout=20,
            )
            if resp.status_code in (200, 201, 204):
                total_ok += len(batch_rows)
            else:
                errors.append(f"HTTP {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            errors.append(str(e))

    if errors and total_ok == 0:
        return 0, f"Supabase upsert failed: {' | '.join(errors)}"
    if errors:
        return total_ok, f"Partially upserted {total_ok}/{len(cleaned)} row(s). Errors: {' | '.join(errors)}"
    return total_ok, f"Upserted {total_ok} HT/FT stat row(s) to {HT_FT_TABLE} ({len(batches)} batch(es))."


def upsert_ht_hkjc_snapshot(
    record: dict,
    ft_already_synced: bool = False,
    available_cols: set[str] | None = None,
) -> tuple[bool, str]:
    """
    Non-destructive upsert used by Tab 5 (manual live HKJC logger).
    Always writes identity + HKJC_OWNED_COLS; only writes HT/anchor preview fields when ft_stats_synced is False.
    """
    url, key = _get_supabase_creds()
    if not url or not key:
        return False, "Missing Supabase credentials."

    base_identity = {"match_key", "espn_event_id", "league", "match_date_utc", "home_team", "away_team", "updated_at_utc"}
    ht_preview = {
        "match_period", "first_goal_minute", "first_goal_team", "first_red_card_minute", "first_red_card_team",
        "ht_home_goals", "ht_away_goals", "ht_home_corners", "ht_away_corners",
        "ht_home_red", "ht_away_red", "ht_shots_h", "ht_shots_a",
        "ht_sot_h", "ht_sot_a", "ht_blocked_h", "ht_blocked_a", "ht_saves_h", "ht_saves_a",
    }
    allowed = base_identity | HKJC_OWNED_COLS | (set() if ft_already_synced else (ht_preview | ANCHOR_COLS))
    if available_cols:
        allowed = allowed & set(available_cols)
    body = _strip_private_keys(record, allowed)
    body["hkjc_logged"] = True
    body["logged_at_utc"] = pd.Timestamp.utcnow().isoformat()
    body["updated_at_utc"] = body["logged_at_utc"]

    try:
        resp = requests.post(
            f"{url}/rest/v1/{HT_FT_TABLE}",
            headers=_headers(key, prefer="resolution=merge-duplicates,return=representation"),
            params={"on_conflict": "match_key"},
            json=[body],
            timeout=15,
        )
        if resp.status_code in (200, 201):
            return True, f"Logged live HKJC snapshot for {body['home_team']} vs {body['away_team']}."
        return False, f"Snapshot log failed ({resp.status_code}): {resp.text[:220]}"
    except Exception as e:
        return False, f"Snapshot log error: {e}"


# ============================================================
# Neutral Remaining-Time Baseline & Plain-English Context Flags
# ============================================================

def compute_empirical_2h_share(df_ht: pd.DataFrame, league: str | None = None, min_rows: int = 50) -> tuple[float, int]:
    """Return (empirical f_2H share, verified_row_count). Falls back to 0.55 until min_rows collected."""
    if df_ht.empty or "split_verified" not in df_ht.columns:
        return DEFAULT_EMPIRICAL_2H_SHARE, 0
    sub = df_ht[df_ht["split_verified"].fillna(False).astype(bool)].copy()
    if league and "league" in sub.columns:
        lg_sub = sub[sub["league"] == league]
        if len(lg_sub) >= min_rows:
            sub = lg_sub
    if len(sub) < min_rows:
        return DEFAULT_EMPIRICAL_2H_SHARE, len(sub)

    tot = pd.to_numeric(sub["ft_home_corners"], errors="coerce") + pd.to_numeric(sub["ft_away_corners"], errors="coerce")
    sh = pd.to_numeric(sub["second_half_corners"], errors="coerce")
    valid = tot.notna() & sh.notna() & (tot > 0)
    if int(valid.sum()) < min_rows:
        return DEFAULT_EMPIRICAL_2H_SHARE, int(valid.sum())
    share = float(sh[valid].sum() / tot[valid].sum())
    return float(np.clip(share, 0.45, 0.65)), int(valid.sum())


def neutral_remaining_baseline(
    pre_match_mu: float,
    pre_match_kappa: float,
    f_2h: float = DEFAULT_EMPIRICAL_2H_SHARE,
    ht_total_corners: int | None = None,
) -> dict:
    """
    Neutral Half-Time -> Full-Time / 2nd-Half remaining-time baseline using empirical 2H corner share
    (NOT naive 50/50) fed through the existing Negative Binomial distribution.
    When `ht_total_corners` is known, adds `FT Match Line` (= C_1H + 2H_line) to match HKJC's live CHL board.
    """
    lam_rem = max(0.5, float(pre_match_mu) * float(f_2h))
    # Remaining-count dispersion scales roughly proportionally with fraction remaining
    kap_rem = max(8.0, float(pre_match_kappa) * float(f_2h))
    base_2h = max(1.5, math.floor(lam_rem) - 1.5)
    lines_2h = tuple(base_2h + k for k in range(5))
    ladder = PolyUNegBinCornerModel.fair_odds_ladder(lam_rem, kap_rem, lines=lines_2h)
    exp_ft = None
    if ht_total_corners is not None:
        c_1h = max(0, int(ht_total_corners))
        exp_ft = round(c_1h + lam_rem, 2)
        ladder = ladder.rename(columns={"Line": "2H Needed"})
        ladder.insert(0, "FT Match Line", [c_1h + ln for ln in lines_2h])
    return {
        "lambda_rem": round(lam_rem, 2),
        "kappa_rem": round(kap_rem, 1),
        "expected_ft_total": exp_ft,
        "ladder": ladder,
    }


def neutral_team_remaining_baselines(
    home_team: str,
    away_team: str,
    pre_mu_home: float,
    pre_mu_away: float,
    pre_kappa_team: float,
    f_2h: float = DEFAULT_EMPIRICAL_2H_SHARE,
    ht_home_corners: int | None = None,
    ht_away_corners: int | None = None,
) -> pd.DataFrame:
    """
    Calibrated Home & Away 2H/FT team-corner neutral baseline table powered by the separate HC/AC model
    (`mu_home`, `mu_away`, `kappa_team`). Useful reference when logging live HKJC Team Corner snapshots.
    """
    rows = []
    kap_rem = max(4.0, float(pre_kappa_team) * float(f_2h))
    for side_lbl, tm_nm, pre_mu, c_1h in (
        ("Home", home_team, pre_mu_home, ht_home_corners),
        ("Away", away_team, pre_mu_away, ht_away_corners),
    ):
        lam_2h = max(0.3, float(pre_mu) * float(f_2h))
        if c_1h is not None:
            c1 = max(0, int(c_1h))
            ft_exp = c1 + lam_2h
            near_2h = max(0.5, math.floor(lam_2h) + 0.5)
            near_ft = c1 + near_2h
        else:
            c1 = None
            ft_exp = None
            near_2h = max(0.5, math.floor(lam_2h) + 0.5)
            near_ft = near_2h
        po, pu, _, fo, fu = PolyUNegBinCornerModel.fair_odds_for_line(lam_2h, kap_rem, near_2h)
        rows.append({
            "Team": f"{tm_nm} ({side_lbl[0]})",
            "Pre μ": round(float(pre_mu), 2),
            "1H Actual": c1 if c1 is not None else "—",
            "2H Exp (λ_2H)": round(lam_2h, 2),
            "FT Neutral Exp": round(ft_exp, 2) if ft_exp is not None else "—",
            "Ref Line": near_ft,
            "P(Over) %": round(po * 100.0, 1),
            "Fair Over": round(fo, 2) if pd.notna(fo) else np.nan,
            "Fair Under": round(fu, 2) if pd.notna(fu) else np.nan,
        })
    return pd.DataFrame(rows)


def build_ht_context_flags(rec: dict, pre_sup: float | None, pre_mu: float | None) -> list[str]:
    """Plain-English Half-Time game-state flags (no premature +EV badges before Phase 2 gate)."""
    flags = []
    hg = rec.get("ht_home_goals")
    ag = rec.get("ht_away_goals")
    if hg is None:
        hg = rec.get("_live_h_goals")
    if ag is None:
        ag = rec.get("_live_a_goals")

    if pre_sup is not None and hg is not None and ag is not None:
        if pre_sup >= 0.45 and hg < ag:
            flags.append("Pre-match home favorite trailing — historically elevated 2H chasing corners.")
        elif pre_sup <= -0.45 and ag < hg:
            flags.append("Pre-match away favorite trailing — historically elevated 2H chasing corners.")
        elif hg == 0 and ag == 0:
            flags.append("0-0 at HT — open stalemate can lift 2H urgency.")
        elif abs(hg - ag) >= 2:
            flags.append("2+ goal lead — late-game tempo may cool down.")

    rmin = rec.get("first_red_card_minute")
    rteam = rec.get("first_red_card_team")
    if rmin is not None:
        side_txt = "Home" if rteam == "H" else ("Away" if rteam == "A" else "Unknown")
        flags.append(f"Red card at {rmin}' ({side_txt}) — major remaining-time game-state shift.")

    blk_h = rec.get("ht_blocked_h") if rec.get("ht_blocked_h") is not None else rec.get("_live_h_blocked")
    blk_a = rec.get("ht_blocked_a") if rec.get("ht_blocked_a") is not None else rec.get("_live_a_blocked")
    hc = rec.get("ht_home_corners") if rec.get("ht_home_corners") is not None else rec.get("_live_h_corners")
    ac = rec.get("ht_away_corners") if rec.get("ht_away_corners") is not None else rec.get("_live_a_corners")
    if blk_h is not None and blk_a is not None and hc is not None and ac is not None:
        tot_blk = int(blk_h) + int(blk_a)
        tot_c = int(hc) + int(ac)
        if tot_blk >= 5 and tot_c <= 3:
            flags.append(f"High 1H blocked shots ({tot_blk}) vs low 1H corners ({tot_c}) — deflection pressure building.")

    if pre_mu is not None and hc is not None and ac is not None:
        tot_c = int(hc) + int(ac)
        if tot_c >= pre_mu * 0.70:
            flags.append(f"Fast 1H corner pace ({tot_c} vs pre-match {pre_mu:.2f} FT exp) — watch regression vs tempo.")
        elif tot_c <= pre_mu * 0.25:
            flags.append(f"Slow 1H corner pace ({tot_c} vs pre-match {pre_mu:.2f} FT exp).")

    if not flags:
        flags.append("Balanced game state — no extreme 1H flags triggered.")
    return flags


def summarize_ht_game_states(
    df_ht: pd.DataFrame,
    f_2h: float = DEFAULT_EMPIRICAL_2H_SHARE,
) -> pd.DataFrame:
    """
    Read-only Phase 2 empirical diagnostic: stacks verified HT/FT matches into team-halves
    (2 rows per match: Home and Away) grouped by each team's Half-Time goal difference.
    Compares actual 2H team corners against the neutral pre-match Part 1 team expectation (mu_team * f_2h).
    """
    if df_ht is None or df_ht.empty:
        return pd.DataFrame()
    req = {"ht_home_goals", "ht_away_goals", "ht_home_corners", "ht_away_corners", "ft_home_corners", "ft_away_corners"}
    if not req.issubset(df_ht.columns):
        return pd.DataFrame()

    sub = df_ht.copy()
    if "split_verified" in sub.columns:
        sub = sub[sub["split_verified"].fillna(False).astype(bool)]
    if sub.empty:
        return pd.DataFrame()

    has_sh = "sh_home_corners" in sub.columns and "sh_away_corners" in sub.columns
    has_tm_mu = "pre_match_mu_home" in sub.columns and "pre_match_mu_away" in sub.columns

    records = []
    for row in sub.itertuples(index=False):
        hg = getattr(row, "ht_home_goals", None)
        ag = getattr(row, "ht_away_goals", None)
        hc1 = getattr(row, "ht_home_corners", None)
        ac1 = getattr(row, "ht_away_corners", None)
        hcf = getattr(row, "ft_home_corners", None)
        acf = getattr(row, "ft_away_corners", None)
        if any(pd.isna(v) for v in (hg, ag, hc1, ac1, hcf, acf)):
            continue

        sh_h = getattr(row, "sh_home_corners", None) if has_sh else None
        sh_a = getattr(row, "sh_away_corners", None) if has_sh else None
        sh_h = float(sh_h) if pd.notna(sh_h) else float(hcf) - float(hc1)
        sh_a = float(sh_a) if pd.notna(sh_a) else float(acf) - float(ac1)
        if sh_h < 0 or sh_a < 0:
            continue

        mu_h = getattr(row, "pre_match_mu_home", None) if has_tm_mu else None
        mu_a = getattr(row, "pre_match_mu_away", None) if has_tm_mu else None
        gd_h = int(hg) - int(ag)

        for gd_val, c1_val, c2_val, pre_mu_tm in (
            (gd_h, float(hc1), sh_h, float(mu_h) if pd.notna(mu_h) else np.nan),
            (-gd_h, float(ac1), sh_a, float(mu_a) if pd.notna(mu_a) else np.nan),
        ):
            if gd_val <= -2:
                bkt = "Trailing 2+ (≤ -2)"
            elif gd_val == -1:
                bkt = "Trailing 1 (-1)"
            elif gd_val == 0:
                bkt = "Level (0)"
            elif gd_val == 1:
                bkt = "Leading 1 (+1)"
            else:
                bkt = "Leading 2+ (≥ +2)"
            records.append({
                "bucket": bkt,
                "c1": c1_val,
                "c2": c2_val,
                "exp_2h": pre_mu_tm * float(f_2h) if pd.notna(pre_mu_tm) else np.nan,
            })

    if not records:
        return pd.DataFrame()

    rdf = pd.DataFrame(records)
    order = [
        "Trailing 2+ (≤ -2)",
        "Trailing 1 (-1)",
        "Level (0)",
        "Leading 1 (+1)",
        "Leading 2+ (≥ +2)",
    ]
    out_rows = []
    for bkt in order:
        grp = rdf[rdf["bucket"] == bkt]
        if grp.empty:
            continue
        n = len(grp)
        avg_1h = float(grp["c1"].mean())
        avg_2h = float(grp["c2"].mean())
        anc = grp[grp["exp_2h"].notna()]
        if len(anc) >= 1 and float(anc["exp_2h"].mean()) > 0:
            avg_exp = float(anc["exp_2h"].mean())
            act_anc = float(anc["c2"].mean())
            lift_pct = ((act_anc / avg_exp) - 1.0) * 100.0
        else:
            avg_exp = np.nan
            lift_pct = np.nan
        out_rows.append({
            "Team HT State": bkt,
            "Team-Halves (N)": n,
            "Avg 1H Corners": round(avg_1h, 2),
            "Actual 2H Corners": round(avg_2h, 2),
            "Anchored (N)": len(anc),
            "Pre-Match 2H Exp": round(avg_exp, 2) if pd.notna(avg_exp) else np.nan,
            "Lift vs Neutral %": round(lift_pct, 1) if pd.notna(lift_pct) else np.nan,
        })
    return pd.DataFrame(out_rows)
