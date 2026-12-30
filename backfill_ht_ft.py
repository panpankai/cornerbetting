from __future__ import annotations

import os
import sys
import time
from datetime import timedelta

import pandas as pd

from db import _get_supabase_creds, load_bets, load_scan_snapshot, make_match_key
from ht_ft import (
    fetch_espn_match_ht_ft,
    fetch_espn_scoreboard_events,
    get_synced_ft_match_keys,
    load_ht_ft_stats,
    patch_ht_ft_anchors,
    upsert_ht_ft_stats_from_sync,
)
from model import (
    LEAGUE_CONFIG,
    _espn_team_matches,
    extract_tg_sup,
    fetch_all_football_data,
    get_team_venue_shots,
    get_team_venue_stats,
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
    has_tg = "tg" in eval_df.columns
    has_sup = "sup" in eval_df.columns
    has_mu_h = "pred_mu_home" in eval_df.columns
    has_mu_a = "pred_mu_away" in eval_df.columns
    has_kap_tm = "pred_kappa_team" in eval_df.columns
    for row in eval_df.itertuples(index=False):
        key = (str(row.league), str(row.date))
        rec = {
            "home": str(row.home),
            "away": str(row.away),
            "mu": float(row.pred_lambda),
            "kappa": float(row.pred_kappa),
            "source": "eval_walk_forward",
        }
        if has_mu_h and pd.notna(row.pred_mu_home):
            rec["mu_home"] = float(row.pred_mu_home)
        if has_mu_a and pd.notna(row.pred_mu_away):
            rec["mu_away"] = float(row.pred_mu_away)
        if has_kap_tm and pd.notna(row.pred_kappa_team):
            rec["kappa_team"] = float(row.pred_kappa_team)
        if has_tg and pd.notna(row.tg):
            rec["tg"] = float(row.tg)
        if has_sup and pd.notna(row.sup):
            rec["sup"] = float(row.sup)
        idx.setdefault(key, []).append(rec)
    return idx


def _build_fallback_anchor_index(bundle: dict | None) -> dict:
    """
    Same-day fallback anchor index built from `fixture_scan_cache` (daily Odds API scans)
    and `corner_bets`, used when ESPN already has a finished match before football-data.co.uk publishes it.
    """
    idx = {}
    try:
        snap, _ = load_scan_snapshot()
        payload = (snap or {}).get("payload")
        if isinstance(payload, dict):
            for sc in (payload.get("corner_scans") or []):
                if not isinstance(sc, dict) or sc.get("mu_total") is None:
                    continue
                key = (str(sc.get("league", "")), str(sc.get("match_date", ""))[:10])
                bp = sc.get("best_play") or {}
                idx.setdefault(key, []).append({
                    "home": str(sc.get("home_team", "")),
                    "away": str(sc.get("away_team", "")),
                    "mu": float(sc["mu_total"]),
                    "mu_home": float(sc["mu_home"]) if sc.get("mu_home") is not None else None,
                    "mu_away": float(sc["mu_away"]) if sc.get("mu_away") is not None else None,
                    "kappa": float(sc["kappa"]) if sc.get("kappa") is not None else None,
                    "kappa_team": float(sc["kappa_team"]) if sc.get("kappa_team") is not None else None,
                    "tg": float(sc["tg"]) if sc.get("tg") is not None else None,
                    "sup": float(sc["sup"]) if sc.get("sup") is not None else None,
                    "corner_line": float(bp["line"]) if bp.get("line") is not None else None,
                    "source": "daily_cache",
                })
            if bundle:
                model = bundle["prod_model"]
                encoder = bundle["prod_encoder"]
                team_stats = bundle["team_stats"]
                league_defaults = bundle["league_defaults"]
                for lg, fx_list in (payload.get("fixtures_by_league") or {}).items():
                    if not isinstance(fx_list, list):
                        continue
                    for fx in fx_list:
                        if not isinstance(fx, dict):
                            continue
                        try:
                            tg, sup = extract_tg_sup(
                                [fx["odds_h"], fx["odds_d"], fx["odds_a"]],
                                [fx["odds_o"], fx["odds_u"]],
                                goal_line=fx.get("goal_line", 2.5),
                            )
                            hf, ha, _, _ = get_team_venue_stats(team_stats, league_defaults, lg, fx["home_team"], side="H")
                            af, aa, _, _ = get_team_venue_stats(team_stats, league_defaults, lg, fx["away_team"], side="A")
                            hsf, hsa = get_team_venue_shots(team_stats, league_defaults, lg, fx["home_team"], side="H")
                            asf, asa = get_team_venue_shots(team_stats, league_defaults, lg, fx["away_team"], side="A")
                            pm = model.predict_fixture(
                                encoder, lg, tg, sup, hf, ha, af, aa,
                                home_shots_for=hsf, home_shots_ag=hsa,
                                away_shots_for=asf, away_shots_ag=asa,
                                league_defaults=league_defaults,
                            )
                            key = (str(lg), str(fx.get("match_date", ""))[:10])
                            idx.setdefault(key, []).append({
                                "home": str(fx["home_team"]),
                                "away": str(fx["away_team"]),
                                "mu": float(pm["mu_total"]),
                                "mu_home": float(pm["mu_home"]),
                                "mu_away": float(pm["mu_away"]),
                                "kappa": float(pm["kappa"]),
                                "kappa_team": float(pm.get("kappa_team", 12.0)),
                                "tg": float(tg),
                                "sup": float(sup),
                                "source": "daily_cache",
                            })
                        except Exception:
                            continue
    except Exception:
        pass

    try:
        df_bets, _ = load_bets()
        if not df_bets.empty:
            for row in df_bets.itertuples(index=False):
                mu_val = getattr(row, "model_exp_corners", None)
                if pd.isna(mu_val):
                    continue
                key = (str(row.league), str(row.match_date)[:10])
                rec = {
                    "home": str(row.home_team),
                    "away": str(row.away_team),
                    "mu": float(mu_val),
                    "kappa": None,
                    "source": "corner_bets_log",
                }
                if pd.notna(getattr(row, "tg", None)):
                    rec["tg"] = float(row.tg)
                if pd.notna(getattr(row, "sup", None)):
                    rec["sup"] = float(row.sup)
                if pd.notna(getattr(row, "line", None)):
                    rec["corner_line"] = float(row.line)
                idx.setdefault(key, []).append(rec)
    except Exception:
        pass

    return idx


def _lookup_anchor(
    anchor_idx: dict,
    league: str,
    match_date_utc: str,
    home: str,
    away: str,
    fallback_idx: dict | None = None,
) -> dict:
    dt = pd.to_datetime(match_date_utc, errors="coerce")
    if pd.isna(dt):
        return {}
    for src_idx in (anchor_idx, fallback_idx or {}):
        if not src_idx:
            continue
        for offset in (0, -1, 1):
            d_str = (dt + pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
            for cand in src_idx.get((league, d_str), []):
                if _espn_team_matches(cand["home"], home) and _espn_team_matches(cand["away"], away):
                    out = {
                        "pre_match_mu": round(cand["mu"], 3),
                        "anchor_source": cand.get("source", "eval_walk_forward"),
                    }
                    if cand.get("mu_home") is not None:
                        out["pre_match_mu_home"] = round(cand["mu_home"], 3)
                    if cand.get("mu_away") is not None:
                        out["pre_match_mu_away"] = round(cand["mu_away"], 3)
                    if cand.get("kappa") is not None:
                        out["pre_match_kappa"] = round(cand["kappa"], 2)
                    if cand.get("kappa_team") is not None:
                        out["pre_match_kappa_team"] = round(cand["kappa_team"], 2)
                    if cand.get("sup") is not None:
                        out["pre_match_sup"] = round(cand["sup"], 3)
                    if cand.get("tg") is not None:
                        out["pre_match_pinnacle_tg"] = round(cand["tg"], 3)
                    if cand.get("corner_line") is not None:
                        out["pre_match_corner_line"] = round(cand["corner_line"], 2)
                    return out
    return {}


def main() -> int:
    url, key = _get_supabase_creds()
    if not url or not key:
        print("[ERROR] Missing SUPABASE_URL / SUPABASE_KEY.")
        return 1

    days_back = _env_int("BACKFILL_DAYS_BACK", 3)
    max_matches = _env_int("MAX_MATCHES_PER_RUN", 120)
    auto_target = _env_int("AUTO_BACKFILL_TARGET", 350)
    auto_days = _env_int("AUTO_BACKFILL_DAYS", 150)
    sleep_sec = float(os.environ.get("ESPN_SLEEP_SEC", "0.30") or "0.30")
    refresh_eval_anchors = os.environ.get("REFRESH_EVAL_ANCHORS", "false").strip().lower() in ("1", "true", "yes", "on")

    leagues_env = os.environ.get("HT_LEAGUES", "Bundesliga,La Liga,Serie A,EPL").strip()
    target_leagues = [x.strip() for x in leagues_env.split(",") if x.strip() in LEAGUE_CONFIG]

    df_existing, load_err = load_ht_ft_stats(limit=5000)
    if load_err:
        print(
            f"[ERROR] Could not read `match_ht_ft_stats`: {load_err}\n"
            "Run `match_ht_ft_stats_schema.sql` in Supabase SQL Editor first.",
            file=sys.stderr,
        )
        return 1

    available_cols = set(df_existing.columns.tolist()) if not df_existing.empty else None
    synced_keys = get_synced_ft_match_keys(df_existing)
    all_existing_keys = set(df_existing["match_key"].astype(str).tolist()) if (not df_existing.empty and "match_key" in df_existing.columns) else set()
    existing_verified = (
        int(df_existing["split_verified"].fillna(False).astype(bool).sum())
        if (not df_existing.empty and "split_verified" in df_existing.columns)
        else 0
    )

    if auto_target > 0 and existing_verified < auto_target:
        days_back = max(days_back, auto_days)
        max_matches = max(max_matches, 250)
        print(
            f"[AUTO-BACKFILL] Verified rows ({existing_verified}) < target ({auto_target}) -> "
            f"auto-expanding scan to days_back={days_back}, max_matches={max_matches}."
        )

    print(
        f"[HT-FT SYNC] Leagues={target_leagues} | days_back={days_back} | "
        f"max_matches={max_matches} | sleep={sleep_sec}s | refresh_eval_anchors={refresh_eval_anchors} | "
        f"existing={len(all_existing_keys)} (verified={existing_verified}/{auto_target})"
    )

    # Build point-in-time walk-forward anchor lookup from football-data.co.uk + same-day cache fallback
    raw_fn = getattr(fetch_all_football_data, "__wrapped__", fetch_all_football_data)
    train_fn = getattr(train_polyu_bundle, "__wrapped__", train_polyu_bundle)
    raw_df, _ = raw_fn()
    bundle = None
    team_stats = {}
    anchor_idx = {}
    if not raw_df.empty:
        bundle = train_fn(raw_df, len(raw_df), str(raw_df["Date"].max()))
        team_stats = bundle["team_stats"]
        anchor_idx = _build_eval_anchor_index(bundle["eval_predictions"])
        print(f"[HT-FT SYNC] Walk-forward anchor index ready ({len(bundle['eval_predictions'])} historical rows).")
    fallback_idx = _build_fallback_anchor_index(bundle)

    # Self-heal existing rows whose `pre_match_mu`, `pre_match_mu_home/away`, or `pre_match_sup` was empty,
    # AND optionally refresh historical `eval_walk_forward` anchors after a model upgrade (never overwriting
    # live `daily_cache` or manually logged HKJC rows).
    has_team_anchor_cols = bool(available_cols and {"pre_match_mu_home", "pre_match_mu_away"}.issubset(available_cols))
    if not df_existing.empty and "match_key" in df_existing.columns:
        patches = []
        for row in df_existing.itertuples(index=False):
            mu_missing = pd.isna(getattr(row, "pre_match_mu", None))
            sup_missing = pd.isna(getattr(row, "pre_match_sup", None))
            tm_mu_missing = has_team_anchor_cols and (
                pd.isna(getattr(row, "pre_match_mu_home", None))
                or pd.isna(getattr(row, "pre_match_mu_away", None))
            )
            anc_src = str(getattr(row, "anchor_source", "") or "").strip()
            hkjc_flag = bool(getattr(row, "hkjc_logged", False)) if pd.notna(getattr(row, "hkjc_logged", False)) else False
            # Also refresh total mu/kappa whenever backfilling new HC+AC team anchors on eval_walk_forward rows
            can_refresh = (refresh_eval_anchors or tm_mu_missing) and (anc_src == "eval_walk_forward") and (not hkjc_flag)

            if not (mu_missing or sup_missing or tm_mu_missing or can_refresh):
                continue
            anc = _lookup_anchor(
                anchor_idx,
                str(getattr(row, "league", "")),
                str(getattr(row, "match_date_utc", "")),
                str(getattr(row, "home_team", "")),
                str(getattr(row, "away_team", "")),
                fallback_idx=None if can_refresh else fallback_idx,
            )
            if not anc:
                continue
            patch_rec = {"match_key": str(row.match_key)}
            if can_refresh:
                for col_k, val_k in anc.items():
                    old_v = getattr(row, col_k, None)
                    if val_k is not None and (pd.isna(old_v) or old_v != val_k):
                        patch_rec[col_k] = val_k
            else:
                for col_k, val_k in anc.items():
                    if col_k == "anchor_source":
                        if mu_missing:
                            patch_rec[col_k] = val_k
                    elif pd.isna(getattr(row, col_k, None)):
                        patch_rec[col_k] = val_k
            if len(patch_rec) > 1:
                patches.append(patch_rec)
        if patches:
            p_cnt, p_msg = patch_ht_ft_anchors(patches, available_cols=available_cols)
            print(f"[ANCHOR HEAL] {p_msg} (patched={p_cnt}/{len(patches)})")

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

                anchor = _lookup_anchor(
                    anchor_idx, lg, rec["match_date_utc"], rec["home_team"], rec["away_team"],
                    fallback_idx=fallback_idx,
                )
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
        cnt, msg = upsert_ht_ft_stats_from_sync(
            records, existing_keys=all_existing_keys, available_cols=available_cols
        )
        print(f"[UPSERT] {msg} (count={cnt})")
        if cnt == 0:
            return 1
    else:
        print("[UPSERT] Nothing new to upsert.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
