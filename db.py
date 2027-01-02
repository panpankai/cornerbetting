from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
import requests
import streamlit as st

TABLE_NAME = "corner_bets"

BET_COLUMNS = [
    "id",
    "created_at",
    "bet_source",
    "match_key",
    "match_date",
    "kickoff_hkt",
    "league",
    "home_team",
    "away_team",
    "bet_side",
    "line",
    "odds",
    "model_exp_corners",
    "model_prob",
    "model_ev_pct",
    "tg",
    "sup",
    "confidence_tier",
    "kelly_pct",
    "flat_stake",
    "conf_stake",
    "status",
    "flat_pnl",
    "conf_pnl",
    "actual_home_corners",
    "actual_away_corners",
    "actual_total_corners",
    "ht_score",
    "ft_score",
    "ht_no_goal",
    "ft_no_goal",
    "any_team_no_goal",
    "home_shots",
    "away_shots",
    "home_sot",
    "away_sot",
    "home_red",
    "away_red",
    "home_wing_lr",
    "away_wing_lr",
    "home_dangerous_attacks",
    "away_dangerous_attacks",
    "notes",
]


def _get_supabase_creds():
    url = ""
    key = ""
    try:
        url = str(st.secrets.get("SUPABASE_URL", "")).strip().rstrip("/")
        key = str(st.secrets.get("SUPABASE_KEY", "")).strip()
    except Exception:
        pass
    if not url:
        url = str(os.environ.get("SUPABASE_URL", "")).strip().rstrip("/")
    if not key:
        key = str(os.environ.get("SUPABASE_KEY", "")).strip()
    if url and key and "your_project_ref" not in url.lower():
        return url, key
    return None, None


def _headers(key: str, prefer: str = "return=representation") -> dict:
    """
    Send API key in 'apikey' header.
    Only attach 'Authorization: Bearer' for legacy JWT keys (eyJ...);
    new sb_publishable_ / sb_secret_ keys are not JWTs.
    """
    hdrs = {
        "apikey": key,
        "Content-Type": "application/json",
        "Prefer": prefer,
    }
    if key.startswith("eyJ"):
        hdrs["Authorization"] = f"Bearer {key}"
    return hdrs


@st.cache_data(ttl=20, show_spinner=False)
def _ping_supabase(url: str, key: str) -> tuple[bool, str]:
    try:
        resp = requests.get(
            f"{url}/rest/v1/{TABLE_NAME}",
            headers=_headers(key),
            params={"select": "id", "limit": "1"},
            timeout=10,
        )
        if resp.status_code == 200:
            return True, "Supabase Connected"
        return False, f"HTTP {resp.status_code}: {resp.text[:140]}"
    except Exception as e:
        return False, f"Connection failed: {type(e).__name__}"


def check_cloud_connection() -> tuple[bool, str]:
    url, key = _get_supabase_creds()
    if not url or not key:
        return False, "Missing or placeholder SUPABASE_URL / SUPABASE_KEY in Secrets"
    return _ping_supabase(url, key)


def _clean_value(v):
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        if math.isnan(v) or math.isinf(v):
            return None
        return float(v)
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    return v


def _clean_record(rec: dict, drop_id: bool = False) -> dict:
    cleaned = {}
    for k, v in rec.items():
        if drop_id and k in ("id", "created_at"):
            continue
        if k in BET_COLUMNS:
            cleaned[k] = _clean_value(v)
    return cleaned


def _ensure_local_store():
    if "local_bets" not in st.session_state:
        st.session_state["local_bets"] = []
    if "local_next_id" not in st.session_state:
        st.session_state["local_next_id"] = 1


def make_match_key(league: str, match_date: str, home_team: str, away_team: str) -> str:
    """Deterministic fixture key used for auto-bet idempotency."""
    def _clean_part(val) -> str:
        return str(val or "").strip()

    return f"{_clean_part(league)}|{_clean_part(match_date)}|{_clean_part(home_team)}|{_clean_part(away_team)}"


def _normalize_bets_df(df: pd.DataFrame) -> pd.DataFrame:
    for col in BET_COLUMNS:
        if col not in df.columns:
            df[col] = None
    out = df[BET_COLUMNS].copy()
    if not out.empty:
        out["bet_source"] = (
            out["bet_source"]
            .where(out["bet_source"].notna() & (out["bet_source"].astype(str).str.strip() != ""), "manual_hkjc")
            .astype(str)
        )
    return out


def get_logged_auto_match_keys(existing_df: pd.DataFrame) -> set[str]:
    """Return deterministic match keys already logged in the Auto Model Book."""
    if existing_df.empty:
        return set()
    auto_df = existing_df[existing_df["bet_source"].fillna("manual_hkjc").astype(str) == "auto_pinnacle"]
    keys = set()
    for _, row in auto_df.iterrows():
        mk = row.get("match_key")
        if pd.notna(mk) and str(mk).strip():
            keys.add(str(mk).strip())
        else:
            keys.add(
                make_match_key(
                    row.get("league", ""),
                    row.get("match_date", ""),
                    row.get("home_team", ""),
                    row.get("away_team", ""),
                )
            )
    return keys


def load_bets() -> tuple[pd.DataFrame, str | None]:
    """Load all bets from Supabase, or fallback to local session state. Returns (df, error_msg)."""
    url, key = _get_supabase_creds()
    if url and key:
        try:
            resp = requests.get(
                f"{url}/rest/v1/{TABLE_NAME}",
                headers=_headers(key),
                params={"select": "*", "order": "match_date.desc,id.desc"},
                timeout=15,
            )
            if resp.status_code == 200:
                rows = resp.json()
                df = pd.DataFrame(rows)
                return _normalize_bets_df(df), None
            err = f"Supabase read error ({resp.status_code}): {resp.text[:220]}"
        except Exception as e:
            err = f"Supabase connection issue (showing local session): {e}"
    else:
        err = None

    _ensure_local_store()
    df = pd.DataFrame(st.session_state["local_bets"])
    return _normalize_bets_df(df), err


def bet_exists(existing_df: pd.DataFrame, record: dict) -> bool:
    """
    Prevent duplicate bets within the same book (bet_source).
    - auto_pinnacle: blocked if match_key already exists (matches DB partial unique index).
    - manual_hkjc: blocked if exact same (match_date, home_team, away_team, bet_side, line) exists.
    """
    if existing_df.empty:
        return False

    src = str(record.get("bet_source") or "manual_hkjc").strip()
    scoped = existing_df[existing_df["bet_source"].fillna("manual_hkjc").astype(str) == src]
    if scoped.empty:
        return False

    if src == "auto_pinnacle":
        mk = str(record.get("match_key") or "").strip()
        if not mk:
            mk = make_match_key(
                record.get("league", ""),
                record.get("match_date", ""),
                record.get("home_team", ""),
                record.get("away_team", ""),
            )
        return mk in get_logged_auto_match_keys(scoped)

    m = (
        (scoped["match_date"].astype(str) == str(record.get("match_date", "")))
        & (scoped["home_team"].astype(str) == str(record.get("home_team", "")))
        & (scoped["away_team"].astype(str) == str(record.get("away_team", "")))
        & (scoped["bet_side"].astype(str) == str(record.get("bet_side", "")))
        & (pd.to_numeric(scoped["line"], errors="coerce") == float(record.get("line", 0)))
    )
    return bool(m.any())


def insert_bets(records: list[dict]) -> tuple[int, str]:
    """Insert one or more bet records, enforcing auto_pinnacle match_key uniqueness."""
    if not records:
        return 0, "No bets to record."

    cleaned_rows = []
    for r in records:
        row = _clean_record(r, drop_id=True)
        src = str(row.get("bet_source") or "manual_hkjc").strip() or "manual_hkjc"
        row["bet_source"] = src
        if not row.get("match_key"):
            row["match_key"] = make_match_key(
                row.get("league", ""),
                row.get("match_date", ""),
                row.get("home_team", ""),
                row.get("away_team", ""),
            )
        cleaned_rows.append(row)

    url, key = _get_supabase_creds()

    if url and key:
        auto_rows = [r for r in cleaned_rows if r["bet_source"] == "auto_pinnacle"]
        manual_rows = [r for r in cleaned_rows if r["bet_source"] != "auto_pinnacle"]
        inserted = 0
        skipped_dupes = 0
        errors = []

        if manual_rows:
            try:
                resp = requests.post(
                    f"{url}/rest/v1/{TABLE_NAME}",
                    headers=_headers(key),
                    json=manual_rows,
                    timeout=15,
                )
                if resp.status_code in (200, 201):
                    inserted += len(manual_rows)
                else:
                    errors.append(f"manual insert failed ({resp.status_code}): {resp.text[:180]}")
            except Exception as e:
                errors.append(f"manual insert error: {e}")

        # PostgREST cannot target a partial unique index with on_conflict, so insert auto rows individually
        # and treat HTTP 409 / PG 23505 as a safe idempotent skip.
        for row in auto_rows:
            try:
                resp = requests.post(
                    f"{url}/rest/v1/{TABLE_NAME}",
                    headers=_headers(key),
                    json=row,
                    timeout=15,
                )
                if resp.status_code in (200, 201):
                    inserted += 1
                elif resp.status_code == 409 or "23505" in resp.text:
                    skipped_dupes += 1
                else:
                    errors.append(f"auto insert failed ({resp.status_code}): {resp.text[:180]}")
            except Exception as e:
                errors.append(f"auto insert error: {e}")

        parts = []
        if inserted > 0:
            parts.append(f"Saved {inserted} bet(s) to Supabase Cloud DB.")
        if skipped_dupes > 0:
            parts.append(f"Blocked {skipped_dupes} duplicate auto bet(s) via DB lock.")
        if errors:
            parts.append(" | ".join(errors))
        return inserted, " ".join(parts) if parts else "No bets inserted."

    _ensure_local_store()
    existing_auto_keys = {
        str(x.get("match_key") or "").strip()
        for x in st.session_state["local_bets"]
        if str(x.get("bet_source") or "manual_hkjc") == "auto_pinnacle"
    }
    inserted = 0
    skipped_dupes = 0
    for r in cleaned_rows:
        if r["bet_source"] == "auto_pinnacle" and r["match_key"] in existing_auto_keys:
            skipped_dupes += 1
            continue
        r["id"] = st.session_state["local_next_id"]
        st.session_state["local_next_id"] += 1
        r["created_at"] = pd.Timestamp.utcnow().isoformat()
        st.session_state["local_bets"].insert(0, r)
        if r["bet_source"] == "auto_pinnacle":
            existing_auto_keys.add(r["match_key"])
        inserted += 1

    msg = f"Saved {inserted} bet(s) to local session."
    if skipped_dupes > 0:
        msg += f" Blocked {skipped_dupes} duplicate auto bet(s)."
    return inserted, msg


def update_bet(bet_id: int, updates: dict) -> tuple[bool, str]:
    """Update a single bet row by ID."""
    cleaned = _clean_record(updates, drop_id=True)
    if not cleaned:
        return True, "No changes."

    url, key = _get_supabase_creds()
    if url and key:
        try:
            resp = requests.patch(
                f"{url}/rest/v1/{TABLE_NAME}",
                headers=_headers(key),
                params={"id": f"eq.{int(bet_id)}"},
                json=cleaned,
                timeout=15,
            )
            if resp.status_code in (200, 204):
                return True, "Updated in Supabase."
            return False, f"Supabase update failed ({resp.status_code}): {resp.text[:220]}"
        except Exception as e:
            return False, f"Supabase update error: {e}"

    _ensure_local_store()
    for row in st.session_state["local_bets"]:
        if int(row["id"]) == int(bet_id):
            row.update(cleaned)
            return True, "Updated locally."
    return False, "Bet ID not found."


def delete_bet(bet_id: int) -> tuple[bool, str]:
    """Delete a single bet row by ID."""
    return delete_bets_batch([int(bet_id)])


def delete_bets_batch(bet_ids: list[int]) -> tuple[bool, str]:
    """Delete one or more bet rows by ID in a single request."""
    clean_ids = sorted({int(x) for x in bet_ids if x is not None})
    if not clean_ids:
        return False, "No bets selected to delete."

    url, key = _get_supabase_creds()
    if url and key:
        try:
            in_list = ",".join(str(i) for i in clean_ids)
            resp = requests.delete(
                f"{url}/rest/v1/{TABLE_NAME}",
                headers=_headers(key),
                params={"id": f"in.({in_list})"},
                timeout=15,
            )
            if resp.status_code in (200, 204):
                return True, f"Deleted {len(clean_ids)} bet(s) from Supabase."
            return False, f"Supabase delete failed ({resp.status_code}): {resp.text[:220]}"
        except Exception as e:
            return False, f"Supabase delete error: {e}"

    _ensure_local_store()
    id_set = set(clean_ids)
    st.session_state["local_bets"] = [
        r for r in st.session_state["local_bets"] if int(r["id"]) not in id_set
    ]
    return True, f"Deleted {len(clean_ids)} bet(s) locally."

CACHE_TABLE = "fixture_scan_cache"


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return _clean_value(obj)


def save_scan_snapshot(scanned_at_hkt: str, payload: dict | list, credits_remaining: int | None = None) -> tuple[bool, str]:
    """Upsert the latest daily scan snapshot so app.py can load it with 0 API calls."""
    url, key = _get_supabase_creds()
    if not url or not key:
        return False, "Missing Supabase credentials."

    if isinstance(payload, dict):
        fx_map = payload.get("fixtures_by_league") or {}
        n_fx = sum(len(v) for v in fx_map.values() if isinstance(v, list))
        n_lg = len(fx_map)
        n_sc = len(payload.get("corner_scans") or [])
        summary_txt = f"{n_fx} fixtures across {n_lg} league(s), {n_sc} corner scan(s)"
    else:
        summary_txt = f"{len(payload)} corner scan(s)"

    body = {
        "id": "latest",
        "scanned_at_hkt": str(scanned_at_hkt),
        "credits_remaining": int(credits_remaining) if credits_remaining is not None else None,
        "payload": _sanitize_json(payload),
    }
    try:
        resp = requests.post(
            f"{url}/rest/v1/{CACHE_TABLE}",
            headers=_headers(key, prefer="resolution=merge-duplicates,return=representation"),
            params={"on_conflict": "id"},
            json=body,
            timeout=15,
        )
        if resp.status_code in (200, 201):
            return True, f"Saved daily scan snapshot ({summary_txt}) to Supabase."
        return False, f"Snapshot save failed ({resp.status_code}): {resp.text[:220]}"
    except Exception as e:
        return False, f"Snapshot save error: {e}"


def load_scan_snapshot() -> tuple[dict | None, str | None]:
    """Load the latest pre-scanned fixture snapshot from Supabase (0 Odds API credits)."""
    url, key = _get_supabase_creds()
    if not url or not key:
        return None, "Missing Supabase credentials."

    try:
        resp = requests.get(
            f"{url}/rest/v1/{CACHE_TABLE}",
            headers=_headers(key),
            params={"id": "eq.latest", "select": "scanned_at_hkt,credits_remaining,payload"},
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data:
                return data[0], None
            return None, None
        return None, f"Snapshot read error ({resp.status_code}): {resp.text[:220]}"
    except Exception as e:
        return None, f"Snapshot read error: {e}"


def load_hkjc_prematch_cache() -> dict:
    """Load persisted pre-match HKJC CHL odds map ({match_key: {line, over, under, ...}}) from Supabase."""
    url, key = _get_supabase_creds()
    if not url or not key:
        return {}
    try:
        resp = requests.get(
            f"{url}/rest/v1/{CACHE_TABLE}",
            headers=_headers(key),
            params={"id": "eq.hkjc_prematch", "select": "payload"},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data and isinstance(data[0].get("payload"), dict):
                return data[0]["payload"]
    except Exception:
        pass
    return {}


def save_hkjc_prematch_cache(odds_map: dict, updated_at_hkt: str) -> tuple[bool, str]:
    """Persist frozen pre-match HKJC CHL odds into fixture_scan_cache (id='hkjc_prematch') so they survive kickoff."""
    url, key = _get_supabase_creds()
    if not url or not key:
        return False, "Missing Supabase credentials."
    # Prune entries older than 7 days to keep JSON compact
    cutoff_str = (pd.Timestamp.utcnow() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    pruned = {}
    for mk, rec in (odds_map or {}).items():
        if not isinstance(rec, dict):
            continue
        md = str(rec.get("match_date") or "")
        if md and md < cutoff_str:
            continue
        pruned[str(mk)] = rec

    body = {
        "id": "hkjc_prematch",
        "scanned_at_hkt": str(updated_at_hkt),
        "credits_remaining": None,
        "payload": _sanitize_json(pruned),
    }
    try:
        resp = requests.post(
            f"{url}/rest/v1/{CACHE_TABLE}",
            headers=_headers(key, prefer="resolution=merge-duplicates,return=representation"),
            params={"on_conflict": "id"},
            json=body,
            timeout=10,
        )
        if resp.status_code in (200, 201):
            return True, f"Saved {len(pruned)} pre-match HKJC snapshot(s)."
        return False, f"HKJC cache save failed ({resp.status_code}): {resp.text[:180]}"
    except Exception as e:
        return False, f"HKJC cache save error: {e}"


def load_hkjc_ht_poller_status() -> dict | None:
    """Load the latest automated HKJC Half-Time watcher heartbeat from fixture_scan_cache."""
    url, key = _get_supabase_creds()
    if not url or not key:
        return None
    try:
        resp = requests.get(
            f"{url}/rest/v1/{CACHE_TABLE}",
            headers=_headers(key),
            params={"id": "eq.hkjc_ht_poller_status", "select": "scanned_at_hkt,payload"},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data and isinstance(data[0], dict):
                return data[0]
    except Exception:
        pass
    return None
