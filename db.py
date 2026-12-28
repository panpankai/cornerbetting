import math
import requests
import pandas as pd
import numpy as np
import streamlit as st

TABLE_NAME = "corner_bets"

BET_COLUMNS = [
    "id",
    "created_at",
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
    try:
        url = st.secrets.get("SUPABASE_URL", "").strip().rstrip("/")
        key = st.secrets.get("SUPABASE_KEY", "").strip()
        if url and key:
            return url, key
    except Exception:
        pass
    return None, None


def is_cloud_connected() -> bool:
    url, key = _get_supabase_creds()
    return bool(url and key)


def _headers(key: str, prefer: str = "return=representation") -> dict:
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Prefer": prefer,
    }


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


def load_bets() -> pd.DataFrame:
    """Load all bets from Supabase, or fallback to local session state."""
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
                for col in BET_COLUMNS:
                    if col not in df.columns:
                        df[col] = None
                return df[BET_COLUMNS]
            st.warning(f"Supabase read error ({resp.status_code}): {resp.text[:160]}")
        except Exception as e:
            st.warning(f"Supabase connection issue (using local view): {e}")

    _ensure_local_store()
    df = pd.DataFrame(st.session_state["local_bets"])
    for col in BET_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[BET_COLUMNS]


def bet_exists(existing_df: pd.DataFrame, record: dict) -> bool:
    """Prevent duplicate bets on the exact same match, side, and line."""
    if existing_df.empty:
        return False
    m = (
        (existing_df["match_date"].astype(str) == str(record.get("match_date", "")))
        & (existing_df["home_team"].astype(str) == str(record.get("home_team", "")))
        & (existing_df["away_team"].astype(str) == str(record.get("away_team", "")))
        & (existing_df["bet_side"].astype(str) == str(record.get("bet_side", "")))
        & (pd.to_numeric(existing_df["line"], errors="coerce") == float(record.get("line", 0)))
    )
    return bool(m.any())


def insert_bets(records: list[dict]) -> tuple[int, str]:
    """Insert one or more bet records. Returns (count_inserted, message)."""
    if not records:
        return 0, "No bets to record."

    cleaned_rows = [_clean_record(r, drop_id=True) for r in records]
    url, key = _get_supabase_creds()

    if url and key:
        try:
            resp = requests.post(
                f"{url}/rest/v1/{TABLE_NAME}",
                headers=_headers(key),
                json=cleaned_rows,
                timeout=15,
            )
            if resp.status_code in (200, 201):
                return len(cleaned_rows), f"Saved {len(cleaned_rows)} bet(s) to Supabase Cloud DB."
            return 0, f"Supabase insert failed ({resp.status_code}): {resp.text[:160]}"
        except Exception as e:
            return 0, f"Supabase insert error: {e}"

    _ensure_local_store()
    for r in cleaned_rows:
        r["id"] = st.session_state["local_next_id"]
        st.session_state["local_next_id"] += 1
        r["created_at"] = pd.Timestamp.utcnow().isoformat()
        st.session_state["local_bets"].insert(0, r)
    return len(cleaned_rows), f"Saved {len(cleaned_rows)} bet(s) to local session (add Supabase secrets for permanent cloud storage)."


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
            return False, f"Supabase update failed ({resp.status_code}): {resp.text[:160]}"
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
    url, key = _get_supabase_creds()
    if url and key:
        try:
            resp = requests.delete(
                f"{url}/rest/v1/{TABLE_NAME}",
                headers=_headers(key),
                params={"id": f"eq.{int(bet_id)}"},
                timeout=15,
            )
            if resp.status_code in (200, 204):
                return True, "Deleted from Supabase."
            return False, f"Supabase delete failed ({resp.status_code}): {resp.text[:160]}"
        except Exception as e:
            return False, f"Supabase delete error: {e}"

    _ensure_local_store()
    st.session_state["local_bets"] = [
        r for r in st.session_state["local_bets"] if int(r["id"]) != int(bet_id)
    ]
    return True, "Deleted locally."
