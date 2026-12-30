-- Run once in Supabase SQL Editor to enable Phase 2 HT/FT & Live HKJC Tracking.
-- Uses match_key as PRIMARY KEY so GitHub Actions (FT stats) and Tab 5 (live HKJC odds)
-- merge safely on the same row without creating duplicates or overwriting each other.

CREATE TABLE IF NOT EXISTS match_ht_ft_stats (
    -- Identity & Pre-Match Point-in-Time Anchor
    match_key TEXT PRIMARY KEY,
    espn_event_id TEXT,
    league TEXT NOT NULL,
    match_date_utc TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    pre_match_mu DOUBLE PRECISION,
    pre_match_mu_home DOUBLE PRECISION,
    pre_match_mu_away DOUBLE PRECISION,
    pre_match_sup DOUBLE PRECISION,
    pre_match_kappa DOUBLE PRECISION,
    pre_match_kappa_team DOUBLE PRECISION,
    pre_match_pinnacle_tg DOUBLE PRECISION,
    pre_match_corner_line DOUBLE PRECISION,
    anchor_source TEXT,

    -- Timing & Match State
    match_period TEXT,
    first_goal_minute INT,
    first_goal_team TEXT,
    first_red_card_minute INT,
    first_red_card_team TEXT,

    -- Half-Time (1H) Stats
    ht_home_goals INT,
    ht_away_goals INT,
    ht_home_corners INT,
    ht_away_corners INT,
    ht_home_red INT,
    ht_away_red INT,
    ht_shots_h INT,
    ht_shots_a INT,
    ht_sot_h INT,
    ht_sot_a INT,
    ht_blocked_h INT,
    ht_blocked_a INT,
    ht_saves_h INT,
    ht_saves_a INT,

    -- Full-Time (FT) Outcomes & 2H Targets
    ft_home_goals INT,
    ft_away_goals INT,
    ft_home_corners INT,
    ft_away_corners INT,
    second_half_corners INT,
    sh_home_corners INT,
    sh_away_corners INT,
    ft_home_red INT,
    ft_away_red INT,
    ft_shots_h INT,
    ft_shots_a INT,
    ft_sot_h INT,
    ft_sot_a INT,
    ft_blocked_h INT,
    ft_blocked_a INT,
    ft_saves_h INT,
    ft_saves_a INT,
    ft_crosses_h INT,
    ft_crosses_a INT,
    split_verified BOOLEAN DEFAULT FALSE,

    -- Real Live HKJC Odds (Written by Tab 5 Only — Never Overwritten by Nightly Sync)
    snapshot_period TEXT,
    snapshot_minute INT,
    ht_hkjc_line DOUBLE PRECISION,
    ht_hkjc_over DOUBLE PRECISION,
    ht_hkjc_under DOUBLE PRECISION,
    ht_home_corner_line DOUBLE PRECISION,
    ht_home_over DOUBLE PRECISION,
    ht_home_under DOUBLE PRECISION,
    ht_away_corner_line DOUBLE PRECISION,
    ht_away_over DOUBLE PRECISION,
    ht_away_under DOUBLE PRECISION,
    live_notes TEXT,

    -- Sync Flags & Timestamps
    ft_stats_synced BOOLEAN NOT NULL DEFAULT FALSE,
    hkjc_logged BOOLEAN NOT NULL DEFAULT FALSE,
    logged_at_utc TEXT,
    updated_at_utc TEXT
);

CREATE INDEX IF NOT EXISTS idx_match_ht_ft_league_date
    ON match_ht_ft_stats (league, match_date_utc DESC);

-- Required when accessing via Supabase anon/publishable key (PostgREST role permissions)
GRANT SELECT, INSERT, UPDATE ON public.match_ht_ft_stats TO anon, authenticated;

