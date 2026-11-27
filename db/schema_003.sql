-- Migration 003 (2026-11-26): long-range forecast, forecast evaluation, manual 2GIS checks,
-- road closures. Idempotent; applied by scripts/v2/migrate_003_long.py (and by the db
-- container on a fresh volume, see docker-compose.yml).

-- 3-week hourly forecast, one row per (run, unit); score[k] = 100 * score for hour start_ts + (k-1) h.
-- Arrays keep ~100k units x 504 hours in ~100 MB per daily run, so every run is kept.
CREATE TABLE IF NOT EXISTS forecast_long (
    made_on  date        NOT NULL,          -- Almaty date of the run
    edge_id  integer     NOT NULL,
    dir      smallint    NOT NULL,
    score    smallint[]  NOT NULL,
    PRIMARY KEY (made_on, edge_id, dir)
);

CREATE TABLE IF NOT EXISTS forecast_long_run (
    made_on      date PRIMARY KEY,
    made_at      timestamptz NOT NULL,       -- last observed slot used
    start_ts     timestamptz NOT NULL,       -- first forecast hour (UTC)
    hours        smallint    NOT NULL,
    units        integer     NOT NULL,
    history_from timestamptz,
    method       text,
    seconds      real
);

-- daily accuracy of stored forecasts against what Yandex showed later (sample of units:
-- edge_id % 10 = 0). kind 'long': lead = days between run and target day;
-- kind 'short': lead = horizon in 30-min slots, made_on = target day.
-- *_base = yardstick: long -> "same hour a week before", short -> "as at forecast time".
CREATE TABLE IF NOT EXISTS forecast_eval (
    kind        text     NOT NULL,
    made_on     date     NOT NULL,
    target_date date     NOT NULL,
    lead        smallint NOT NULL,
    n           integer  NOT NULL,
    mae         real, bias real, mae_base real, n_base integer,
    tp integer, fp integer, fn integer, tp_base integer, fp_base integer, fn_base integer,
    computed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (kind, made_on, target_date, lead)
);

-- manual comparison with 2GIS: what the person saw in 2GIS for a street at a time
CREATE TABLE IF NOT EXISTS manual_check (
    id         serial PRIMARY KEY,
    street     text        NOT NULL,
    at         timestamptz NOT NULL,         -- moment the 2GIS map showed (rounded to the hour)
    gis_level  smallint    NOT NULL,         -- 0 none, 1 green, 2 yellow, 3 orange, 4 red, 5 dark red
    note       text,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- road closures from open sources (official Telegram channel of the city mobility office, news)
CREATE TABLE IF NOT EXISTS closure_post (
    source     text        NOT NULL,
    post_id    text        NOT NULL,
    posted_at  timestamptz,
    url        text,
    body       text        NOT NULL,
    fetched_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (source, post_id)
);

CREATE TABLE IF NOT EXISTS road_closure (
    id          serial PRIMARY KEY,
    source      text     NOT NULL,
    post_id     text     NOT NULL,
    seq         smallint NOT NULL,           -- n-th closure parsed from the post
    street      text     NOT NULL,           -- road_edge.name
    from_street text,
    to_street   text,
    edge_ids    integer[] NOT NULL,
    starts_on   date,
    ends_on     date,                        -- inclusive; NULL = unknown
    time_from   time,                        -- daily window (e.g. nights 23:00-06:00); NULL = all day
    time_to     time,
    kind        text     NOT NULL,           -- full | partial (lanes, reversible)
    confidence  real     NOT NULL,
    status      text     NOT NULL DEFAULT 'auto',   -- auto | confirmed | rejected
    snippet     text,
    UNIQUE (source, post_id, seq)
);
