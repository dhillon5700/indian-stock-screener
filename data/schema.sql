CREATE TABLE IF NOT EXISTS cache (
    key        TEXT    PRIMARY KEY,
    data       BLOB    NOT NULL,
    fetched_at REAL    NOT NULL,
    ttl_hours  REAL    NOT NULL DEFAULT 24
);
CREATE INDEX IF NOT EXISTS idx_fetched_at ON cache (fetched_at);
