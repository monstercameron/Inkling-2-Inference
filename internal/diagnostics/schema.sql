CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_ms INTEGER NOT NULL,
    level TEXT NOT NULL CHECK(level IN ('DEBUG','INFO','WARNING','ERROR')),
    component TEXT NOT NULL,
    event TEXT NOT NULL,
    message TEXT NOT NULL,
    request_id TEXT,
    recovery_id TEXT,
    method TEXT,
    route TEXT,
    status INTEGER,
    duration_ms REAL,
    error_type TEXT,
    source TEXT,
    line INTEGER,
    function TEXT,
    frames TEXT,
    hint TEXT,
    pid INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS events_time ON events(timestamp_ms, id);
CREATE INDEX IF NOT EXISTS events_level ON events(level, timestamp_ms);
CREATE INDEX IF NOT EXISTS events_component ON events(component, event, timestamp_ms);
CREATE INDEX IF NOT EXISTS events_request ON events(request_id) WHERE request_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS events_recovery ON events(recovery_id) WHERE recovery_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS events_route ON events(route, status, timestamp_ms);
CREATE TRIGGER IF NOT EXISTS prune_events AFTER INSERT ON events WHEN NEW.id % 256 = 0
BEGIN
    DELETE FROM events WHERE id <= NEW.id - 50000;
END;
CREATE TABLE IF NOT EXISTS managers (
    port INTEGER PRIMARY KEY,
    instance TEXT NOT NULL,
    heartbeat_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS recoveries (
    id TEXT PRIMARY KEY,
    instance TEXT NOT NULL,
    port INTEGER NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('restart','restart_and_load')),
    status TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed')),
    requested_ms INTEGER NOT NULL,
    finished_ms INTEGER,
    old_pid INTEGER,
    new_pid INTEGER,
    detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS recoveries_time ON recoveries(port, requested_ms);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_recovery ON recoveries(instance)
    WHERE status IN ('queued','running');

