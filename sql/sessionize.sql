-- Sessionize events per user with an idle gap of %(gap_minutes)s minutes (gaps and islands).
-- Statements are separated by ";" + newline; sessionize.py runs them in order, in one transaction.

-- 1. event -> global session id
--    LAG gives each event its predecessor's time (per user, ties broken by id so duplicate
--    timestamps have a stable order). A gap above the threshold starts a new session; the
--    running SUM of those flags numbers sessions per user; DENSE_RANK over (user, number)
--    turns that into one global session_id.
INSERT INTO event_sessions (event_id, session_id)
WITH flagged AS (
    SELECT id, user_id, ts,
           CASE WHEN LAG(ts) OVER w IS NULL
                  OR ts - LAG(ts) OVER w > make_interval(mins => %(gap_minutes)s)
                THEN 1 ELSE 0 END AS is_new
    FROM events
    WINDOW w AS (PARTITION BY user_id ORDER BY ts, id)
), numbered AS (
    SELECT id, user_id,
           SUM(is_new) OVER (PARTITION BY user_id ORDER BY ts, id) AS user_session
    FROM flagged
)
SELECT id, DENSE_RANK() OVER (ORDER BY user_id, user_session)
FROM numbered;

-- 2. one row per session; the sequence is app:action only (targets hold ids/PII, never embedded)
INSERT INTO sessions (session_id, user_id, started_at, ended_at, n_events, sequence)
SELECT s.session_id, min(e.user_id), min(e.ts), max(e.ts), count(*),
       string_agg(lower(e.app) || ':' || lower(e.action), ' > ' ORDER BY e.ts, e.id)
FROM event_sessions s
JOIN events e ON e.id = s.event_id
GROUP BY s.session_id;
