-- Stage 3 trip features computed inside TimescaleDB with window functions.
-- Same definitions as trip_features.py (a test checks they agree).
-- Parameter: %(crash_damage)s, the damage above which a trip counts as crashed.

WITH crash AS (                       -- first reading after a crash, per trip
    SELECT trip_id, min(ts) AS crash_ts
    FROM telemetry
    WHERE damage > %(crash_damage)s
    GROUP BY trip_id
),
readings AS (                         -- drop the 2 s before a crash and everything after
    SELECT t.*,
           t.accel_long_g < -0.30      AS brake_flag,
           t.accel_long_g > 0.25       AS accel_flag,
           abs(t.accel_lat_g) > 0.40   AS corner_flag
    FROM telemetry t
    LEFT JOIN crash c USING (trip_id)
    WHERE c.crash_ts IS NULL OR t.ts < c.crash_ts - INTERVAL '2 seconds'
),
edges AS (                            -- LAG: was the previous reading flagged too?
    SELECT trip_id, ts, brake_flag, accel_flag, corner_flag,
           brake_flag  AND NOT coalesce(lag(brake_flag)  OVER w, false) AS brake_start,
           accel_flag  AND NOT coalesce(lag(accel_flag)  OVER w, false) AS accel_start,
           corner_flag AND NOT coalesce(lag(corner_flag) OVER w, false) AS corner_start
    FROM readings
    WINDOW w AS (PARTITION BY trip_id ORDER BY ts)
),
numbered AS (                         -- running count of starts = an id for each run (islands)
    SELECT *,
           sum(brake_start::int)  OVER w AS brake_run,
           sum(accel_start::int)  OVER w AS accel_run,
           sum(corner_start::int) OVER w AS corner_run
    FROM edges
    WINDOW w AS (PARTITION BY trip_id ORDER BY ts ROWS UNBOUNDED PRECEDING)
),
events AS (                           -- runs lasting at least 10 readings (0.5 s at 20 Hz)
    SELECT trip_id,
           count(*) FILTER (WHERE kind = 'brake')  AS harsh_brake_count,
           count(*) FILTER (WHERE kind = 'accel')  AS harsh_accel_count,
           count(*) FILTER (WHERE kind = 'corner') AS harsh_corner_count
    FROM (
        SELECT trip_id, 'brake' AS kind FROM numbered WHERE brake_flag
            GROUP BY trip_id, brake_run HAVING count(*) >= 10
        UNION ALL
        SELECT trip_id, 'accel' FROM numbered WHERE accel_flag
            GROUP BY trip_id, accel_run HAVING count(*) >= 10
        UNION ALL
        SELECT trip_id, 'corner' FROM numbered WHERE corner_flag
            GROUP BY trip_id, corner_run HAVING count(*) >= 10
    ) runs
    GROUP BY trip_id
),
totals AS (
    SELECT trip_id,
           min(source_trip_id)                               AS source_trip_id,
           count(*)                                          AS n_readings,
           sum(speed_mps) * 0.05 / 1000                      AS distance_km,
           percentile_cont(0.99) WITHIN GROUP (ORDER BY abs(accel_lat_g))
               FILTER (WHERE speed_mps > 0.5)                AS p99_lat_g,
           avg((rpm > 5400)::int)                            AS overrev_share,
           avg((speed_mps * 3.6 > speed_limit_kph * 1.10)::int)
               FILTER (WHERE speed_mps > 0.5)                AS speeding_share,
           avg((speed_mps <= 0.5 AND rpm > 0)::int)          AS idle_share
    FROM readings
    GROUP BY trip_id
)
SELECT t.*,
       coalesce(e.harsh_brake_count, 0)                      AS harsh_brake_count,
       coalesce(e.harsh_accel_count, 0)                      AS harsh_accel_count,
       coalesce(e.harsh_corner_count, 0)                     AS harsh_corner_count,
       coalesce(e.harsh_brake_count, 0) * 100.0 / nullif(t.distance_km, 0) AS harsh_brake_per_100km
FROM totals t
LEFT JOIN events e USING (trip_id)
ORDER BY t.trip_id;
