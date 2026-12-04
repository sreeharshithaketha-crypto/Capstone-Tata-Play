-- Part A SQL queries — run against data/tataplay.db
-- Use only successful recharges unless a task says otherwise.

-- Q1 — revenue by plan.
-- INNER JOIN recharges, subscribers and plans; per plan_name report SUM and AVG
-- of amount_inr and COUNT(DISTINCT subscriber_id), ordered by revenue.
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    AVG(r.amount_inr) AS avg_revenue,
    COUNT(DISTINCT r.subscriber_id) AS subscriber_count
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

-- Q2 — subscribers who never successfully recharged.
-- LEFT JOIN subscribers to their successful recharges and keep rows where the
-- recharge key IS NULL.
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3 — ranking within a city.
-- Total the successful recharge amount per subscriber, then in one query show
-- RANK(), DENSE_RANK() and ROW_NUMBER() side by side, each OVER (PARTITION BY
-- city ORDER BY total DESC) (break ROW_NUMBER ties by subscriber_id).
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    INNER JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_amount,
    RANK() OVER (PARTITION BY city ORDER BY total_amount DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_amount DESC) AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_amount DESC, subscriber_id) AS row_num
FROM subscriber_totals
ORDER BY city, rnk, subscriber_id;

-- Q4 — running total.
-- For subscriber TP00010 list each successful recharge with a running total,
-- SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id).
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
