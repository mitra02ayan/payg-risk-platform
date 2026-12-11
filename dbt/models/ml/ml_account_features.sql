/*
  Point-in-time feature table for the 30-day PAR30 roll model.

  Grain: one row per account per month-end snapshot (T), for accounts that look healthy
  at T (not paid off, under 30 days past due) — the book a collections team could still save.

  Leakage guard: every feature uses only payments that had been INGESTED by the end of T.
  A payment made on T but delivered 3 days late is invisible at T, exactly as it would be
  in production. Labels, by contrast, use the fully settled history.

  Label: rolls_to_par30 = 1 if the account is 30+ days past due at the next month-end.
  Null for the latest snapshot (the live scoring set; the future has not happened yet).
*/

with snapshots as (
    select f.account_id, f.month_end, f.agent_id, f.product_id, f.registration_date,
           p.price, p.deposit, p.daily_rate, p.term_days,
           c.region, c.segment
    from {{ ref('fct_account_monthly') }} f
    join {{ ref('stg_products') }}  p using (product_id)
    join {{ ref('stg_accounts') }}  a using (account_id)
    join {{ ref('stg_customers') }} c on c.customer_id = a.customer_id
),

-- payments visible at snapshot time T
known_payments as (
    select s.account_id, s.month_end, py.payment_date, py.amount, py.channel
    from snapshots s
    join {{ ref('stg_payments') }} py
      on py.account_id = s.account_id
     and py.ingested_ts < s.month_end + interval 1 day
),

gaps as (
    select *,
           date_diff('day', lag(payment_date) over (partition by account_id, month_end order by payment_date),
                     payment_date) as gap_days
    from known_payments
),

payment_features as (
    select
        account_id, month_end,
        sum(amount)                                                                as known_paid_to_date,
        sum(amount) filter (where payment_date <= month_end - 30)                  as known_paid_to_t_minus_30,
        count(*)    filter (where payment_date > month_end - 30)                   as payments_30d,
        count(*)    filter (where payment_date > month_end - 90)                   as payments_90d,
        coalesce(sum(amount) filter (where payment_date > month_end - 30), 0)      as amount_30d,
        coalesce(sum(amount) filter (where payment_date > month_end - 90), 0)      as amount_90d,
        max(payment_date)                                                          as last_payment_date,
        max(gap_days)    filter (where payment_date > month_end - 90)              as max_gap_days_90d,
        avg(gap_days)                                                              as avg_gap_days,
        avg(case when channel = 'mobile_money' then 1.0 else 0.0 end)              as mobile_money_share
    from gaps
    group by 1, 2
),

agent_history as (
    -- previous month's agent book quality (already settled, so no look-ahead)
    select agent_id,
           cast(last_day(month_end + interval 1 day) as date) as month_end,
           par30_rate      as agent_par30_rate_prev_month,
           collection_rate as agent_collection_rate_prev_month
    from {{ ref('agent_portfolio_monthly') }}
),

labels as (
    select account_id, month_end,
           lead(days_past_due) over (partition by account_id order by month_end) as next_month_dpd
    from {{ ref('fct_account_monthly') }}
),

assembled as (
    select
        s.*,
        date_diff('day', s.registration_date, s.month_end)                                    as account_age_days,
        least(s.price, s.deposit + s.daily_rate * date_diff('day', s.registration_date, s.month_end)) as expected_to_date,
        case when date_diff('day', s.registration_date, s.month_end) >= 30
             then least(s.price, s.deposit + s.daily_rate * (date_diff('day', s.registration_date, s.month_end) - 30))
             else 0 end                                                                        as expected_to_t_minus_30,
        coalesce(pf.known_paid_to_date, 0)        as known_paid_to_date,
        coalesce(pf.known_paid_to_t_minus_30, 0)  as known_paid_to_t_minus_30,
        coalesce(pf.payments_30d, 0)              as payments_30d,
        coalesce(pf.payments_90d, 0)              as payments_90d,
        pf.amount_30d, pf.amount_90d,
        date_diff('day', pf.last_payment_date, s.month_end) as days_since_last_payment,
        pf.max_gap_days_90d, pf.avg_gap_days, pf.mobile_money_share,
        ah.agent_par30_rate_prev_month, ah.agent_collection_rate_prev_month,
        l.next_month_dpd
    from snapshots s
    left join payment_features pf using (account_id, month_end)
    left join agent_history    ah using (agent_id, month_end)
    left join labels           l  using (account_id, month_end)
)

select
    account_id,
    month_end,
    agent_id,
    product_id,
    region,
    segment,
    -- contract
    price,
    daily_rate,
    round(deposit / price, 4)                                                         as deposit_ratio,
    term_days,
    account_age_days,
    known_paid_to_date,                                                                -- audit column, not a model feature
    round(least(known_paid_to_date / price, 1), 4)                                     as share_of_price_paid,
    -- arrears as known at T
    cast(floor(greatest(expected_to_date - known_paid_to_date, 0) / daily_rate) as integer)              as known_dpd,
    cast(floor(greatest(expected_to_t_minus_30 - known_paid_to_t_minus_30, 0) / daily_rate) as integer)  as known_dpd_30d_ago,
    -- payment behaviour
    payments_30d,
    payments_90d,
    round(coalesce(amount_90d, 0) / (daily_rate * least(90, greatest(account_age_days, 1))), 4)          as coverage_ratio_90d,
    coalesce(days_since_last_payment, account_age_days)                                as days_since_last_payment,
    coalesce(max_gap_days_90d, 0)                                                      as max_gap_days_90d,
    round(avg_gap_days, 2)                                                             as avg_gap_days,
    round(mobile_money_share, 4)                                                       as mobile_money_share,
    -- agent context
    agent_par30_rate_prev_month,
    agent_collection_rate_prev_month,
    -- label
    case when next_month_dpd is null then null
         when next_month_dpd >= 30 then 1 else 0 end                                   as rolls_to_par30
from assembled
where known_paid_to_date < price
  and floor(greatest(expected_to_date - known_paid_to_date, 0) / daily_rate) < 30
