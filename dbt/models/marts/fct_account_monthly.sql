/*
  One row per account per month-end: the portfolio "snapshot" grain risk teams report on.

  PAYG logic: a customer pays a deposit, then owes daily_rate for every day since registration
  (capped at the product price). Days past due = arrears / daily_rate.
  Status buckets follow standard microfinance practice:
    current (0 DPD) | late (1-29) | par30 (30-89) | default (90+) | paid_off
*/

with bounds as (
    select min(registration_date) as start_date, max(payment_date) as end_date
    from {{ ref('stg_accounts') }}
    cross join (select max(payment_date) as payment_date from {{ ref('stg_payments') }})
),

month_ends as (
    select cast(last_day(m) as date) as month_end
    from bounds, range(date_trunc('month', start_date), end_date + interval 1 day, interval 1 month) as t(m)
),

accounts as (
    select a.*, p.price, p.deposit, p.daily_rate
    from {{ ref('stg_accounts') }} a
    join {{ ref('stg_products') }} p using (product_id)
),

monthly_payments as (
    select account_id, cast(last_day(payment_date) as date) as month_end, sum(amount) as collected_in_month
    from {{ ref('stg_payments') }}
    group by 1, 2
),

grid as (
    select a.*, m.month_end
    from accounts a
    join month_ends m on a.registration_date <= m.month_end
),

with_payments as (
    select
        g.*,
        coalesce(mp.collected_in_month, 0) as collected_in_month,
        sum(coalesce(mp.collected_in_month, 0)) over (
            partition by g.account_id order by g.month_end
            rows between unbounded preceding and current row
        ) as paid_to_date,
        least(g.price, g.deposit + g.daily_rate * date_diff('day', g.registration_date, g.month_end)) as expected_to_date
    from grid g
    left join monthly_payments mp using (account_id, month_end)
),

scored as (
    select
        *,
        expected_to_date - coalesce(lag(expected_to_date) over (partition by account_id order by month_end), 0) as due_in_month,
        greatest(expected_to_date - paid_to_date, 0)               as arrears_amount,
        floor(greatest(expected_to_date - paid_to_date, 0) / daily_rate) as days_past_due,
        greatest(price - paid_to_date, 0)                          as outstanding_balance
    from with_payments
)

select
    account_id,
    month_end,
    agent_id,
    product_id,
    registration_date,
    date_diff('month', registration_date, month_end)              as account_age_months,
    cast(collected_in_month as decimal(12, 2))                     as collected_in_month,
    cast(due_in_month as decimal(12, 2))                           as due_in_month,
    cast(paid_to_date as decimal(12, 2))                           as paid_to_date,
    cast(expected_to_date as decimal(12, 2))                       as expected_to_date,
    cast(arrears_amount as decimal(12, 2))                         as arrears_amount,
    cast(outstanding_balance as decimal(12, 2))                    as outstanding_balance,
    cast(days_past_due as integer)                                 as days_past_due,
    case
        when paid_to_date >= price then 'paid_off'
        when days_past_due = 0    then 'current'
        when days_past_due < 30   then 'late'
        when days_past_due < 90   then 'par30'
        else 'default'
    end                                                            as account_status
from scored
