/*
  SCD Type 2 history of account status: one row per continuous period in a status,
  with valid_from / valid_to and an is_current flag. Built with a gaps-and-islands pattern
  over the monthly snapshots, so status transitions (e.g. current -> late -> par30 -> current)
  can be analysed as events.
*/

with snapshots as (
    select account_id, month_end, account_status, days_past_due
    from {{ ref('fct_account_monthly') }}
),

flagged as (
    select
        *,
        case when account_status = lag(account_status) over (partition by account_id order by month_end)
             then 0 else 1 end as is_new_period
    from snapshots
),

islands as (
    select
        *,
        sum(is_new_period) over (partition by account_id order by month_end
                                 rows between unbounded preceding and current row) as period_number
    from flagged
),

periods as (
    select
        account_id,
        period_number,
        account_status,
        min(month_end)      as valid_from,
        max(month_end)      as last_seen,
        max(days_past_due)  as max_days_past_due,
        count(*)            as months_in_status
    from islands
    group by 1, 2, 3
)

select
    md5(account_id || '-' || cast(period_number as varchar))           as status_period_key,
    account_id,
    period_number,
    account_status,
    lag(account_status) over (partition by account_id order by period_number) as previous_status,
    valid_from,
    lead(valid_from) over (partition by account_id order by period_number)    as valid_to,
    lead(valid_from) over (partition by account_id order by period_number) is null as is_current,
    months_in_status,
    max_days_past_due
from periods
