/*
  Agent-level portfolio health per month, the table a field-ops or risk manager would use.
  PAR30 is balance-weighted (industry standard): outstanding balance of accounts 30+ DPD
  divided by total outstanding balance of the active book.
*/

with book as (
    select *
    from {{ ref('fct_account_monthly') }}
    where account_status <> 'paid_off'
)

select
    b.agent_id,
    ag.region,
    ag.manager_id,
    b.month_end,
    count(*)                                                                 as active_accounts,
    sum(case when b.days_past_due >= 30 then 1 else 0 end)                   as par30_accounts,
    sum(b.outstanding_balance)                                               as outstanding_balance,
    sum(case when b.days_past_due >= 30 then b.outstanding_balance else 0 end) as par30_balance,
    round(sum(case when b.days_past_due >= 30 then b.outstanding_balance else 0 end)
          / nullif(sum(b.outstanding_balance), 0), 4)                        as par30_rate,
    sum(b.collected_in_month)                                                as collected_in_month,
    sum(b.due_in_month)                                                      as due_in_month,
    round(sum(b.collected_in_month) / nullif(sum(b.due_in_month), 0), 4)     as collection_rate
from book b
join {{ ref('stg_agents') }} ag using (agent_id)
group by 1, 2, 3, 4
