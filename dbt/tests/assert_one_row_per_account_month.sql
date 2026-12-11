-- Grain check: exactly one snapshot per account per month-end.
select account_id, month_end, count(*) as n
from {{ ref('fct_account_monthly') }}
group by 1, 2
having count(*) > 1
