-- SCD2 integrity: every account has exactly one open (current) status period.
select account_id, sum(case when is_current then 1 else 0 end) as open_periods
from {{ ref('dim_account_status_history') }}
group by 1
having sum(case when is_current then 1 else 0 end) <> 1
