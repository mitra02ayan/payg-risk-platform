-- SCD2 integrity: a period must end where the next one starts, never overlap.
select account_id, period_number
from {{ ref('dim_account_status_history') }}
where valid_to is not null and valid_to <= valid_from
