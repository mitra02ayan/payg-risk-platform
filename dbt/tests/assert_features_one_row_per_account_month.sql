-- The feature table must have exactly one row per account per snapshot.
select account_id, month_end, count(*) as n
from {{ ref('ml_account_features') }}
group by 1, 2
having count(*) > 1
