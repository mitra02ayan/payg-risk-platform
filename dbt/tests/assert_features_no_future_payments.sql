-- Leakage guard: no snapshot may count more money than was ingested by that snapshot date.
with ingested_by_t as (
    select f.account_id, f.month_end, coalesce(sum(p.amount), 0) as paid_known
    from {{ ref('ml_account_features') }} f
    left join {{ ref('stg_payments') }} p
      on p.account_id = f.account_id
     and p.ingested_ts < f.month_end + interval 1 day
    group by 1, 2
)
select f.account_id, f.month_end
from {{ ref('ml_account_features') }} f
join ingested_by_t i using (account_id, month_end)
where f.known_paid_to_date <> i.paid_known
