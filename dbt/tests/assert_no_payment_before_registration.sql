-- A payment cannot happen before the account was registered.
select p.payment_id
from {{ ref('stg_payments') }} p
join {{ ref('stg_accounts') }} a using (account_id)
where p.payment_date < a.registration_date
