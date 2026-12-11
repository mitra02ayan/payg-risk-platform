-- A payment must always be a positive amount.
select * from {{ ref('stg_payments') }} where amount <= 0
