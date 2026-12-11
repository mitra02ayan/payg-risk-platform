select
    account_id,
    customer_id,
    agent_id,
    product_id,
    cast(registration_date as date) as registration_date
from {{ source('bronze', 'accounts') }}
