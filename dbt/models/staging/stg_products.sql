select
    product_id,
    name                             as product_name,
    cast(price as decimal(12, 2))    as price,
    cast(deposit as decimal(12, 2))  as deposit,
    cast(daily_rate as decimal(12, 2)) as daily_rate,
    term_days,
    cast(price - deposit as decimal(12, 2)) as financed_amount
from {{ source('bronze', 'products') }}
