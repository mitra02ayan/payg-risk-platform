select
    agent_id,
    region,
    role,
    manager_id,
    cast(hire_date as date) as hire_date
from {{ source('bronze', 'agents') }}
