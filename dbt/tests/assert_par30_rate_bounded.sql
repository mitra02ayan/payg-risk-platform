-- PAR30 and balances must stay within valid ranges.
select *
from {{ ref('agent_portfolio_monthly') }}
where par30_rate < 0 or par30_rate > 1 or outstanding_balance < 0
