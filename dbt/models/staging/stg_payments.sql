{{
  config(
    materialized='incremental',
    unique_key='payment_id',
    incremental_strategy='delete+insert'
  )
}}

/*
  One row per real payment.
  - Duplicates: the same payment_id can be delivered more than once; keep the first delivery.
  - Late arrivals: on incremental runs, reprocess a lookback window on ingested_ts so payments
    that arrive days after they happened are still picked up and deduplicated correctly.
*/

{% set lookback_days = var('payments_lookback_days', 7) %}

with source as (
    select * from {{ source('bronze', 'payments') }}
    {% if is_incremental() %}
    where ingested_ts > (select max(ingested_ts) from {{ this }}) - interval '{{ lookback_days }} days'
    {% endif %}
),

ranked as (
    select
        *,
        row_number() over (partition by payment_id order by ingested_ts) as delivery_rank,
        count(*)     over (partition by payment_id)                      as delivery_count
    from source
)

select
    payment_id,
    account_id,
    cast(amount as decimal(12, 2))                                   as amount,
    channel,
    event_ts,
    cast(event_ts as date)                                           as payment_date,
    ingested_ts,
    date_diff('minute', event_ts, ingested_ts)                       as ingest_lag_minutes,
    date_diff('minute', event_ts, ingested_ts) > 24 * 60             as is_late_arriving,
    delivery_count > 1                                               as had_duplicate_delivery
from ranked
where delivery_rank = 1
