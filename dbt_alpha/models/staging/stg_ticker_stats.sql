with src as (
    select *
    from {{ source('raw', 'ticker_stats') }}
),

typed as (
    select
        replace(cast(ticker as varchar), '.', '-')  as ticker,
        cast(last_price as double)                  as last_price,
        cast(avg_dollar_volume as double)           as avg_dollar_volume
    from src
    where ticker is not null
)

select *
from typed
qualify row_number() over (partition by ticker) = 1
