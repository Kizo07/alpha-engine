-- vendor bad prints (isolated one-day closes <= 10 % of both neighbours
-- that revert) are dropped inside the raw `prices` view itself
-- (datasets/raw/prices.yaml origin.bad_prints), so this model, the snapshot
-- panels and every raw reader agree; do not re-filter here
with src as (
    select *
    from {{ source('raw', 'prices') }}
),

typed as (
    select
        cast(date as date)                                      as date,
        replace(cast(ticker as varchar), '.', '-')              as ticker,
        coalesce(cast(source as varchar), 'yahoo')              as source,
        cast(open as double)                                    as open,
        cast(high as double)                                    as high,
        cast(low as double)                                     as low,
        cast(close as double)                                   as close,
        cast(adj_close as double)                               as adj_close,
        cast(volume as double)                                  as volume,
        cast(dividends as double)                               as dividends,
        cast(splits as double)                                  as splits
    from src
    -- belt-and-braces weekend exclusion (roadmap 0.2): DuckDB dow Sun=0, Sat=6
    where close is not null
      and extract(dow from cast(date as date)) not in (0, 6)
)

select *
from typed
-- on (ticker, date) ties keep the yahoo row: stooq adj_close is unadjusted
qualify row_number() over (
    partition by ticker, date
    order by case when source = 'yahoo' then 0 else 1 end, source
) = 1
