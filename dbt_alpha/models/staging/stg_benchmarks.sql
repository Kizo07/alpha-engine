-- Benchmarks: tickers kept VERBATIM (no dash normalization)
select
    cast(date as date)          as date,
    cast(ticker as varchar)     as ticker,
    coalesce(cast(source as varchar), 'yahoo') as source,
    cast(open as double)        as open,
    cast(high as double)        as high,
    cast(low as double)         as low,
    cast(close as double)       as close,
    cast(adj_close as double)   as adj_close,
    cast(volume as double)      as volume,
    cast(dividends as double)   as dividends,
    cast(splits as double)      as splits
from {{ source('raw', 'benchmarks') }}
where close is not null
qualify row_number() over (
    partition by ticker, date
    order by case when source = 'yahoo' then 0 else 1 end, source
) = 1
