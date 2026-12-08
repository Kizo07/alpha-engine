with priced as (
    select
        date,
        ticker,
        adj_close,
        lag(adj_close) over (partition by ticker order by date) as prev_adj_close
    from {{ ref('stg_prices') }}
    where adj_close is not null and adj_close > 0
)

select
    date,
    ticker,
    adj_close / prev_adj_close - 1 as ret_1d
from priced
where prev_adj_close is not null and prev_adj_close > 0
