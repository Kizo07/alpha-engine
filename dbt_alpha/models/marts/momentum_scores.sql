with rets as (
    select date, ticker, ret_1d
    from {{ ref('returns_daily') }}
),

rolled as (
    select
        date,
        ticker,
        exp(sum(ln(1 + ret_1d)) over (
            partition by ticker order by date
            rows between 62 preceding and current row)) - 1 as mom_63d,
        exp(sum(ln(1 + ret_1d)) over (
            partition by ticker order by date
            rows between 125 preceding and current row)) - 1 as mom_126d,
        exp(sum(ln(1 + ret_1d)) over (
            partition by ticker order by date
            rows between 251 preceding and current row)) - 1 as mom_252d
    from rets
)

select
    date,
    ticker,
    mom_63d,
    mom_126d,
    mom_252d,
    cast(rank() over (partition by date order by mom_126d desc) as bigint) as rank_126d
from rolled
