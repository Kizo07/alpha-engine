select
    ticker,
    date,
    close,
    adj_close,
    volume
from {{ ref('stg_prices') }}
qualify row_number() over (partition by ticker order by date desc) = 1
