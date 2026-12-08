select
    cast(date as date) as date,
    cast(y_1m as double) / 100.0  as y_1m,
    cast(y_2m as double) / 100.0  as y_2m,
    cast(y_3m as double) / 100.0  as y_3m,
    cast(y_4m as double) / 100.0  as y_4m,
    cast(y_6m as double) / 100.0  as y_6m,
    cast(y_1y as double) / 100.0  as y_1y,
    cast(y_2y as double) / 100.0  as y_2y,
    cast(y_3y as double) / 100.0  as y_3y,
    cast(y_5y as double) / 100.0  as y_5y,
    cast(y_7y as double) / 100.0  as y_7y,
    cast(y_10y as double) / 100.0 as y_10y,
    cast(y_20y as double) / 100.0 as y_20y,
    cast(y_30y as double) / 100.0 as y_30y
from {{ source('raw', 'ust_yields_daily') }}
where date is not null
qualify row_number() over (partition by date) = 1
