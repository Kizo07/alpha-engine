select
    cast(series as varchar) as series,
    cast(date as date)      as date,
    cast(value as double)   as value
from {{ source('raw', 'fred_series') }}
where date is not null and series is not null
qualify row_number() over (partition by series, date) = 1
