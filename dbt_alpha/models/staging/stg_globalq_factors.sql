select
    cast(date as date)          as date,
    cast(factor_id as varchar)  as factor_id,
    cast(ret as double)         as ret,
    cast(frequency as varchar)  as frequency
from {{ source('raw', 'globalq_factors') }}
where date is not null and factor_id is not null
qualify row_number() over (partition by frequency, factor_id, date) = 1
