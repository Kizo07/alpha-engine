select
    'aqr_' || cast(factor_id as varchar) as factor_id,
    cast(date as date)         as date,
    cast(ret as double)        as ret
from {{ source('raw', 'aqr_factors_monthly') }}
where date is not null and factor_id is not null
qualify row_number() over (partition by factor_id, date) = 1
