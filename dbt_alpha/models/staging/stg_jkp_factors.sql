-- JKP: dedupe (name, date) keeping the row with the LARGEST n_factors
select
    cast(name as varchar)  as name,
    cast(date as date)     as date,
    cast(n_factors as bigint) as n_factors,
    cast(ret as double)    as ret
from {{ source('raw', 'jkp_factors_monthly') }}
where date is not null and name is not null and ret is not null
qualify row_number() over (
    partition by name, date order by n_factors desc nulls last
) = 1
