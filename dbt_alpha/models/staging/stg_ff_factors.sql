select
    cast(date as date)        as date,
    cast(mkt_rf as double) / 100.0 as mkt_rf,
    cast(smb as double) / 100.0     as smb,
    cast(hml as double) / 100.0     as hml,
    cast(rmw as double) / 100.0     as rmw,
    cast(cma as double) / 100.0     as cma,
    cast(rf as double) / 100.0      as rf,
    cast(mom as double) / 100.0     as mom,
    cast(st_rev as double) / 100.0  as st_rev,
    cast(lt_rev as double) / 100.0  as lt_rev
from {{ source('raw', 'ff_factors_daily') }}
where date is not null
qualify row_number() over (partition by date) = 1
