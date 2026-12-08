select *
from {{ ref('returns_daily') }}
where ret_1d is null or not isfinite(ret_1d)
