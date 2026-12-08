-- Frequency-aware sanity bounds on unified factor returns
select *
from {{ ref('factors_daily') }}
where not isfinite(ret)
   or (frequency = 'daily'   and abs(ret) > 0.5)
   or (frequency = 'monthly' and abs(ret) > 2.0)
