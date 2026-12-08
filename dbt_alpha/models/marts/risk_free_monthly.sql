-- Monthly RF = compounded daily RF within each calendar month
select
    last_day(date) as date,
    exp(sum(ln(1 + rf))) - 1 as rf
from {{ ref('stg_ff_factors') }}
where rf is not null
group by last_day(date)
