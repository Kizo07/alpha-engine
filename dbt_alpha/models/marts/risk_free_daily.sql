select
    date,
    rf
from {{ ref('stg_ff_factors') }}
where rf is not null
