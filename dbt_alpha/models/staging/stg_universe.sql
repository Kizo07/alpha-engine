with src as (
    select *
    from {{ source('raw', 'universe') }}
),

typed as (
    select
        replace(cast(ticker as varchar), '.', '-')  as ticker,
        cast(name as varchar)                       as name,
        cast(gics_sector as varchar)                as gics_sector
    from src
    where ticker is not null
)

select *
from typed
qualify row_number() over (partition by ticker order by name) = 1
