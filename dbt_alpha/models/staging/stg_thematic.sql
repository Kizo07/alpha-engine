-- Thematic daily factors: raw percent -> decimal (mirrors stg_ff_factors);
-- *_n active-constituent counts pass through as bigint.
select
    cast(date as date)          as date,
    cast(ai_theme as double) / 100.0 as ai_theme,
    cast(ai_infra as double) / 100.0 as ai_infra,
    cast(oil_px as double) / 100.0   as oil_px,
    cast(oil_eq as double) / 100.0   as oil_eq,
    cast(ai_theme_n as bigint)   as ai_theme_n,
    cast(ai_infra_n as bigint)   as ai_infra_n,
    cast(oil_px_n as bigint)     as oil_px_n,
    cast(oil_eq_n as bigint)     as oil_eq_n
from {{ source('raw', 'thematic_factors_daily') }}
where date is not null
qualify row_number() over (partition by date) = 1
