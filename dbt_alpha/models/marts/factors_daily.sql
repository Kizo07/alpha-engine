-- Unified long-format factor returns: daily French + monthly AQR + monthly
-- JKP + q-factors (globalq, daily/monthly).
-- Monthly rows carry month-end dates; join via month periods or asof.
with ff as (
    select date, 'ff_mkt_rf' as factor_id, mkt_rf as ret from {{ ref('stg_ff_factors') }} where mkt_rf is not null
    union all
    select date, 'ff_smb', smb from {{ ref('stg_ff_factors') }} where smb is not null
    union all
    select date, 'ff_hml', hml from {{ ref('stg_ff_factors') }} where hml is not null
    union all
    select date, 'ff_rmw', rmw from {{ ref('stg_ff_factors') }} where rmw is not null
    union all
    select date, 'ff_cma', cma from {{ ref('stg_ff_factors') }} where cma is not null
    union all
    select date, 'ff_mom', mom from {{ ref('stg_ff_factors') }} where mom is not null
    union all
    select date, 'ff_st_rev', st_rev from {{ ref('stg_ff_factors') }} where st_rev is not null
    union all
    select date, 'ff_lt_rev', lt_rev from {{ ref('stg_ff_factors') }} where lt_rev is not null
),
aqr as (
    select
        date,
        factor_id,
        ret,
        'monthly' as frequency,
        'aqr' as source
    from {{ ref('stg_aqr_factors') }}
),
globalq as (
    select
        date,
        factor_id,
        ret,
        frequency,
        'globalq' as source
    from {{ ref('stg_globalq_factors') }}
),
jkp as (
    select
        date,
        'jkp_' || lower(name) as factor_id,
        ret,
        'monthly' as frequency,
        'jkp' as source
    from {{ ref('stg_jkp_factors') }}
),
thematic as (
    select date, 'thematic_ai_theme' as factor_id, ai_theme as ret from {{ ref('stg_thematic') }} where ai_theme is not null
    union all
    select date, 'thematic_ai_infra', ai_infra from {{ ref('stg_thematic') }} where ai_infra is not null
    union all
    select date, 'thematic_oil_px', oil_px from {{ ref('stg_thematic') }} where oil_px is not null
    union all
    select date, 'thematic_oil_eq', oil_eq from {{ ref('stg_thematic') }} where oil_eq is not null
)
select
    date,
    factor_id,
    ret,
    frequency,
    source
from (
    select date, factor_id, ret, 'daily' as frequency, 'french' as source from ff
    union all
    select date, factor_id, ret, 'daily' as frequency, 'thematic' as source from thematic
    union all
    select date, factor_id, ret, frequency, source from aqr
    union all
    select date, factor_id, ret, frequency, source from jkp
    union all
    select date, factor_id, ret, frequency, source from globalq
)
