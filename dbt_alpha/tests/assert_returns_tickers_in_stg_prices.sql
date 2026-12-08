-- relationships test: every returns_daily ticker must exist in stg_prices
with orphaned as (
    select r.ticker, r.date
    from {{ ref('returns_daily') }} r
    left join {{ ref('stg_prices') }} p using (ticker, date)
    where p.ticker is null
)
select * from orphaned
