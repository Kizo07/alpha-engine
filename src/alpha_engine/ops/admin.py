"""Admin ops: state-changing writes (never cached, never retried)."""
from __future__ import annotations

import json

from ..core.ontology import Refresh, RefreshDataRequest
from ..core.registry import OpContext, op
from ._common import refresh_prices


@op("refresh_data", request=RefreshDataRequest, response=Refresh,
    cost="write", cacheable=False, profiles={"admin"},
    example={"symbols": "AAPL"})
def refresh_data(req: RefreshDataRequest, ctx: OpContext) -> str:
    """Build/refresh the S&P500 universe and ingest daily OHLCV history
    from the configured price leg (LSE vendor candles by default, Yahoo
    Finance / Stooq fallback). Provide a
    comma-separated `symbols` list to refresh only those tickers.
    Note: initial full ingest of ~500 tickers can take several minutes."""
    got = refresh_prices(req.symbols, ctx.cfg, collect_stats=True)
    res = got["res"]
    return json.dumps({
        "ingested": len(res["ok"]),
        "failed": res["failed"],
        "budget": res["budget"],
        "catalog": got["summary"],
    }, default=str, indent=2)
