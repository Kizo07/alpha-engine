from __future__ import annotations

# Bound BLAS/OpenMP/numba/polars pools before numpy & co. are imported (F15).
from .perf import apply_thread_env as _apply_thread_env

_apply_thread_env()

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402



def _cli_pit_prices(cfg, start=None, end=None):
    """(prices, membership, stamps) for CLI backtests, PIT by construction.

    The MCP momentum/sweep wiring (``ops._common.pit_price_window``):
    ever-member union, fail-loud intervals, stale-tail clip stamped via
    ``pit_window_truncated_to``. Raises FileNotFoundError/ValueError when
    PIT is unavailable (callers print the error and exit non-zero — never
    silent snapshot numbers).
    """
    from .ops._common import pit_price_window

    prices, membership, stamps, _start = pit_price_window(
        start, end, cfg, tickers_end=end, truncate_tail=True)
    if prices.empty:
        raise ValueError("no local price data")
    return prices, membership, stamps


def _cli_snapshot_stamps(prices, cfg):
    from .ops._common import snapshot_stamps
    return snapshot_stamps(prices, cfg=cfg)


def _parse_weights_arg(spec: str | None) -> dict:
    """Parse 'TICKER:w,TICKER:w' into a weights dict (bad parts skipped)."""
    from .ops._common import parse_weights_arg
    return parse_weights_arg(spec)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["daemon"]:
        # shared MCP daemon (own argparse; see alpha_engine.daemon)
        from .daemon import main as daemon_main
        return daemon_main(argv[1:])
    if argv[:1] == ["op"]:
        # every registered op, generated from the @op registry
        from .ops.cli import main as op_main
        return op_main(argv[1:])
    ap = argparse.ArgumentParser(
        prog="alpha-engine",
        description="US equity alpha engine: local data, backtests, optimizers.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="print engine/catalog status summary")

    p_refresh = sub.add_parser("refresh", help="refresh universe and price data")
    p_refresh.add_argument("--symbols", default=None,
                           help="comma-separated ticker subset (default: full S&P500)")
    p_refresh.add_argument("--skip-stats", action="store_true",
                           help="skip ticker stats refresh")

    p_demo = sub.add_parser("demo", help="run the cross-sectional momentum demo")
    p_demo.add_argument("--lookback-days", type=int, default=126)
    p_demo.add_argument("--top-n", type=int, default=20)
    p_demo.add_argument("--start", default="2010-01-01")
    p_demo.add_argument("--rf", action="store_true",
                        help="add excess-return metrics using marts.risk_free_daily")
    p_demo.add_argument("--universe-basis", default="pit",
                        choices=["pit", "snapshot"],
                        help="pit (default, fail-loud) or snapshot "
                             "(stamped survivorship-biased)")

    p_ds = sub.add_parser("datasets", help="dataset spec operations")
    p_ds_sub = p_ds.add_subparsers(dest="datasets_cmd", required=True)
    p_ds_sub.add_parser("list", help="list dataset specs")
    p_ds_sub.add_parser("validate", help="validate specs + spec/model consistency")
    p_ds_sub.add_parser("sync", help="rebuild raw views, regenerate dbt YAML, emit JSON-LD")
    p_ds_sub.add_parser("catalog", help="emit the schema.org JSON-LD catalog")

    p_build = sub.add_parser(
        "build", help="ingest -> raw views -> dbt build -> JSON-LD catalog")
    p_build.add_argument("--symbols", default=None,
                         help="comma-separated ticker subset (default: full S&P500)")
    p_build.add_argument("--skip-ingest", action="store_true")
    p_build.add_argument("--skip-stats", action="store_true")
    p_build.add_argument("--full-refresh", action="store_true",
                         help="pass --full-refresh to dbt")

    p_factors = sub.add_parser("factors", help="factor/macro data operations")
    p_factors_sub = p_factors.add_subparsers(dest="factors_cmd", required=True)
    p_factors_sub.add_parser("list", help="list available factor_ids in marts.factors_daily")
    p_fr = p_factors_sub.add_parser("refresh", help="download factor sources -> parquet")
    p_fr.add_argument("--source", action="append", dest="sources",
                      choices=["ff", "ust", "fred", "aqr", "jkp", "benchmarks"],
                      help="limit to these sources (repeatable; default all)")
    p_fr.add_argument("--sync-views", action=argparse.BooleanOptionalAction,
                      default=True,
                      help="publish a new data snapshot after a successful "
                           "refresh (default on; pipelines that run `build` "
                           "afterwards pass --no-sync-views)")

    p_ext = sub.add_parser(
        "ext", help="external-data extension layer (alt-data refresh)")
    p_ext_sub = p_ext.add_subparsers(dest="ext_cmd", required=True)
    p_ext_sub.add_parser("list", help="list extension sources")
    p_ext_r = p_ext_sub.add_parser(
        "refresh", help="download extension sources -> parquet (guarded)")
    # kept in sync with alpha_engine.extdata.EXT_SOURCE_NAMES
    p_ext_r.add_argument("--source", action="append", dest="sources",
                         choices=["pit_universe", "edgar", "form4",
                                  "thirteenf", "earnings", "french_ind",
                                  "globalq", "cboe", "finra_si", "cftc",
                                  "macro_sentiment", "fomc", "pageviews",
                                  "lse_stocks_daily", "lse_yields_daily",
                                  "lse_fundamentals", "lse_insider"],
                         help="limit to these sources (repeatable; default all)")
    p_ext_r.add_argument("--symbols", default=None,
                         help="ticker subset for universe-keyed sources")
    p_ext_r.add_argument("--sync-views", action=argparse.BooleanOptionalAction,
                         default=True,
                         help="re-sync dataset views/dbt YAML/JSON-LD after a "
                              "successful refresh (default on; pipelines that "
                              "run `build` afterwards pass --no-sync-views)")


    p_report = sub.add_parser(
        "factor-report", help="single-factor tearsheet (IC + quantiles)")
    p_report.add_argument("--expr", default=None,
                          help="custom-factor expression, e.g. 'CLOSE/@mavg(CLOSE,1y)-1'")
    p_report.add_argument("--signal", default="mom_126d",
                          help="built-in signal: mom_{21,63,126,252}d | vol_63d | "
                               "vol_126d | rsi_14 | reversal_5d")
    p_report.add_argument("--q", type=int, default=5)
    p_report.add_argument("--horizon", type=int, default=21)
    p_report.add_argument("--rebalance", default="ME", choices=["ME", "W"])
    p_report.add_argument("--start", default=None)
    p_report.add_argument("--sector-neutral", action="store_true")
    p_report.add_argument("--universe-basis", default="pit",
                            choices=["pit", "snapshot"],
                            help="pit (default, fail-loud) or snapshot "
                                 "(stamped survivorship-biased)")

    p_sweep = sub.add_parser(
        "sweep", help="momentum parameter grid sweep (numba CPU; --gpu for CUDA)")
    p_sweep.add_argument("--lookbacks", default="21,63,126,189,252")
    p_sweep.add_argument("--top-ns", default="10,20,30,50")
    p_sweep.add_argument("--start", default=None)
    p_sweep.add_argument("--no-gpu", action="store_true",
                         help="CPU kernel (default; kept for compatibility)")
    p_sweep.add_argument("--gpu", action="store_true",
                         help="opt into the float32 CUDA kernel")
    p_sweep.add_argument("--fees", type=float, default=0.0005,
                         help="cost per unit of traded notional")
    p_sweep.add_argument("--universe-basis", default="pit",
                           choices=["pit", "snapshot"],
                           help="pit (default, fail-loud) or snapshot "
                                "(stamped survivorship-biased)")

    p_attr = sub.add_parser(
        "attribute", help="factor-attribution of a fixed-weight portfolio")
    p_attr.add_argument("--symbols", required=True,
                        help="'AAPL:0.25,MSFT:0.25,XOM:0.2,JPM:0.3' (renormalized)")
    p_attr.add_argument("--factors",
                        default="ff_mkt_rf,ff_smb,ff_hml,ff_mom")

    p_snap = sub.add_parser(
        "snapshot", help="immutable data snapshots: list / show / gc / pin")
    p_snap_sub = p_snap.add_subparsers(dest="snapshot_cmd", required=True)
    p_snap_sub.add_parser("list", help="list snapshots (current, size, leases)")
    p_ss = p_snap_sub.add_parser("show", help="print a snapshot manifest")
    p_ss.add_argument("id", nargs="?", default=None,
                      help="snapshot id (default: current)")
    p_sg = p_snap_sub.add_parser(
        "gc", help="retention: keep last N + month-ends, current and pinned")
    p_sg.add_argument("--dry-run", action="store_true")
    p_sg.add_argument("--keep-last", type=int, default=None)
    p_sg.add_argument("--keep-month-ends", type=int, default=None)
    p_sg.add_argument("--max-gb", type=float, default=None)
    p_sp = p_snap_sub.add_parser(
        "pin", help="lease a snapshot so GC keeps it (until --ttl)")
    p_sp.add_argument("id", nargs="?", default=None,
                      help="snapshot id (default: current)")
    p_sp.add_argument("--ttl", default="7d",
                      help="lease duration: 3600 / 90m / 12h / 30d (default 7d)")
    p_sp.add_argument("--note", default="")
    p_su = p_snap_sub.add_parser("unpin", help="remove CLI leases of a snapshot")
    p_su.add_argument("id")

    sub.add_parser("daemon", help="shared MCP daemon: serve | status | stop | "
                                  "endpoint (see `alpha-engine daemon -h`)",
                   add_help=False)
    sub.add_parser("op", help="run any registered op: list | describe NAME | "
                              "NAME --param value ... (see `alpha-engine op`)",
                   add_help=False)

    p_viz = sub.add_parser(
        "report", help="interactive HTML research report (plotly)")
    p_viz.add_argument("kind", choices=["backtest", "factor",
                                     "single_name", "portfolio"])
    p_viz.add_argument("--symbol", default=None,
                       help="single_name kind: ticker (e.g. AAPL)")
    p_viz.add_argument("--weights", default=None,
                       help="portfolio kind: 'AAPL:0.5,MSFT:0.5'")
    p_viz.add_argument("--bench-weights", dest="bench_weights", default=None,
                       help="portfolio kind: benchmark 'TICKER:w,...'")
    p_viz.add_argument("--signal", default="mom_126d",
                       help="factor kind: built-in signal or --expr")
    p_viz.add_argument("--expr", default=None,
                       help="custom-factor expression (overrides --signal)")
    p_viz.add_argument("--q", type=int, default=5)
    p_viz.add_argument("--horizon", type=int, default=21)
    p_viz.add_argument("--lookback", dest="lookback_days", type=int,
                       default=126, help="backtest kind: momentum lookback")
    p_viz.add_argument("--top-n", dest="top_n", type=int, default=10)
    p_viz.add_argument("--fees", type=float, default=0.0005)
    p_viz.add_argument("--rebalance", default="ME", choices=["ME", "W"])
    p_viz.add_argument("--start", default=None)
    p_viz.add_argument("--out", default=None,
                       help="output HTML path (default data/reports/…)")
    p_viz.add_argument("--offline", action="store_true",
                       help="inline plotly.js so the file works offline")

    args = ap.parse_args(argv)
    # the shell loads the frozen config once; everything below gets it
    # explicitly
    from .config import load_config
    cfg = load_config()
    if args.cmd == "snapshot":
        return _snapshot_cmd(args, cfg)
    reads = {"status", "demo", "factor-report", "sweep", "attribute",
             "report"}
    if args.cmd in reads or (args.cmd == "factors"
                             and args.factors_cmd == "list"):
        # one immutable snapshot for every read of this command
        # ... and one AsOf ("today" = its data end, never the wall clock)
        from .store import pinned, reading, resolve_as_of
        try:
            pin = pinned(cfg=cfg)
            pin.__enter__()
        except Exception:  # noqa: BLE001 - legacy layout / unreadable link
            pin = None
        try:
            with reading(resolve_as_of(cfg=cfg)):
                return _run(args, cfg)
        finally:
            if pin is not None:
                pin.__exit__(None, None, None)
    return _run(args, cfg)


def _run(args, cfg) -> int:

    if args.cmd == "status":
        from .ops.data import status_payload
        print(json.dumps(status_payload(include_marts_freshness=False, cfg=cfg),
                         default=str, indent=2))
        return 0

    if args.cmd == "refresh":
        from .ops._common import refresh_prices

        got = refresh_prices(args.symbols, cfg,
                             collect_stats=not args.skip_stats, log=print)
        res = got["res"]
        print(json.dumps({
            "ingested": len(res["ok"]),
            "failed": res["failed"],
            "budget": res["budget"],
            "catalog": got["summary"],
            "snapshot_id": got["snapshot_id"],
        }, default=str, indent=2))
        return 1 if res["failed"] else 0

    if args.cmd == "demo":
        from .catalog import adj_close_matrix, get_risk_free
        from .universe import load_universe
        from .backtest.engine import run_cross_sectional_momentum

        membership = None
        stamps: dict = {}
        try:
            if args.universe_basis == "pit":
                prices, membership, stamps = _cli_pit_prices(
                    cfg, start=args.start)
            else:
                uni = load_universe(cfg)
                prices = adj_close_matrix(uni["ticker"].tolist(),
                                          start=args.start, cfg=cfg)
                stamps = _cli_snapshot_stamps(prices, cfg)
        except (FileNotFoundError, ValueError) as e:
            print(f"PIT unavailable: {e}" if args.universe_basis == "pit"
                  else f"universe unavailable: {e}")
            return 1
        if prices.empty:
            print("no local price data")
            return 1
        print(f"price matrix: {prices.shape[0]} days x {prices.shape[1]} tickers")
        rf = get_risk_free(start=args.start, cfg=cfg) if args.rf else None
        if args.rf and rf is None:
            print("warning: marts.risk_free_daily unavailable; "
                  "run `factors refresh` + `build` for excess metrics")
        res = run_cross_sectional_momentum(
            prices, lookback_days=args.lookback_days, top_n=args.top_n,
            rebalance="ME", fees=0.0005, rf=rf, membership=membership)
        print(json.dumps({**res["metrics"], **stamps},
                         default=str, indent=2))
        print("\nequity tail:")
        print(res["equity"].tail(5).to_string())
        return 0

    if args.cmd == "datasets":
        from . import datasets as dss

        if args.datasets_cmd == "list":
            specs = dss.load_dataset_specs(cfg)
            for name, spec in specs.items():
                origin = spec["origin"]
                loc = origin.get("location") or origin.get("model", "")
                print(f"{spec['layer']:<8} {name:<18} v{spec['version']:<5} {loc}")
            return 0
        if args.datasets_cmd == "validate":
            specs = dss.load_dataset_specs(cfg)
            problems = dss.check_spec_model_consistency(cfg, specs=specs)
            if problems:
                print("spec/model inconsistency:")
                for p in problems:
                    print("  -", p)
                return 1
            print(f"OK: {len(specs)} specs valid, models consistent")
            return 0
        if args.datasets_cmd == "sync":
            print(json.dumps(dss.sync(cfg), default=str, indent=2))
            return 0
        if args.datasets_cmd == "catalog":
            specs = dss.load_dataset_specs(cfg)
            path = dss.emit_catalog_jsonld(specs, cfg)
            print(path)
            return 0

    if args.cmd == "factors":
        from .factors_ingest import refresh_factors

        if args.factors_cmd == "refresh":
            summary = refresh_factors(cfg, sources=args.sources)
            print(json.dumps(summary, default=str, indent=2))
            ok = any(v.get("ok") for v in summary.values())
            if ok and args.sync_views:
                try:
                    from . import datasets as dss
                    print(json.dumps(dss.sync(cfg), default=str, indent=2))
                except Exception as e:  # views/dbt yaml refresh is best-effort
                    print(f"warning: datasets sync failed: {e}")
            return 0 if ok else 1
        if args.factors_cmd == "list":
            from .catalog import _connect_ro
            con = _connect_ro(cfg)
            if con is None:
                print("catalog unavailable")
                return 1
            try:
                rows = con.execute("""
                    SELECT factor_id, frequency, source, count(*) n,
                           min(date) mn, max(date) mx
                    FROM marts.factors_daily GROUP BY 1,2,3 ORDER BY 1
                """).fetchall()
            except Exception as e:
                print(f"marts.factors_daily unavailable: {e}")
                return 1
            finally:
                con.close()
            for r in rows:
                print(f"{r[0]:<28} {r[1]:<8} {r[2]:<7} n={r[3]:<6} {str(r[4])[:10]}..{str(r[5])[:10]}")
            return 0

    if args.cmd == "ext":
        from . import datasets as dss
        from .extdata import EXT_SOURCE_NAMES, refresh_ext

        if args.ext_cmd == "list":
            for name in EXT_SOURCE_NAMES:
                print(name)
            return 0
        ticks = None
        if getattr(args, "symbols", None):
            ticks = [s.strip().upper() for s in args.symbols.split(",")
                     if s.strip()]
        summary = refresh_ext(cfg, sources=args.sources, tickers=ticks)
        print(json.dumps(summary, default=str, indent=2))
        ok = any(v.get("ok") for v in summary.values())
        if ok and args.sync_views:
            try:
                print(json.dumps(dss.sync(cfg), default=str,
                                 indent=2))
            except Exception as e:  # views refresh is best-effort
                print(f"warning: datasets sync failed: {e}")
        return 0 if ok else 1

    if args.cmd == "factor-report":
        from .factor_lab import builtin_signal, run_analysis, signal_fields
        from .ops._common import pit_factor_panels

        try:
            fp = pit_factor_panels(
                cfg, args.universe_basis,
                signal_fields(args.expr or "", args.signal),
                start=args.start, rebalance=args.rebalance)
        except (FileNotFoundError, ValueError) as e:
            print(f"PIT unavailable: {e}" if args.universe_basis == "pit"
                  else f"factor panels failed: {e}")
            return 1
        if fp is None:
            print("local store unavailable")
            return 1
        prices, sector_of = fp.prices, fp.sector_of
        sig, err = builtin_signal(args.expr or "", args.signal, fp.panels)
        if sig is None:
            print(err)
            return 1
        if args.sector_neutral:
            if sector_of is None:
                print("universe sectors unavailable")
                return 1
            from .factor_lab import sector_neutralize
            sig, no_sector = sector_neutralize(sig, sector_of)
            if no_sector:
                print(f"note: {len(no_sector)} names lack "
                      "sector data; excluded from neutralized panel",
                      file=sys.stderr)
        out = run_analysis(sig, prices, q=args.q,
                           horizons=[args.horizon], rebalance=args.rebalance)
        # Provenance stamp (panels are masked per universe_basis above).
        if args.universe_basis == "pit":
            from .factor_lab import pit_start_stamps
            out.update(fp.membership_stamps())
            out.update(pit_start_stamps(prices))
        else:
            out.update(_cli_snapshot_stamps(prices, cfg))
        out["sector_basis"] = "snapshot"
        print(json.dumps(out, default=str, indent=2))
        return 0

    if args.cmd == "sweep":
        from .backtest.kernels import run_sweep
        from .catalog import adj_close_matrix
        from .universe import load_universe

        membership = None
        stamps: dict = {}
        try:
            if args.universe_basis == "pit":
                prices, membership, stamps = _cli_pit_prices(
                    cfg, start=args.start)
                stamps["tradability_mask"] = True
            else:
                uni = load_universe(cfg)
                prices = adj_close_matrix(uni["ticker"].tolist(),
                                          start=args.start, cfg=cfg)
                stamps = _cli_snapshot_stamps(prices, cfg)
                stamps["tradability_mask"] = True
        except (FileNotFoundError, ValueError) as e:
            print(f"PIT unavailable: {e}" if args.universe_basis == "pit"
                  else f"universe unavailable: {e}")
            return 1
        if prices.empty:
            print("no local price data")
            return 1
        prices = prices.dropna(axis=1, how="all").ffill()
        lb = [int(x) for x in args.lookbacks.split(",") if x.strip()]
        kn = sorted({int(x) for x in args.top_ns.split(",") if x.strip()})
        res = run_sweep(prices, lookbacks=lb, topns=kn,
                        use_gpu=bool(args.gpu and not args.no_gpu),
                        membership=membership, fees=args.fees)
        table = (res["results"].sort_values("sharpe", ascending=False)
                 .reset_index().round(4))
        print(f"device: {res['device']}")
        print(json.dumps(stamps, default=str, indent=2))
        print(table.to_string(index=False))
        return 0

    if args.cmd == "attribute":
        from .attribution import factor_attribution as _fa
        from .ops._common import attribution_inputs

        spec = []
        for p in args.symbols.split(","):
            p = p.strip()
            if not p:
                continue
            t, _, w = p.partition(":")
            spec.append((t.strip().upper(), float(w) if w else 1.0))
        total = sum(w for _, w in spec) or 1.0
        weights = {t: w / total for t, w in spec}
        got = attribution_inputs(
            weights,
            [f.strip().lower() for f in args.factors.split(",") if f.strip()], cfg=cfg)
        if got == "prices":
            print("no local price data for these symbols")
            return 1
        if got == "factors":
            print("marts.factors_daily unavailable; run factors refresh + build")
            return 1
        port_ret, wide = got
        try:
            out = _fa(port_ret, wide)
        except ValueError as e:
            print(f"attribution failed: {e}")
            return 1
        print(json.dumps({"portfolio": weights, **out},
                         default=str, indent=2))
        return 0

    if args.cmd == "build":
        from . import datasets as dss
        from .ops._common import ingest_dispatch as _ingest_dispatch
        from .universe import fetch_sp500_constituents, save_universe

        if not args.skip_ingest:
            if args.symbols:
                ticks = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
            else:
                uni = fetch_sp500_constituents(cfg)
                save_universe(uni, cfg)
                ticks = uni["ticker"].tolist()
            print(f"ingesting {len(ticks)} tickers ...")
            res = _ingest_dispatch(ticks, cfg, collect_stats=not args.skip_stats)
            print(f"ok={len(res['ok'])} failed={len(res['failed'])}")

        if dss.snapshots_enabled(cfg):
            return _build_snapshot_cmd(cfg, args)

        print("syncing dataset specs (views + dbt yaml + jsonld) ...")
        summary = dss.sync(cfg)
        print(json.dumps(summary, default=str, indent=2))

        print("running dbt build (sole writer; avoid concurrent MCP queries) ...")
        rc, output = dss.run_dbt("build", cfg, full_refresh=args.full_refresh)
        print(output[-4000:])
        if rc != 0:
            return rc

        # C2: post-build contract verification (spec <-> built relations)
        problems = dss.check_relation_matches_specs(cfg)
        if problems is None:
            print("WARNING: could not open catalog to verify column contracts")
        elif problems:
            print("column-contract violations:")
            for p in problems:
                print("  -", p)
            return 1

        # non-fatal freshness signal on raw sources
        frc, fout = dss.run_dbt("source freshness", cfg)
        if frc == 0:
            for line in fout.splitlines():
                if "PASS" in line or "WARN" in line or "ERROR" in line:
                    print(line.strip())

        print(json.dumps({"marts": dss.marts_summary(cfg)}, default=str, indent=2))
        return 0

    if args.cmd == "report":
        from .viz import build_report
        kwargs: dict = {}
        if args.kind == "backtest":
            kwargs.update(rebalance=args.rebalance, start=args.start,
                          lookback_days=args.lookback_days, top_n=args.top_n,
                          fees=args.fees)
        elif args.kind == "single_name":
            if not args.symbol:
                print("single_name report needs --symbol TICKER")
                return 1
            kwargs.update(symbol=args.symbol, start=args.start)
        elif args.kind == "portfolio":
            weights = _parse_weights_arg(args.weights)
            if not weights:
                print("portfolio report needs --weights 'TICKER:w,...'")
                return 1
            kwargs.update(weights=weights)
            if args.bench_weights:
                kwargs.update(bench_weights=_parse_weights_arg(
                    args.bench_weights))
                from .factor_lab import universe_sectors
                sector_of = universe_sectors()
                if sector_of is not None:
                    kwargs.update(sector_of=sector_of.to_dict())
        else:
            kwargs.update(rebalance=args.rebalance, start=args.start,
                          signal_name="" if args.expr else args.signal,
                          expression=args.expr or "", q=args.q,
                          horizon=args.horizon)
        try:
            out = build_report(args.kind, out_path=args.out,
                               offline=args.offline, cfg=cfg, **kwargs)
        except Exception as e:
            print(f"report failed: {e}")
            return 1
        print(json.dumps(out, default=str, indent=2))
        return 0

    return 0


def _build_snapshot_cmd(cfg: dict, args) -> int:
    """`build` in snapshot mode: stage -> dbt -> assertions -> panels ->
    manifest -> atomic flip of data/current (current untouched on any
    failure). Exit: dbt's code when dbt fails, else 1 on failure."""
    from .store import SnapshotError, build_snapshot
    try:
        res = build_snapshot(cfg, full_refresh=args.full_refresh)
    except SnapshotError as e:
        print(f"build failed: {e}")
        return 1
    if not res.get("ok"):
        print(json.dumps({"snapshot_id": None, "error": res.get("error")},
                         default=str, indent=2))
        return int(res.get("rc") or 1)
    print(json.dumps({"snapshot_id": res["snapshot_id"],
                      "build_seconds": res.get("seconds"),
                      "gc_removed": res.get("gc_removed", []),
                      "marts": res.get("marts")}, default=str, indent=2))
    return 0


def _parse_ttl(s: str) -> float:
    s = str(s).strip().lower()
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if s and s[-1] in mult:
        return float(s[:-1]) * mult[s[-1]]
    return float(s)


def _snapshot_cmd(args, cfg) -> int:
    from . import store
    if args.snapshot_cmd == "list":
        rows = store.list_snapshots(cfg, include_incomplete=True)
        print(json.dumps(rows, default=str, indent=2))
        return 0
    if args.snapshot_cmd == "show":
        try:
            snap = store.get_snapshot(args.id, cfg)
        except store.SnapshotError as e:
            print(str(e))
            return 1
        man = snap.manifest()
        man["leases"] = store.leases(snap)
        print(json.dumps(man, default=str, indent=2))
        return 0
    if args.snapshot_cmd == "gc":
        out = store.gc(cfg, dry_run=args.dry_run, keep_last=args.keep_last,
                       keep_month_ends=args.keep_month_ends,
                       max_gb=args.max_gb)
        print(json.dumps(out, default=str, indent=2))
        return 0
    if args.snapshot_cmd == "pin":
        try:
            path = store.lease(args.id, ttl_s=_parse_ttl(args.ttl), cfg=cfg,
                               pid=None, note=args.note or "cli pin")
        except (store.SnapshotError, ValueError) as e:
            print(str(e))
            return 1
        print(json.dumps(json.loads(path.read_text()), indent=2))
        return 0
    if args.snapshot_cmd == "unpin":
        try:
            snap = store.get_snapshot(args.id, cfg)
        except store.SnapshotError as e:
            print(str(e))
            return 1
        n = 0
        for rec in store.leases(snap, valid_only=False):
            if rec.get("pid") is None:
                store.release(rec["path"])
                n += 1
        print(f"removed {n} CLI lease(s) from {snap.id}")
        return 0
    return 1


def _version() -> str:
    from . import __version__
    return __version__


if __name__ == "__main__":
    sys.exit(main())
