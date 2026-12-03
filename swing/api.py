"""``/swing`` HTTP API (FastAPI sub-app).

Mounted into the Streamlit server by ``swing/server.py`` so the UI and the API
share one port; it can also run standalone (``uvicorn swing.api:app``).

* JSON by default; ``?format=html`` returns a mobile-friendly HTML view.
* Long-running work runs as a background job; ``GET /swing/jobs/{id}`` reports it.
* Every response includes the disclaimer. No endpoint ever places an order.
"""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Callable, Optional

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from swing import DISCLAIMER, services
from swing.common.logging_setup import setup_logging
from swing.jobs import JobRunner

log = logging.getLogger("swing.api")

def _render(request: Request, template: str, **ctx) -> HTMLResponse:
    from swing.reports.render import render

    base = request.scope.get("root_path", "").rstrip("/")
    return HTMLResponse(render(template, base=base, **ctx))


def create_api(context_factory: Callable[[], services.Context] = services.build_context) -> FastAPI:
    """Build the API. Tests pass a factory that returns a context with fake sources."""
    ctx = context_factory()
    setup_logging(ctx.cfg)
    jobs = JobRunner(ctx.store, int(ctx.cfg["api"]["job_workers"]))
    api = FastAPI(title="Stock Screener — Swing module", description=DISCLAIMER)
    api.state.ctx = ctx
    api.state.jobs = jobs

    def not_ready(exc: services.NotReadyError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"disclaimer": DISCLAIMER, "error": str(exc)})

    @api.get("/")
    def index(request: Request, format: str = "html"):
        last = services.last_update(ctx)
        payload = {"disclaimer": DISCLAIMER, "last_update": last, "survivorship": services.survivorship(ctx)}
        if format == "json":
            return payload
        return _render(request, "index.html", last=last, survivorship=payload["survivorship"])

    @api.post("/update-data")
    def update_data(bhavcopy_full: bool = False, symbols: Optional[str] = None):
        syms = [s.strip().upper() for s in symbols.split(",")] if symbols else None
        job_id = jobs.submit("update-data", lambda: services.update_data(ctx, bhavcopy_full, syms),
                             {"bhavcopy_full": bhavcopy_full, "symbols": syms})
        return JSONResponse(status_code=202, content={"disclaimer": DISCLAIMER, "job_id": job_id,
                                                      "status_url": f"jobs/{job_id}"})

    @api.get("/jobs/{job_id}")
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job id")
        return {"disclaimer": DISCLAIMER, **job}

    @api.get("/quality")
    def quality(request: Request, format: str = "json"):
        try:
            data = services.get_quality(ctx)
        except services.NotReadyError as exc:
            return not_ready(exc)
        if format == "html":
            return _render(request, "quality.html", data=data)
        return data

    @api.get("/universe")
    def universe(request: Request, date_: Optional[date] = Query(default=None, alias="date"), format: str = "json"):
        try:
            data = services.get_universe(ctx, date_)
        except services.NotReadyError as exc:
            return not_ready(exc)
        if format == "html":
            return _render(request, "universe.html", data=data)
        return data

    @api.post("/backtest")
    def backtest(variant: Optional[str] = None, stop: Optional[str] = None, regime: Optional[str] = None,
                 start: Optional[date] = None, end: Optional[date] = None):
        names = variant.split(",") if variant else None
        stops = stop.split(",") if stop else None
        regimes = None if regime is None else [x.strip() == "on" for x in regime.split(",")]
        job_id = jobs.submit("backtest", lambda: services.backtest(ctx, names, stops, regimes, start, end),
                             {"variant": names, "stop": stops, "regime": regimes, "start": start, "end": end})
        return JSONResponse(status_code=202, content={"disclaimer": DISCLAIMER, "job_id": job_id,
                                                      "status_url": f"jobs/{job_id}"})

    @api.get("/backtest")
    def backtest_list():
        return services.backtest_runs(ctx)

    @api.get("/backtest/{run_id}")
    def backtest_get(request: Request, run_id: str, format: str = "json"):
        data = services.backtest_result(ctx, run_id)
        if data is None:
            raise HTTPException(status_code=404, detail="unknown backtest run")
        if format == "html":
            from pathlib import Path as _P

            return HTMLResponse(_P(data["report_path"]).read_text(encoding="utf-8"))
        return data

    @api.post("/momentum")
    def momentum_run(start: Optional[date] = None, end: Optional[date] = None):
        job_id = jobs.submit("momentum", lambda: services.momentum(ctx, True, start, end), {"start": start, "end": end})
        return JSONResponse(status_code=202, content={"disclaimer": DISCLAIMER, "job_id": job_id,
                                                      "status_url": f"jobs/{job_id}"})

    @api.get("/momentum")
    def momentum_get(format: str = "json"):
        try:
            data = services.momentum(ctx)
        except services.NotReadyError as exc:
            return not_ready(exc)
        if format == "html":
            from pathlib import Path as _P

            return HTMLResponse(_P(data["report_path"]).read_text(encoding="utf-8"))
        return data

    @api.post("/train")
    def train_run(force_holdout: bool = False, mode: str = "evaluate"):
        fn = (lambda: services.retrain_now(ctx, "manual (API)")) if mode == "retrain" else \
            (lambda: services.train(ctx, force_holdout))
        job_id = jobs.submit("train", fn, {"force_holdout": force_holdout, "mode": mode})
        return JSONResponse(status_code=202, content={"disclaimer": DISCLAIMER, "job_id": job_id,
                                                      "status_url": f"jobs/{job_id}"})

    @api.get("/models")
    def models_list():
        return services.models(ctx)

    @api.post("/daily")
    def daily_run(force: bool = False, skip_update: bool = False):
        job_id = jobs.submit("daily", lambda: services.daily(ctx, force, skip_update),
                             {"force": force, "skip_update": skip_update})
        return JSONResponse(status_code=202, content={"disclaimer": DISCLAIMER, "job_id": job_id,
                                                      "status_url": f"jobs/{job_id}"})

    @api.get("/shortlist")
    def shortlist(request: Request, format: str = "json"):
        try:
            data = services.shortlist(ctx)
        except services.NotReadyError as exc:
            return not_ready(exc)
        if format == "html":
            return _render(request, "daily.html", data=data)
        return data

    @api.get("/positions")
    def positions_get():
        from swing.pipeline.positions import PositionsError

        try:
            return services.get_positions(ctx)
        except PositionsError as exc:
            return JSONResponse(status_code=422, content={"disclaimer": DISCLAIMER, "error": str(exc)})

    @api.put("/positions")
    def positions_put(rows: list[dict] = Body(...)):
        from swing.pipeline.positions import PositionsError

        try:
            return services.put_positions(ctx, rows)
        except PositionsError as exc:
            return JSONResponse(status_code=422, content={"disclaimer": DISCLAIMER, "error": str(exc)})

    @api.get("/analyze/{symbol}")
    def analyze(request: Request, symbol: str, date_: Optional[date] = Query(default=None, alias="date"),
                format: str = "json"):
        try:
            data = services.analyze(ctx, symbol, date_)
        except services.SymbolNotFoundError as exc:
            return JSONResponse(status_code=404, content={"disclaimer": DISCLAIMER, "error": str(exc),
                                                          "suggestions": exc.suggestions})
        if format == "html":
            return _render(request, "analyze.html", data=data)
        if format == "csv":
            import io

            import pandas as pd
            from fastapi.responses import PlainTextResponse

            buf = io.StringIO()
            pd.DataFrame([{k: v for k, v in s.items() if k != "features"} for s in data["active_setups"]]
                         or [{"symbol": data["symbol"], "active_setups": 0}]).to_csv(buf, index=False)
            return PlainTextResponse(buf.getvalue(), media_type="text/csv")
        return data

    @api.get("/tracking")
    def tracking(request: Request, format: str = "json"):
        data = services.tracking(ctx)
        if format == "html":
            return _render(request, "tracking.html", data=data)
        return data

    @api.get("/paper")
    def paper(request: Request, format: str = "json"):
        data = services.paper(ctx)
        if format == "html":
            return _render(request, "paper.html", data=data)
        return data

    @api.post("/models/{version}/promote")
    def model_promote(version: str):
        try:
            return services.promote_model(ctx, version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @api.post("/models/{version}/rollback")
    def model_rollback(version: str):
        try:
            return services.rollback_model(ctx, version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            return JSONResponse(status_code=409, content={"disclaimer": DISCLAIMER, "error": str(exc)})

    @api.get("/scan")
    def scan(request: Request, date_: Optional[date] = Query(default=None, alias="date"), format: str = "json"):
        try:
            data = services.scan(ctx, date_)
        except services.NotReadyError as exc:
            return not_ready(exc)
        if format == "html":
            return _render(request, "scan.html", data=data)
        return data

    return api


def __getattr__(name: str):
    # ``uvicorn swing.api:app`` — build lazily so importing this module has no side effects
    if name == "app":
        return create_api()
    raise AttributeError(name)
