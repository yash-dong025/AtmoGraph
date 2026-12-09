from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from neo4j.exceptions import Neo4jError, DriverError
from app.config import get_settings
from app.database.neo4j_connection import db
from app.api.routes import health, graph, explorer, integrations, news, supplier_evidence, live_data
from app.services.live_data_monitor import monitor_from_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    monitor = monitor_from_settings(get_settings())
    app.state.live_data_monitor = monitor
    monitor.start()
    try:
        yield
    finally:
        from starlette.concurrency import run_in_threadpool
        await run_in_threadpool(monitor.stop)
        db.close()


settings = get_settings()
app = FastAPI(
    title=settings.APP_NAME,
    description="Member 1 graph database and integration APIs for AtmoGraph",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)
app.include_router(health.router)
app.include_router(graph.router)
app.include_router(explorer.router)
app.include_router(integrations.router)
app.include_router(news.router)
app.include_router(supplier_evidence.router)
app.include_router(live_data.router)


@app.exception_handler(Neo4jError)
@app.exception_handler(DriverError)
async def graph_unavailable(request, exc):
    return JSONResponse(status_code=503, content={"detail": "Graph database unavailable. Check the local Neo4j service."})
