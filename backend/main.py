import os
import logging
import threading
from datetime import datetime
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from utils.limiter import limiter
from services.ticker_manager import ensure_ticker_list, start_periodic_ticker_sync

# Import all routers from our routers package
from routers import tickers, ml, news, portfolio, analysis, intraday, desk, suggestions

logger = logging.getLogger("stockiq")

@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_ticker_list()
    if not os.getenv("VERCEL"):
        start_periodic_ticker_sync(interval_hours=48)
    yield

app = FastAPI(
    title="StockIQ Pro API",
    description="Professional Stock Analysis Platform API by Vishesh Sanghvi",
    version="2.4.0",
    lifespan=lifespan
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

raw_origins = os.getenv("ALLOWED_ORIGINS") or os.getenv("ALLOWED_HOSTS") or "*"
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
if os.getenv("ENVIRONMENT", "development") == "development" or not allowed_origins:
    allowed_origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled server error on {request.method} {request.url.path}: {exc}", exc_info=True)
    is_dev = os.getenv("ENVIRONMENT", "development") == "development"
    payload = {
        "error": True,
        "message": "An internal error occurred while processing the request.",
        "path": request.url.path,
    }
    if is_dev:
        payload["detail"] = str(exc)
    return JSONResponse(status_code=500, content=payload)

@app.get("/")
def read_root():
    return {
        "name": "StockIQ Pro API",
        "description": "Professional Stock Analysis Platform API",
        "version": "2.4.0",
        "author": "Vishesh Sanghvi",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "2.4.0",
        "environment": os.getenv("ENVIRONMENT", "development"),
        "using_yf_client": True
    }

app.include_router(tickers.router)
app.include_router(ml.router)
app.include_router(news.router)
app.include_router(portfolio.router)
app.include_router(analysis.router)
app.include_router(intraday.router)
app.include_router(desk.router)
app.include_router(suggestions.router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
