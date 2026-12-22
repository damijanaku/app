import logging
import time

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.routes import api_router
from app.routes.bike_stands import bike_stands_router
from app.routes.classification import shapes_router
from app.routes.regression import bike_rentals_router

logger = logging.getLogger("uvicorn.error")


def create_app() -> FastAPI:
    app = FastAPI(title="ML Backend", version="1.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            origin.strip()
            for origin in settings.cors_origin.split(",")
            if origin.strip()
        ]
        or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if settings.app_env != "test":
        @app.middleware("http")
        async def request_logger(request: Request, call_next):
            start = time.perf_counter()
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start) * 1000
            logger.info(
                "%s %s -> %s (%.1fms)",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
            )
            return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        message = exc.detail if isinstance(exc.detail, str) else "HTTP error"
        if exc.status_code == 404 and message == "Not Found":
            message = f"Route not found: {request.method} {request.url.path}"
        content = {"status": "error", "message": message}
        if settings.debug and exc.status_code >= 500:
            content["stack"] = repr(exc)
        return JSONResponse(status_code=exc.status_code, content=content)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content=jsonable_encoder(
                {
                    "status": "error",
                    "message": "Invalid request body",
                    "errors": exc.errors(),
                }
            ),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        content = {"status": "error", "message": "Internal server error"}
        if settings.debug:
            content["stack"] = repr(exc)
        return JSONResponse(status_code=500, content=content)

    app.include_router(api_router, prefix="/api")
    # Omogoči tudi javne poti brez predpone /api.
    app.include_router(shapes_router)
    app.include_router(bike_stands_router)
    app.include_router(bike_rentals_router)

    return app


app = create_app()
