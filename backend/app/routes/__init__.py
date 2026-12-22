from fastapi import APIRouter

from app.routes.bike_stands import bike_stands_router
from app.routes.classification import router as classification_router, shapes_router
from app.routes.health import router as health_router
from app.routes.regression import (
    bike_rentals_router,
    router as regression_router,
)

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(classification_router)
api_router.include_router(shapes_router)
api_router.include_router(regression_router)
api_router.include_router(bike_rentals_router)
api_router.include_router(bike_stands_router)
