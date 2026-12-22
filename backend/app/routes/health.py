from fastapi import APIRouter

from app.controllers.health import get_health

router = APIRouter(prefix="/health", tags=["health"])


@router.get("")
def health():
    return get_health()
