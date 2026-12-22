import os

from dotenv import load_dotenv

load_dotenv()


def _get_bool(value, default=False):
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    def __init__(self):
        self.port = int(os.getenv("PORT", "3000"))
        self.app_env = (
            os.getenv("APP_ENV")
            or os.getenv("ENVIRONMENT")
            or os.getenv("NODE_ENV")
            or "development"
        )
        self.cors_origin = os.getenv("CORS_ORIGIN", "*")
        self.debug = _get_bool(os.getenv("DEBUG"), self.app_env == "development")


settings = Settings()
