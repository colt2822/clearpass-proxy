"""Run the proxy with settings from the environment: python -m clearpass."""

from __future__ import annotations


def main() -> None:
    import uvicorn

    from .config import get_settings
    from .main import app

    settings = get_settings()
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level)


if __name__ == "__main__":
    main()
