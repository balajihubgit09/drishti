import pytest
from fastapi.testclient import TestClient

from app import main
from app.context import build_demo_context
from app.main import app
from app.pipeline import run_mission
from app.security import RateLimiter
from app.simulation import generate_demo_mission


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    """Tests must never call external services."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


@pytest.fixture(scope="session")
def ctx():
    return build_demo_context()


@pytest.fixture(scope="session")
def mission(ctx):
    return generate_demo_mission(ctx)


@pytest.fixture(scope="session")
def state(mission, ctx):
    return run_mission(mission, ctx, use_llm=False)


@pytest.fixture()
def client(monkeypatch):
    # Fresh, generous limiter so API tests never trip the per-IP rate limit.
    monkeypatch.setattr(main, "_limiter", RateLimiter(10_000))
    return TestClient(app)
