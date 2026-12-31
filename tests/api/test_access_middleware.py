"""In-process checks for the shared access policy on both API factories."""

from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gnn.api import rate_limit
from gnn.api.app import create_app as create_runs
from gnn.api.server import create_app as create_jobs


@pytest.fixture(autouse=True)
def isolated_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rate_limit, "_RATE_LIMIT_STATE", OrderedDict())
    monkeypatch.setenv("GNN_RATE_LIMIT", "2")


@pytest.mark.parametrize("factory", [create_jobs, create_runs])
def test_forwarded_headers_do_not_choose_the_quota(
    factory: Callable[[], FastAPI], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GNN_API_KEY", raising=False)
    with TestClient(factory()) as client:
        responses = [
            client.get("/openapi.json", headers={"X-Forwarded-For": address})
            for address in ("192.0.2.1", "192.0.2.2", "192.0.2.3")
        ]
    assert [r.status_code for r in responses] == [200, 200, 429]
    assert responses[-1].json()["error"]["code"] == "rate_limited"
    assert len(rate_limit._RATE_LIMIT_STATE) == 1


def test_idle_peers_expire_without_resetting_a_live_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rate_limit, "_MAX_CLIENTS", 2)
    limited = rate_limit.is_rate_limited
    assert not limited("one", now=0)
    assert not limited("two", now=1)
    assert not limited("one", now=2)
    assert limited("three", now=3)
    assert limited("one", now=4)
    assert not limited("three", now=61)
    assert set(rate_limit._RATE_LIMIT_STATE) == {"one", "three"}
    assert not limited("four", now=122)
    assert set(rate_limit._RATE_LIMIT_STATE) == {"four"}


@pytest.mark.parametrize("factory", [create_jobs, create_runs])
@pytest.mark.parametrize(
    "origin", ["http://localhost:3000", "http://127.0.0.1:8000", "https://[::1]"]
)
def test_preflight_is_public_but_an_actual_request_still_requires_auth(
    factory: Callable[[], FastAPI], origin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GNN_API_KEY", "test-only")
    monkeypatch.setenv("GNN_RATE_LIMIT", "8")
    headers = {"Origin": origin}
    url = "/api/v1/templates"
    with TestClient(factory()) as client:
        response = client.options(
            url,
            headers={
                **headers,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "X-API-Key",
            },
        )
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
        assert client.options(url, headers=headers).status_code == 401
        assert client.get(url, headers=headers).status_code == 401
        response = client.get(url, headers={**headers, "X-API-Key": "test-only"})
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize("factory", [create_jobs, create_runs])
def test_only_loopback_origins_receive_cors_headers(
    factory: Callable[[], FastAPI],
) -> None:
    with TestClient(factory()) as client:
        for origin in ("https://localhost.example:3000", "http://127.0.0.10:8000"):
            response = client.options(
                "/api/v1/health",
                headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
            )
            assert response.status_code == 400
            assert "access-control-allow-origin" not in response.headers


def test_bundled_launchers_preserve_the_socket_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn

    from gnn.api.app import start_server
    from gnn.api.server import run_server
    from gnn.cli.handlers_service import _serve_both

    settings: list[dict[str, Any]] = []

    def record(app: Any, **kwargs: Any) -> None:
        settings.append(kwargs)

    class Configured(Exception):
        pass

    def capture_config(app: Any, **kwargs: Any) -> None:
        record(app, **kwargs)
        if len(settings) == 4:
            raise Configured

    monkeypatch.setattr(uvicorn, "run", record)
    start_server()
    run_server()
    # Stop after both configurations, before either listener can bind.
    monkeypatch.setattr(uvicorn, "Config", capture_config)
    monkeypatch.setattr(uvicorn, "Server", lambda config: None)
    with pytest.raises(Configured):
        _serve_both("127.0.0.1", 8100)
    assert [options["proxy_headers"] for options in settings] == [False] * 4
