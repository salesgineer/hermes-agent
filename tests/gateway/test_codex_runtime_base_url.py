"""Gateway wiring for the configured Codex bridge endpoint."""

from types import SimpleNamespace

from gateway import run as gateway_run
from hermes_cli import runtime_provider as rp


def test_gateway_agent_kwargs_use_codex_pool_config_bridge_url(monkeypatch):
    entry = SimpleNamespace(
        access_token="pool-token",
        source="oauth",
        base_url="https://chatgpt.com/backend-api/codex",
    )
    pool = SimpleNamespace(has_credentials=lambda: True, select=lambda: entry)
    monkeypatch.setattr(rp, "resolve_provider", lambda *a, **k: "openai-codex")
    monkeypatch.setattr(
        rp,
        "_get_model_config",
        lambda: {
            "provider": "openai-codex",
            "base_url": "http://chatgpt-bridge:8899/backend-api/codex",
        },
    )
    monkeypatch.setattr(rp, "load_pool", lambda provider: pool)

    kwargs = gateway_run._resolve_runtime_agent_kwargs()

    assert kwargs["base_url"] == "http://chatgpt-bridge:8899/backend-api/codex"
