"""Shared pytest fixtures and auto-generation of JSONL test recordings."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the repo root importable so `core`, `tracker`, `publisher` resolve in tests.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"


def _ensure_fixtures() -> None:
    tpose = FIXTURE_DIR / "tpose.jsonl"
    arm_circle = FIXTURE_DIR / "arm_circle.jsonl"
    if tpose.exists() and arm_circle.exists():
        return
    from tests.generate_fixtures import main as gen

    gen()


@pytest.fixture(scope="session", autouse=True)
def _fixtures() -> None:
    _ensure_fixtures()


@pytest.fixture
def tpose_jsonl() -> Path:
    _ensure_fixtures()
    return FIXTURE_DIR / "tpose.jsonl"


@pytest.fixture
def arm_circle_jsonl() -> Path:
    _ensure_fixtures()
    return FIXTURE_DIR / "arm_circle.jsonl"


@pytest.fixture
def fake_key_state_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """A platform with a key-state source and no Remote Desktop session, on
    every OS: tests of the non-sim hotkey / deadman policy must not depend on
    sys.platform, read the real keyboard or the real session. Key names are
    validated like the real source (hotkey_vk_from_name); every key reads up."""
    import app.main as app_main
    import core.safety as safety_mod

    def key_state(keys: list[str]) -> object:
        if not safety_mod.key_state_supported():  # a test may take it away again
            return None
        for k in keys:
            safety_mod.hotkey_vk_from_name(k)  # unknown name: ValueError, as on Windows
        return lambda _name: False

    monkeypatch.setattr(safety_mod, "key_state_supported", lambda: True)
    monkeypatch.setattr(safety_mod, "platform_key_state", key_state)
    monkeypatch.setattr(safety_mod, "platform_remote_session", lambda: False)
    monkeypatch.setattr(app_main, "key_state_supported", lambda: True)
    monkeypatch.setattr(app_main, "platform_remote_session", lambda: False)
