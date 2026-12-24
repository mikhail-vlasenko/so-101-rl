"""Shared pytest configuration."""
import pytest


@pytest.fixture(autouse=True)
def _disable_wandb_by_default(monkeypatch):
    """Prevent test runs from uploading to the real W&B dashboard."""
    monkeypatch.setenv("WANDB_MODE", "disabled")
