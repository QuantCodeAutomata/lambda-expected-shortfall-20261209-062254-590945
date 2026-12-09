"""Shared fixtures; market-data tests load a reduced slice once and cache it between runs."""

import os

import pandas as pd
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs live QuantX/Massive API keys")


@pytest.fixture(scope="session")
def index_losses(request: pytest.FixtureRequest) -> pd.Series:
    """Daily percent losses of the S&P 500 total-return proxy over a short slice (cached)."""
    if not (os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY")):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    from data.data_loader import load_index_total_return_proxy
    from src import config as C

    path = request.config.cache.mkdir("market_slice") / "index_slice.pkl"
    if path.exists():
        return pd.read_pickle(path)
    close, _ = load_index_total_return_proxy("2018-01-01", "2020-12-31", C.EXP1_TICKER)
    losses = -(close.pct_change().dropna()) * 100.0
    losses.to_pickle(path)
    return losses
