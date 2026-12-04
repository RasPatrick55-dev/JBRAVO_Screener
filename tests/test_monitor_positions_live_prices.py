import importlib
import os
import sys
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock
import pytest

pytestmark = pytest.mark.alpaca_optional
NOW = datetime(2026, 12, 7, 9, 0, 10, tzinfo=timezone.utc)


class TestMonitorLatestTradePrices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_env = os.environ.copy()
        os.environ["APCA_API_KEY_ID"] = "test_key"
        os.environ["APCA_API_SECRET_KEY"] = "test_secret"
        os.environ["APCA_API_BASE_URL"] = "https://paper-api.alpaca.markets"
        os.environ["APCA_DATA_API_BASE_URL"] = "https://data.alpaca.markets"
        os.environ["ALPACA_DATA_FEED"] = "iex"

        sys.modules.pop("scripts.monitor_positions", None)
        cls.monitor = importlib.import_module("scripts.monitor_positions")

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls._orig_env)
        sys.modules.pop("scripts.monitor_positions", None)

    def test_get_latest_trade_prices(self):
        self.monitor.MONITOR_METRICS["live_price_ok"] = 0
        with mock.patch.object(
            self.monitor.data_client,
            "get_stock_latest_trade",
            return_value={
                "AAPL": SimpleNamespace(price=123.45),
                "MSFT": SimpleNamespace(price="250.1", timestamp=NOW),
            },
        ) as latest_mock, mock.patch.object(self.monitor, 'datetime', SimpleNamespace(now=lambda tz: NOW)):
            # Missing provider timestamps are not live prices.
            prices = self.monitor.get_latest_trade_prices(["AAPL", "MSFT", "GOOG"])

        self.assertEqual(prices, {"MSFT": 250.1})
        self.assertEqual(self.monitor.MONITOR_METRICS.get("live_price_ok"), 1)
        self.assertEqual(latest_mock.call_count, 1)

    def test_overnight_delayed_and_nonfinite_prices_cannot_drive_monitor(self):
        values = {
            'GOOD': SimpleNamespace(price=10, timestamp=NOW),
            'NIGHT': SimpleNamespace(price=12, timestamp=datetime(2026, 12, 7, 8, 59, 59, tzinfo=timezone.utc)),
            'DELAY': SimpleNamespace(price=12, timestamp=datetime(2026, 12, 7, 8, 45, 10, tzinfo=timezone.utc)),
            'NAN': SimpleNamespace(price=float('nan'), timestamp=NOW),
            'INF': SimpleNamespace(price=float('inf'), timestamp=NOW),
            'OTHER': SimpleNamespace(price=12, timestamp=NOW),
        }
        with mock.patch.object(self.monitor.data_client, 'get_stock_latest_trade', return_value=values), \
             mock.patch.object(self.monitor, 'datetime', SimpleNamespace(now=lambda tz: NOW)):
            assert self.monitor.get_latest_trade_prices(['GOOD', 'NIGHT', 'DELAY', 'NAN', 'INF']) == {'GOOD': 10}

    def test_overnight_feed_is_rejected_without_a_provider_request(self):
        with mock.patch.dict(os.environ, {'ALPACA_DATA_FEED': 'overnight'}), \
             mock.patch.object(self.monitor.data_client, 'get_stock_latest_trade') as latest:
            assert self.monitor.get_latest_trade_prices(['PTCT']) == {}
        latest.assert_not_called()
