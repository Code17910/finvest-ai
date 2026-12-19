from unittest.mock import patch, MagicMock

import pytest


@pytest.fixture(autouse=True)
def clear_telegram_config(monkeypatch):
    """Ensure no real Telegram calls happen during tests."""
    monkeypatch.setattr("finvest.config.TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setattr("finvest.config.TELEGRAM_CHAT_ID", "")
    yield


def test_configured_false_when_unset():
    from finvest.alerts.telegram import configured
    assert configured() is False


def test_send_skips_when_not_configured():
    from finvest.alerts.telegram import _send
    assert _send("test") is False


def test_send_returns_true_on_200(monkeypatch):
    monkeypatch.setattr("finvest.config.TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setattr("finvest.config.TELEGRAM_CHAT_ID", "456")
    mock_resp = MagicMock(status_code=200, text="ok")
    with patch("finvest.alerts.telegram.requests.post", return_value=mock_resp):
        from finvest.alerts.telegram import _send
        assert _send("test") is True


def test_send_returns_false_on_non_200(monkeypatch):
    monkeypatch.setattr("finvest.config.TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setattr("finvest.config.TELEGRAM_CHAT_ID", "456")
    mock_resp = MagicMock(status_code=400, text="bad request")
    with patch("finvest.alerts.telegram.requests.post", return_value=mock_resp):
        from finvest.alerts.telegram import _send
        assert _send("test") is False


def test_send_returns_false_on_exception(monkeypatch):
    monkeypatch.setattr("finvest.config.TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setattr("finvest.config.TELEGRAM_CHAT_ID", "456")
    with patch("finvest.alerts.telegram.requests.post", side_effect=Exception("boom")):
        from finvest.alerts.telegram import _send
        assert _send("test") is False


def test_configured_true_when_both_set(monkeypatch):
    monkeypatch.setattr("finvest.config.TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setattr("finvest.config.TELEGRAM_CHAT_ID", "456")
    from finvest.alerts.telegram import configured
    assert configured() is True


def test_configured_false_when_only_token(monkeypatch):
    monkeypatch.setattr("finvest.config.TELEGRAM_BOT_TOKEN", "123:abc")
    from finvest.alerts.telegram import configured
    assert configured() is False