from maternal_risk_ai.config.settings import Settings


def test_environment_settings(monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-test-value")
    settings = Settings(_env_file=None)
    assert settings.app_env == "test"
    assert settings.log_level == "DEBUG"
    assert settings.openai_api_key.get_secret_value() == "dummy-test-value"
    assert "dummy-test-value" not in repr(settings)


def test_blank_key_is_optional(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert Settings(_env_file=None).openai_api_key is None
