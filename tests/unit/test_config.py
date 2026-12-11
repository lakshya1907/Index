from app.core.config import Settings


def test_defaults():
    s = Settings()
    assert s.embed_dim == 1536
    assert s.chat_model == "gpt-4o-mini"


def test_cors_csv_parsing():
    s = Settings(cors_origins="http://a.com, http://b.com")
    assert s.cors_origins == ["http://a.com", "http://b.com"]


def test_production_requires_a_real_jwt_secret():
    import pytest
    from pydantic import ValidationError

    from app.core.config import DEV_JWT_SECRET, Settings

    assert len(DEV_JWT_SECRET.encode()) >= 32
    Settings(environment="development", jwt_secret=DEV_JWT_SECRET)  # fine locally
    with pytest.raises(ValidationError):
        Settings(environment="production", jwt_secret=DEV_JWT_SECRET)
    with pytest.raises(ValidationError):
        Settings(environment="production", jwt_secret="short")
    Settings(environment="production", jwt_secret="x" * 40)


def test_plain_database_url_is_split_per_driver(monkeypatch):
    from app.core.config import Settings
    monkeypatch.delenv("SYNC_DATABASE_URL", raising=False)
    s = Settings(_env_file=None, database_url="postgresql://u:p@ep-x.neon.tech/db?sslmode=require&channel_binding=require")
    assert s.database_url == "postgresql+asyncpg://u:p@ep-x.neon.tech/db?ssl=require"
    assert s.sync_database_url == "postgresql+psycopg://u:p@ep-x.neon.tech/db?sslmode=require&channel_binding=require"
    assert Settings(_env_file=None, database_url="postgres://u:p@h:5432/db").database_url == \
        "postgresql+asyncpg://u:p@h:5432/db"


def test_explicit_driver_urls_are_left_alone(monkeypatch):
    from app.core.config import Settings
    s = Settings(_env_file=None, database_url="postgresql+asyncpg://a@h/db",
                 sync_database_url="postgresql+psycopg://b@h/db")
    assert (s.database_url, s.sync_database_url) == ("postgresql+asyncpg://a@h/db", "postgresql+psycopg://b@h/db")


def test_blank_jwt_secret_means_unset():
    import pytest
    from app.core.config import DEV_JWT_SECRET, Settings
    assert Settings(_env_file=None, jwt_secret="").jwt_secret == DEV_JWT_SECRET
    with pytest.raises(ValueError):   # and so a deployment with a blank secret still refuses to start
        Settings(_env_file=None, jwt_secret=" ", environment="production")


def test_hosted_deployment_needs_a_real_secret_even_without_environment(monkeypatch):
    # A Render service created by hand once ran with ENVIRONMENT unset, signing tokens
    # with the public development key. The host's own variables now count as deployed.
    import pytest
    from pydantic import ValidationError

    from app.core.config import DEV_JWT_SECRET, HOSTING_MARKERS, Settings

    for name in HOSTING_MARKERS:
        monkeypatch.delenv(name, raising=False)
    Settings(_env_file=None, jwt_secret=DEV_JWT_SECRET)  # a laptop: fine

    monkeypatch.setenv("RENDER", "true")
    with pytest.raises(ValidationError, match="on RENDER"):
        Settings(_env_file=None, jwt_secret=DEV_JWT_SECRET)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, jwt_secret="short")
    Settings(_env_file=None, jwt_secret="x" * 40)


def test_settings_errors_never_print_the_secrets(monkeypatch):
    import pytest
    from pydantic import ValidationError

    from app.core.config import Settings

    monkeypatch.setenv("RENDER", "true")
    with pytest.raises(ValidationError) as err:
        Settings(_env_file=None, jwt_secret="short", cohere_api_key="cohere-secret-value-123456",
                 database_url="postgresql://user:db-password-abc@host/db")
    text = str(err.value)
    assert "JWT_SECRET must be set" in text
    for secret in ("cohere-secret-value-123456", "db-password-abc", "short"):
        assert secret not in text
