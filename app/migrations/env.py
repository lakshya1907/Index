"""Alembic environment wired to the application's SQLAlchemy metadata."""
from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool, text

from app.core.config import get_settings
from app.models import Base  # noqa: F401  (imports all models -> populates metadata)

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

config.set_main_option("sqlalchemy.url", get_settings().sync_database_url)
target_metadata = Base.metadata

# Postgres-only full-text search objects that live only in migrations: the ORM
# models stay portable (tests use SQLite), so autogenerate must not offer to drop them.
MIGRATION_ONLY = {("column", "search_vector"), ("index", "ix_chunks_search_vector")}


def include_object(obj, name, type_, reflected, compare_to):
    return not (reflected and (type_, name) in MIGRATION_ONLY)


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata, literal_binds=True, compare_type=True, include_object=include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.", poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        if connection.dialect.name == "postgresql":
            # tenant tables have FORCE ROW LEVEL SECURITY: let data migrations see every row
            connection.execute(text("SELECT set_config('app.rls_bypass', 'on', false)"))
            connection.commit()
        context.configure(
            connection=connection, target_metadata=target_metadata,
            compare_type=True, include_object=include_object,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
