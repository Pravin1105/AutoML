from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes.datasets import get_app_settings as datasets_get_app_settings
from app.api.routes.runs import get_app_settings as runs_get_app_settings
from app.core.config import Settings
from app.db.session import Base, create_db_engine, get_db
import app.main as main_module
from app.main import app


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test.db"
    return Settings(
        database_url=f"sqlite:///{db_path}",
        artifact_dir=artifact_dir,
        max_upload_mb=1,
        max_rows=1000,
        max_columns=50,
    )


@pytest.fixture()
def db_session(test_settings: Settings) -> Generator[Session, None, None]:
    engine = create_db_engine(test_settings.database_url)
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def client(
    test_settings: Settings,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[TestClient, None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    def override_get_settings() -> Settings:
        return test_settings

    monkeypatch.setattr(main_module, "init_db", lambda: None)
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[datasets_get_app_settings] = override_get_settings
    app.dependency_overrides[runs_get_app_settings] = override_get_settings

    with TestClient(app, raise_server_exceptions=True) as test_client:
        yield test_client

    app.dependency_overrides.clear()
