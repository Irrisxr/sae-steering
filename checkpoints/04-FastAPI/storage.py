"""Модель и операции с пользовательскими расчётами."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import JSON, CheckConstraint, String, create_engine, delete, select, update
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class ExperimentRow(Base):
    __tablename__ = "experiments"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'completed', 'failed')", name="experiment_status"
        ),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_version: Mapped[str] = mapped_column(String(64), index=True)
    owner: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16))
    info: Mapped[dict] = mapped_column(JSON)
    prompt_ids: Mapped[list[str]] = mapped_column(JSON)
    metrics: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))


def database_url() -> URL:
    url = os.getenv("DATABASE_URL")
    if url:
        return make_url(url)
    host = os.getenv("POSTGRES_HOST")
    if host:
        return URL.create(
            "postgresql+psycopg",
            username=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            host=host,
            database=os.environ["POSTGRES_DB"],
        )
    path = Path(__file__).resolve().parent / "data/local.sqlite3"
    return URL.create("sqlite", database=str(path))


def make_engine():
    url = database_url()
    if url.get_backend_name() == "sqlite" and url.database not in {None, ":memory:"}:
        Path(url.database).parent.mkdir(parents=True, exist_ok=True)
    return create_engine(url, pool_pre_ping=True)


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]


class ExperimentStore:
    def __init__(self, session: Session):
        self.session = session

    def recover_interrupted(self) -> None:
        self.session.execute(
            update(ExperimentRow).where(ExperimentRow.status == "running")
            .values(status="failed", metrics=None)
        )
        self.session.commit()

    def check(self) -> None:
        self.session.execute(select(ExperimentRow.id).limit(1)).first()

    def list_infos(self, dataset_version: str) -> list:
        return self.session.execute(
            select(ExperimentRow.info, ExperimentRow.status)
            .where(ExperimentRow.dataset_version == dataset_version)
        ).all()

    def get(self, run_id: str, dataset_version: str) -> ExperimentRow | None:
        return self.session.scalar(
            select(ExperimentRow).where(
                ExperimentRow.id == run_id, ExperimentRow.dataset_version == dataset_version
            )
        )

    def insert(
        self, run_id: str, dataset_version: str, owner: str, info: dict, prompt_ids: list[str]
    ) -> None:
        self.session.add(
            ExperimentRow(
                id=run_id, dataset_version=dataset_version, owner=owner, status="running",
                info=info, prompt_ids=prompt_ids,
            )
        )
        self.session.commit()

    def finish(self, run_id: str, metrics: dict | None) -> None:
        self.session.execute(
            update(ExperimentRow)
            .where(ExperimentRow.id == run_id, ExperimentRow.status == "running")
            .values(status="completed" if metrics is not None else "failed", metrics=metrics)
        )
        self.session.commit()

    def delete(self, run_id: str, owner: str, dataset_version: str) -> bool:
        result = self.session.execute(
            delete(ExperimentRow).where(
                ExperimentRow.id == run_id,
                ExperimentRow.owner == owner,
                ExperimentRow.dataset_version == dataset_version,
                ExperimentRow.status != "running",
            )
        )
        self.session.commit()
        return result.rowcount == 1


def get_store(session: SessionDep) -> ExperimentStore:
    return ExperimentStore(session)


StoreDep = Annotated[ExperimentStore, Depends(get_store)]
