"""HTTP-сервис для результатов экспериментов SAE Steering."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import sessionmaker

from routes import router
from schemas import Error
from storage import ExperimentStore, make_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = make_engine()
    try:
        app.state.session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        with app.state.session_factory() as session:
            ExperimentStore(session).recover_interrupted()
        yield
    finally:
        engine.dispose()


app = FastAPI(
    title="SAE Steering",
    version="1.0.0",
    description=(
        "Сравнение тонов ответов Gemma 3 1B-IT. Исходные эксперименты "
        "ratings-06 и pairs-01 читаются из чекпойнта 03. "
        "Пользовательские расчёты хранятся в базе данных. "
        "Для защищённых операций получите JWT через POST /auth/token и "
        "вставьте access_token в Authorize."
    ),
    responses={
        503: {"model": Error, "description": "Данные или компонент сервиса недоступны"}
    },
    lifespan=lifespan,
)


@app.exception_handler(OperationalError)
@app.exception_handler(ProgrammingError)
async def storage_unavailable(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": "База расчётов недоступна."})


app.include_router(router)
