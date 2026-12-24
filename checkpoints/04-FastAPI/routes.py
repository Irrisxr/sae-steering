from typing import Annotated, get_args

from fastapi import APIRouter, Body, HTTPException, Query

from auth import User, issue_token
from catalog import CatalogDep, calculate_experiment, completed_run, example, find_run, stored_info
from inference import inference
from schemas import (
    AnalysisRequest, Category, Error, ExamplePage, ExperimentPage, ExperimentRead,
    ForwardRead, ForwardRequest, HealthRead, Limit, LoginRequest, Method, Metric, Metrics,
    Offset, PairwiseMetrics, Protocol, RatingsMetrics, Result, ServiceInfo, Status, TokenRead, Tone,
)
from storage import StoreDep


router = APIRouter()

ERRORS = {
    400: "Недоступная конфигурация или незавершённый расчёт",
    401: "Неверные учётные данные или токен",
    403: "Нет прав на удаление эксперимента",
    404: "Эксперимент или пример не найден",
}


def errors(*codes: int):
    return {code: {"model": Error, "description": ERRORS[code]} for code in codes}


@router.get("/info", tags=["Сервис"], summary="Назначение сервиса и модели")
def info(catalog: CatalogDep) -> ServiceInfo:
    data = catalog.data
    return ServiceInfo(
        purpose="Проверить, совпадает ли эффект SAE-фичи с её описанием.",
        model=data.model,
        judge=data.judge,
        sae=data.sae,
        methods=list(get_args(Method)),
        protocols=list(get_args(Protocol)),
        targets=list(data.instructions),
        inference=inference.state,
    )


@router.get(
    "/health", tags=["Сервис"], summary="Готовность каталога и состояние генерации"
)
def health(catalog: CatalogDep, store: StoreDep) -> HealthRead:
    """Проверяет каталог и базу данных. Проверка не загружает веса."""
    store.check()
    return HealthRead(
        status="ok", dataset_version=catalog.data.version, inference=inference.state
    )


@router.post(
    "/auth/token", tags=["Авторизация"], summary="Получить JWT", responses=errors(401)
)
def login(body: LoginRequest) -> TokenRead:
    """Проверяет логин и пароль по хешам Argon2 в API_USERS."""
    return issue_token(body)


@router.get("/experiments", tags=["Эксперименты"], summary="Список запусков")
def list_experiments(
    catalog: CatalogDep,
    store: StoreDep,
    protocol: Protocol | None = None,
    status: Status | None = None,
    dataset_version: str | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> ExperimentPage:
    runs = [run.info for run in catalog.runs.values()]
    runs.extend(stored_info(info, state) for info, state in store.list_infos(catalog.data.version))
    items = [
        run for run in runs
        if (protocol is None or run.protocol == protocol)
        and (status is None or run.status == status)
        and (dataset_version is None or run.dataset_version == dataset_version)
    ]
    items.sort(key=lambda run: run.id)
    return ExperimentPage(total=len(items), items=items[offset : offset + limit])


@router.get(
    "/experiments/{id}/metrics",
    tags=["Эксперименты"],
    summary="Метрики и 95%-е интервалы",
    responses=errors(400, 404),
)
def get_metrics(
    id: str,
    catalog: CatalogDep,
    store: StoreDep,
    target: Tone | None = None,
    method: Method | None = None,
    metric: Metric | None = None,
) -> Metrics:
    """Укажите ratings-06 для баллов или pairs-01 для голосов.
    Фильтры применяются после расчёта. В сравнениях method — оцениваемый метод.
    """
    run = find_run(catalog, store, id)
    result = completed_run(run)
    if method == "steering" and (
        not run.info.steering_targets
        or (target and target not in run.info.steering_targets)
    ):
        raise HTTPException(400, "Для этой выборки нет результатов стиринга.")

    def matches(tone: Tone, name: Method) -> bool:
        return (target is None or target == tone) and (method is None or method == name)

    comparisons = [
        c
        for c in result.comparisons
        if matches(c.target, c.method) and (metric is None or metric == c.metric)
    ]
    if result.protocol == "pairwise":
        return PairwiseMetrics(experiment_id=id, comparisons=comparisons)
    summaries = [
        s.model_copy(
            update={
                "means": [m for m in s.means if metric is None or m.metric == metric]
            }
        )
        for s in result.summaries
        if matches(s.target, s.method)
    ]
    return RatingsMetrics(
        experiment_id=id, summaries=summaries, comparisons=comparisons
    )


@router.get(
    "/models/compare",
    tags=["Сравнение"],
    summary="Сравнить методы на одинаковых запросах",
    responses=errors(400, 404),
)
def compare(
    catalog: CatalogDep,
    store: StoreDep,
    experiment_id: Annotated[str, Query(examples=["ratings-06"])],
    target: Annotated[Tone, Query(examples=["Sadness"])],
    method: Annotated[Method, Query(examples=["steering"])],
    reference: Method = "baseline",
    metric: Metric = "tone",
) -> Result:
    """Для ratings-06 доступны prompting против baseline и steering против baseline
    или prompting для Sadness и Frustration. Для pairs-01 — prompting против baseline.
    Доля предпочтения рассчитана только по согласованным парам.
    """
    result = completed_run(find_run(catalog, store, experiment_id))
    for row in result.comparisons:
        if (row.target, row.metric, row.method, row.reference) == (
            target,
            metric,
            method,
            reference,
        ):
            return row
    raise HTTPException(400, "Для этого тона и протокола нет такой пары методов.")


@router.get(
    "/experiments/{id}/examples",
    tags=["Эксперименты"],
    summary="Тексты ответов и решения судьи",
    responses=errors(400, 404),
)
def examples(
    id: str,
    catalog: CatalogDep,
    store: StoreDep,
    prompt_id: str | None = None,
    target: Tone | None = None,
    limit: Limit = 10,
    offset: Offset = 0,
) -> ExamplePage:
    """Единица выдачи — один запрос и один тон. Например, a2_098 и Frustration."""
    run = find_run(catalog, store, id)
    completed_run(run)
    if prompt_id is not None and prompt_id not in run.ids:
        raise HTTPException(404, "Запрос отсутствует в этой выборке.")
    ids = [prompt_id] if prompt_id is not None else run.ids
    tones = [target] if target else list(catalog.data.instructions)
    keys = [(p, t) for p in ids for t in tones]
    items = [
        example(catalog.data, run.info.protocol, p, t)
        for p, t in keys[offset : offset + limit]
    ]
    return ExamplePage(total=len(keys), items=items)


@router.post(
    "/experiments",
    tags=["Эксперименты"],
    summary="Повторно оценить эффект",
    status_code=201,
    responses=errors(400, 401, 404),
)
def create_experiment(
    body: Annotated[
        AnalysisRequest,
        Body(
            openapi_examples={
                "ratings": {
                    "summary": "Оценки на запросах о путешествиях",
                    "value": {
                        "source_experiment_id": "ratings-06",
                        "category": "travel",
                        "seed": 42,
                        "n_boot": 2000,
                    },
                },
                "pairwise": {
                    "summary": "Голоса по всей выборке",
                    "value": {
                        "source_experiment_id": "pairs-01",
                        "seed": 42,
                        "n_boot": 2000,
                    },
                },
            }
        ),
    ],
    user: User,
    catalog: CatalogDep,
    store: StoreDep,
) -> ExperimentRead:
    """Пересчитывает метрики и интервалы по сохранённым наблюдениям ratings-06
    или pairs-01. Без категории участвуют все 100 тестовых запросов.
    """
    return calculate_experiment(body, user, catalog, store)


@router.delete(
    "/experiments/{id}",
    tags=["Эксперименты"],
    status_code=204,
    summary="Удалить свой расчёт",
    responses=errors(400, 401, 403, 404),
)
def delete_experiment(id: str, user: User, catalog: CatalogDep, store: StoreDep) -> None:
    """Исходные эксперименты защищены от удаления."""
    run = find_run(catalog, store, id)
    if run.owner != user:
        raise HTTPException(403, "Удалять можно только собственные расчёты.")
    if run.info.status == "running":
        raise HTTPException(400, "Дождитесь завершения расчёта.")
    if not store.delete(id, user, catalog.data.version):
        raise HTTPException(404, "Эксперимент не найден.")


@router.post(
    "/forward",
    tags=["Генерация"],
    summary="Сгенерировать ответ Gemma",
    responses=errors(400, 401),
)
def forward(body: ForwardRequest, user: User, catalog: CatalogDep) -> ForwardRead:
    """Для baseline передайте только prompt и method. Для prompting укажите один
    из восьми тонов. Для steering доступны Sadness и Frustration. Нужна CUDA.
    """
    if body.method == "steering" and body.target not in catalog.data.features:
        raise HTTPException(400, "Для этого тона фича не прошла отбор на этапе 05.")
    return inference.generate(body, catalog.data)
