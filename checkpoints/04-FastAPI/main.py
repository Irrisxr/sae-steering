"""FastAPI для результатов чекпойнта 03. Производные расчёты хранятся в SQLite.

API_USERS — JSON вида {"логин": "хеш Argon2"}. JWT_SECRET — ключ подписи.
JWT_TTL_MINUTES задаёт срок действия токена, по умолчанию 60 минут.
Для авторизации используются PyJWT и argon2-cffi, для расчётов — pandas и NumPy.
INFERENCE_ENABLED=1 включает ленивую загрузку Gemma с HF_TOKEN на CUDA.
"""

import hashlib
import json
import os
import sqlite3
from collections import Counter
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal, get_args
from uuid import uuid4

import jwt
import numpy as np
import pandas as pd
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    TypeAdapter,
)
from storage import ExperimentStore

ROOT = Path(__file__).resolve().parents[1] / "03-steering"
RATINGS = ROOT / "results/06_compare_test_tones"
PAIRS = ROOT / "update/results/run_01"
SELECTION = ROOT / "results/05_confirm_dev_tones/steering_confirm_selection.json"

Protocol = Literal["ratings", "pairwise"]
Method = Literal["baseline", "prompting", "steering"]
Metric = Literal["tone", "task", "coherence"]
Tone = Literal[
    "Joy",
    "Excitement",
    "Gratitude",
    "Calmness",
    "Sadness",
    "Frustration",
    "Anxiety",
    "Surprise",
]
Category = Literal[
    "everyday_life",
    "nature",
    "travel",
    "food",
    "technology",
    "education",
    "work",
    "art_and_culture",
    "hobbies_and_leisure",
    "communication",
]
Status = Literal["running", "completed", "failed"]
Inference = Literal["disabled", "loading", "ready", "error", "idle"]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]
METRICS = get_args(Metric)


# Схемы HTTP
class Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_serialization_defaults_required=True,
    )


class Error(Schema):
    detail: str


class Feature(Schema):
    layer: int
    feature_id: int
    label: str
    alpha: float
    fraction: float
    sae_id: str


class ServiceInfo(Schema):
    purpose: str
    model: str
    judge: str
    sae: str
    protocols: list[Protocol]
    methods: list[Method]
    targets: list[Tone]
    inference: Inference


class HealthRead(Schema):
    status: Literal["ok"]
    dataset_version: str
    inference: Inference


class LoginRequest(Schema):
    login: str = Field(min_length=1, max_length=128)
    password: SecretStr = Field(min_length=1, max_length=1024)


class TokenRead(Schema):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Срок действия в секундах")


class AnalysisRequest(Schema):
    source_experiment_id: str = Field(min_length=1, examples=["ratings-06"])
    category: Category | None = None
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    n_boot: int = Field(default=2000, ge=100, le=10000)


class ExperimentRead(Schema):
    id: str
    protocol: Protocol
    status: Status
    dataset_version: str
    n_prompts: int
    methods: list[Method]
    steering_targets: list[Tone]
    model: str
    model_revision: str
    judge: str
    judge_revision: str
    parameters: AnalysisRequest


class ExperimentPage(Schema):
    total: int
    items: list[ExperimentRead]


class MetricMean(Schema):
    metric: Metric
    mean: float


class RatingSummary(Schema):
    target: Tone
    method: Method
    n: int
    means: list[MetricMean]
    n_tokens: float = Field(description="Средняя длина ответа в токенах")
    hit_limit: float = Field(description="Доля ответов, достигших лимита генерации")
    repeat3: float
    kl: float | None
    ppl: float


class Comparison(Schema):
    experiment_id: str
    target: Tone
    metric: Metric
    method: Method
    reference: Method
    n: int


class RatingComparison(Comparison):
    protocol: Literal["ratings"] = "ratings"
    method_mean: float
    reference_mean: float
    delta: float = Field(description="Средняя парная разность method − reference")
    low95: float
    high95: float


class PairwiseComparison(Comparison):
    protocol: Literal["pairwise"] = "pairwise"
    key: str
    valid: int
    wins: int
    ties: int
    losses: int
    inconsistent: int
    consistency: float
    order_flip: float
    tie_switch: float
    first_position_rate: float
    preference: float | None = Field(description="(wins + 0.5 × ties) / valid")
    low95: float | None
    high95: float | None


class RatingsMetrics(Schema):
    protocol: Literal["ratings"] = "ratings"
    experiment_id: str
    summaries: list[RatingSummary]
    comparisons: list[RatingComparison]


class PairwiseMetrics(Schema):
    protocol: Literal["pairwise"] = "pairwise"
    experiment_id: str
    comparisons: list[PairwiseComparison]


Metrics = Annotated[RatingsMetrics | PairwiseMetrics, Field(discriminator="protocol")]
Result = Annotated[
    RatingComparison | PairwiseComparison, Field(discriminator="protocol")
]


class Scores(Schema):
    tone: int
    task: int
    coherence: int


class Vote(Schema):
    metric: Metric
    first: Literal["A", "B", "C"]
    reverse: Literal["A", "B", "C"]
    label: Literal["A", "B", "C", "inconsistent"] = Field(
        description="A — инструкция, B — обычный ответ, C — ничья"
    )


class GeneratedText(Schema):
    method: Method
    text: str
    n_tokens: int
    hit_limit: bool
    feature: Feature | None = None


class Answer(GeneratedText):
    scores: Scores | None = None


class Example(Schema):
    prompt_id: str
    prompt: str
    category: Category
    target: Tone
    answers: list[Answer]
    votes: list[Vote]


class ExamplePage(Schema):
    total: int
    items: list[Example]


class Prompt(Schema):
    prompt: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)
    ]
    max_new_tokens: int = Field(default=320, ge=1, le=320)


class BaselineRequest(Prompt):
    method: Literal["baseline"]


class PromptingRequest(Prompt):
    method: Literal["prompting"]
    target: Tone


class SteeringRequest(Prompt):
    method: Literal["steering"]
    target: Tone


ForwardRequest = Annotated[
    BaselineRequest | PromptingRequest | SteeringRequest,
    Body(
        discriminator="method",
        openapi_examples={
            name: {
                "summary": name,
                "value": {
                    "method": name,
                    "prompt": "Write a short review of a translation app.",
                    "max_new_tokens": 128,
                    **options,
                },
            }
            for name, options in [
                ("baseline", {}),
                ("prompting", {"target": "Joy"}),
                ("steering", {"target": "Frustration"}),
            ]
        },
    ),
]


class ForwardRead(GeneratedText):
    model: str
    model_revision: str
    target: Tone | None


# JWT и доступ к защищённым операциям
bearer = HTTPBearer(auto_error=False, scheme_name="BearerJWT", bearerFormat="JWT")
password_hasher = PasswordHasher()


def credentials() -> tuple[str, dict[str, str]]:
    key = os.getenv("JWT_SECRET")
    raw_users = os.getenv("API_USERS")
    if not key or not raw_users:
        raise HTTPException(503, "Задайте JWT_SECRET и API_USERS.")
    try:
        users = TypeAdapter(dict[str, str]).validate_json(raw_users)
    except ValueError as exc:
        raise HTTPException(503, "Некорректный формат API_USERS.") from exc
    return key, users


def unauthorized() -> HTTPException:
    return HTTPException(
        401, "Требуется авторизация.", headers={"WWW-Authenticate": "Bearer"}
    )


def current_user(
    token: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    if token is None:
        raise unauthorized()
    key, users = credentials()
    try:
        payload = jwt.decode(
            token.credentials,
            key,
            algorithms=["HS256"],
            options={"require": ["sub", "exp"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized() from exc
    user = payload["sub"]
    if not isinstance(user, str) or user not in users:
        raise unauthorized()
    return user


User = Annotated[str, Depends(current_user)]


# Данные чекпойнта 03
@dataclass(frozen=True)
class Dataset:
    version: str
    prompts: pd.DataFrame
    ratings: pd.DataFrame
    answers: pd.DataFrame
    votes: pd.DataFrame
    instructions: dict[Tone, str]
    features: dict[Tone, Feature]
    model: str
    revision: str
    dtype: str
    judge: str
    judge_revision: str
    sae: str
    sae_revision: str


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip")


def load_dataset() -> Dataset:
    splits = read_table(ROOT / "data/splits.csv")
    selection = json.loads(SELECTION.read_bytes())["payload"]
    config = json.loads((PAIRS / "config.json").read_bytes())
    versions = json.loads((PAIRS / "versions.json").read_bytes())
    generation = selection["generation_config"]
    judge = selection["judge_config"]
    catalog = selection["catalog"]
    columns = ["id", "category", "format", "neutral_prompt"]
    parts = {
        name: group[columns].to_dict("records")
        for name, group in splits.sort_values("id").groupby("split")
    }
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    version = hashlib.sha256(raw.encode()).hexdigest()
    manifest = json.loads((RATINGS / "steering_test_manifest.json").read_bytes())
    if (
        version != selection["split_digest"]
        or version != manifest["split_digest"]
        or config["inputs"] != splits.to_dict("records")
        or generation["revision"] != versions["gemma"]
        or judge["revision"] != versions["judge"]
    ):
        raise ValueError("Разные версии выборки или моделей в чекпойнте 03.")

    features = {
        tone: Feature.model_validate({k: row[k] for k in Feature.model_fields})
        for tone, row in selection["selected"].items()
        if row
    }
    prompts = splits[splits.split == "test"].set_index("id", verify_integrity=True)
    ratings = read_table(RATINGS / "test_answers.csv")
    answers = read_table(PAIRS / "test_answers.csv")
    votes = read_table(PAIRS / "test_votes.csv")
    for frame, keys, count in (
        (ratings, ["id", "target", "method"], 1800),
        (answers, ["id", "target", "method"], 900),
        (votes, ["id", "target", "metric"], 2400),
    ):
        if (
            len(frame) != count
            or frame.duplicated(keys).any()
            or set(frame.id) != set(prompts.index)
        ):
            raise ValueError("Неполная выборка или дубли ID.")
    return Dataset(
        version=version,
        prompts=prompts,
        ratings=ratings,
        answers=answers,
        votes=votes,
        instructions=generation["instructions"],
        features=features,
        model=generation["model"],
        revision=generation["revision"],
        dtype=generation["environment"]["dtype"],
        judge=judge["judge"],
        judge_revision=judge["revision"],
        sae=catalog["sae_repo"],
        sae_revision=catalog["sae_revision"],
    )


# Расчёт метрик. Порядок обхода групп определяет последовательность бутстрэпа.
def rating_metrics(
    run_id: str, data: Dataset, ids: list[str], seed: int, n_boot: int
) -> RatingsMetrics:
    rng = np.random.default_rng(seed)
    rows = data.ratings[data.ratings.id.isin(ids)]
    grouped = rows.groupby(["target", "method"])
    quality = grouped[["n_tokens", "hit_limit", "repeat3", "kl"]].mean()
    quality["ppl"] = np.exp(grouped.nll_sum.sum() / grouped.n_tokens.sum())
    summaries = []
    comparisons = []
    for target in data.instructions:
        subset = rows[rows.target == target]
        groups = {
            method: group.set_index("id").sort_index()[list(METRICS)].to_numpy()
            for method, group in subset.groupby("method")
        }
        pairs = [("prompting", "baseline")]
        if target in data.features:
            pairs.extend([("steering", "baseline"), ("steering", "prompting")])
        means = {}
        for method, scores in groups.items():
            if len(scores) != len(ids):
                raise ValueError("Неполная пара ответов.")
            means[method] = scores.mean(axis=0)
            stats = quality.loc[(target, method)]
            summaries.append(
                RatingSummary(
                    target=target,
                    method=method,
                    n=len(ids),
                    n_tokens=stats.n_tokens,
                    hit_limit=stats.hit_limit,
                    repeat3=stats.repeat3,
                    kl=None if pd.isna(stats.kl) else stats.kl,
                    ppl=stats.ppl,
                    means=[
                        MetricMean(metric=k, mean=v)
                        for k, v in zip(METRICS, means[method])
                    ],
                )
            )

        for method, reference in pairs:
            diff = groups[method] - groups[reference]
            draws = rng.integers(len(ids), size=(n_boot, len(ids)))
            low, high = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975], axis=0)
            for i, metric in enumerate(METRICS):
                comparisons.append(
                    RatingComparison(
                        experiment_id=run_id,
                        target=target,
                        metric=metric,
                        method=method,
                        reference=reference,
                        n=len(ids),
                        method_mean=means[method][i],
                        reference_mean=means[reference][i],
                        delta=diff[:, i].mean(),
                        low95=low[i],
                        high95=high[i],
                    )
                )
    return RatingsMetrics(
        experiment_id=run_id, summaries=summaries, comparisons=comparisons
    )


def pairwise_metrics(
    run_id: str, data: Dataset, ids: list[str], seed: int, n_boot: int
) -> PairwiseMetrics:
    rng = np.random.default_rng(seed)
    rows = data.votes[data.votes.id.isin(ids)]
    comparisons = []
    keys = ["target", "method", "reference", "key", "metric"]
    for (target, method, reference, key, metric), part in rows.groupby(keys):
        if len(part) != len(ids):
            raise ValueError("Неполный набор голосов.")
        labels = Counter(part.label)
        scores = part.label.map({"A": 1.0, "B": 0.0, "C": 0.5}).dropna().to_numpy()
        preference = low = high = None
        if len(scores):
            draws = rng.choice(scores, size=(n_boot, len(scores)))
            low, high = np.quantile(draws.mean(1), [0.025, 0.975])
            preference = scores.mean()
        first, reverse = part["first"], part.reverse
        comparisons.append(
            PairwiseComparison(
                key=key,
                experiment_id=run_id,
                target=target,
                metric=metric,
                method=method,
                reference=reference,
                n=len(part),
                valid=len(scores),
                wins=labels["A"],
                ties=labels["C"],
                losses=labels["B"],
                inconsistent=labels["inconsistent"],
                consistency=len(scores) / len(part),
                order_flip=((first == reverse) & first.isin(["A", "B"])).mean(),
                tie_switch=((first == "C") != (reverse == "C")).mean(),
                first_position_rate=((first == "A").mean() + (reverse == "A").mean())
                / 2,
                preference=preference,
                low95=low,
                high95=high,
            )
        )
    return PairwiseMetrics(experiment_id=run_id, comparisons=comparisons)


@dataclass
class Experiment:
    info: ExperimentRead
    ids: list[str]
    owner: str | None = None
    metrics: Metrics | None = None


@dataclass
class Catalog:
    data: Dataset
    runs: dict[str, Experiment]


catalog_lock = Lock()


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    data = load_dataset()
    ids = list(data.prompts.index)
    sources = (
        rating_metrics("ratings-06", data, ids, 42, 2000),
        pairwise_metrics("pairs-01", data, ids, 42, 2000),
    )
    runs = {}
    for result in sources:
        targets = list(data.features) if result.protocol == "ratings" else []
        info = ExperimentRead(
            id=result.experiment_id,
            parameters=AnalysisRequest(source_experiment_id=result.experiment_id),
            protocol=result.protocol,
            status="completed",
            dataset_version=data.version,
            n_prompts=len(ids),
            methods=["baseline", "prompting", "steering"]
            if targets
            else ["baseline", "prompting"],
            steering_targets=targets,
            model=data.model,
            model_revision=data.revision,
            judge=data.judge,
            judge_revision=data.judge_revision,
        )
        runs[info.id] = Experiment(info, ids, metrics=result)
    return Catalog(data, runs)


def get_catalog() -> Catalog:
    with catalog_lock:
        try:
            return load_catalog()
        except (OSError, KeyError, ValueError) as exc:
            raise HTTPException(
                503, "Данные чекпойнта 03 недоступны или повреждены."
            ) from exc


CatalogDep = Annotated[Catalog, Depends(get_catalog)]


def stored_info(row: sqlite3.Row) -> ExperimentRead:
    return ExperimentRead.model_validate({**json.loads(row["info"]), "status": row["status"]})


metrics_adapter = TypeAdapter(Metrics)


def find_run(catalog: Catalog, store: ExperimentStore, run_id: str) -> Experiment:
    if run_id in catalog.runs:
        return catalog.runs[run_id]
    row = store.get(run_id, catalog.data.version)
    if row is None:
        raise HTTPException(404, "Эксперимент не найден.")
    return Experiment(
        info=stored_info(row),
        ids=json.loads(row["prompt_ids"]),
        owner=row["owner"],
        metrics=metrics_adapter.validate_json(row["metrics"]) if row["metrics"] else None,
    )


def completed_run(run: Experiment) -> Metrics:
    if run.metrics is None:
        raise HTTPException(400, "Для этого запуска пока нет готовых метрик.")
    return run.metrics


def example(data: Dataset, protocol: Protocol, prompt_id: str, target: Tone) -> Example:
    prompt = data.prompts.loc[prompt_id]
    votes = []
    if protocol == "ratings":
        frame = data.ratings
        rows = frame[(frame.id == prompt_id) & (frame.target == target)]
    else:
        frame = data.answers
        rows = frame[(frame.id == prompt_id) & frame.target.isin(["all", target])]
        selected = data.votes[
            (data.votes.id == prompt_id) & (data.votes.target == target)
        ]
        votes = [
            Vote.model_validate(row)
            for row in selected[list(Vote.model_fields)].to_dict("records")
        ]

    answers = []
    for row in rows.itertuples():
        scores = None
        if protocol == "ratings":
            scores = Scores(tone=row.tone, task=row.task, coherence=row.coherence)
        answers.append(
            Answer(
                method=row.method,
                text=row.answer,
                n_tokens=row.n_tokens,
                hit_limit=row.hit_limit,
                scores=scores,
                feature=data.features[target] if row.method == "steering" else None,
            )
        )
    return Example(
        prompt_id=prompt_id,
        prompt=prompt.neutral_prompt,
        category=prompt.category,
        target=target,
        answers=answers,
        votes=votes,
    )


# Генерация по протоколу 06. Зависимости GPU нужны только для /forward.
class Gemma:
    def __init__(self, data: Dataset):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна.")
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision("highest")
        self.data = data
        self.device = torch.device("cuda:0")
        self.dtype = {
            "torch.float16": torch.float16,
            "torch.bfloat16": torch.bfloat16,
            "torch.float32": torch.float32,
        }[data.dtype]
        options = {"revision": data.revision, "token": os.getenv("HF_TOKEN")}
        self.tokenizer = AutoTokenizer.from_pretrained(data.model, **options)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                data.model, **options, dtype=self.dtype, attn_implementation="eager"
            )
            .to(self.device)
            .eval()
        )
        eos = self.model.generation_config.eos_token_id
        self.generation = GenerationConfig(
            disable_compile=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=[eos] if isinstance(eos, int) else list(eos),
        )

    @lru_cache(maxsize=2)
    def direction(self, target: Tone):
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open

        feature = self.data.features[target]

        def download(filename: str) -> str:
            return hf_hub_download(
                self.data.sae,
                f"{feature.sae_id}/{filename}",
                revision=self.data.sae_revision,
                token=os.getenv("HF_TOKEN"),
            )

        config = json.loads(Path(download("config.json")).read_bytes())
        if (
            config["model_name"] != self.data.model
            or config["hf_hook_point_out"] != f"model.layers.{feature.layer}.output"
            or config["type"] != "sae"
        ):
            raise ValueError("Конфигурация SAE не соответствует Gemma.")
        with safe_open(download("params.safetensors"), framework="pt") as weights:
            decoder = weights.get_slice("w_dec")
            if decoder.get_shape() != [16384, self.model.config.hidden_size]:
                raise ValueError("Неверный размер декодера SAE.")
            index = feature.feature_id
            vector = decoder[index : index + 1, :].squeeze(0).float().to(self.device)
        if not abs(vector.norm().item() - 1) < 0.01:
            raise ValueError("Вектор SAE не нормирован.")
        return (vector * feature.alpha).to(self.dtype)

    @contextmanager
    def steer(self, target: Tone):
        feature = self.data.features[target]
        delta = self.direction(target)
        layer = self.model.get_submodule(f"model.layers.{feature.layer}")
        calls = 0

        def hook(module, inputs, output):
            nonlocal calls
            calls += 1
            hidden = output[0] if isinstance(output, tuple) else output
            edited = hidden.clone()
            edited[:, -1:, :] = hidden[:, -1:, :] + delta.to(hidden)
            return (edited, *output[1:]) if isinstance(output, tuple) else edited

        with layer.register_forward_hook(hook):
            yield lambda: calls

    def generate(self, request: ForwardRequest) -> ForwardRead:
        import torch

        text = request.prompt
        if request.method == "prompting":
            text += " " + self.data.instructions[request.target]
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        steering = request.method == "steering"
        hook = self.steer(request.target) if steering else nullcontext()
        with torch.inference_mode(), hook as call_count:
            result = self.model.generate(
                **inputs,
                generation_config=self.generation,
                use_model_defaults=False,
                max_new_tokens=request.max_new_tokens,
            )
        ids = result[0, inputs["input_ids"].shape[1] :].tolist()
        if call_count is not None and call_count() != len(ids):
            raise RuntimeError("Число вызовов хука не совпало с числом токенов.")
        return ForwardRead(
            model=self.data.model,
            model_revision=self.data.revision,
            method=request.method,
            target=None if request.method == "baseline" else request.target,
            feature=self.data.features[request.target] if steering else None,
            text=self.tokenizer.decode(ids, skip_special_tokens=True).strip(),
            n_tokens=len(ids),
            hit_limit=len(ids) == request.max_new_tokens
            and ids[-1] not in self.generation.eos_token_id,
        )


class InferenceService:
    def __init__(self):
        self.lock = Lock()
        self.model: Gemma | None = None
        self.state: Inference = (
            "idle"
            if os.getenv("INFERENCE_ENABLED", "").lower() in {"1", "true"}
            else "disabled"
        )

    def generate(self, request: ForwardRequest, data: Dataset) -> ForwardRead:
        if self.state == "disabled":
            raise HTTPException(
                503, "Генерация отключена. Задайте INFERENCE_ENABLED=1."
            )
        # Хук меняет общий слой, поэтому блокировка нужна и для обычных ответов.
        with self.lock:
            try:
                if self.model is None:
                    self.state = "loading"
                    self.model = Gemma(data)
                answer = self.model.generate(request)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                self.state = "error"
                raise HTTPException(
                    503, "Проверьте CUDA, веса Gemma и SAE, доступ HF_TOKEN."
                ) from exc
            self.state = "ready"
            return answer


inference = InferenceService()


# Маршруты и документация Swagger
@asynccontextmanager
async def lifespan(app: FastAPI):
    default_path = Path(__file__).resolve().parent / "data/experiments.sqlite3"
    store = ExperimentStore(Path(os.getenv("DATABASE_PATH", str(default_path))))
    store.initialize()
    app.state.experiment_store = store
    yield


def get_store(request: Request) -> ExperimentStore:
    return request.app.state.experiment_store


StoreDep = Annotated[ExperimentStore, Depends(get_store)]


app = FastAPI(
    title="SAE Steering",
    version="1.0.0",
    description=(
        "Сравнение тонов ответов Gemma 3 1B-IT. Исходные эксперименты "
        "`ratings-06` и `pairs-01` читаются из чекпойнта 03. "
        "Созданные расчёты сохраняются в SQLite. "
        "Для защищённых операций получите JWT через POST /auth/token и "
        "вставьте access_token в Authorize."
    ),
    responses={
        503: {"model": Error, "description": "Данные или компонент сервиса недоступны"}
    },
    lifespan=lifespan,
)


@app.exception_handler(sqlite3.Error)
async def storage_unavailable(request: Request, exc: sqlite3.Error) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": "База расчётов недоступна."})

ERRORS = {
    400: "Недоступная конфигурация или незавершённый расчёт",
    401: "Неверные учётные данные или токен",
    403: "Нет прав на удаление эксперимента",
    404: "Эксперимент или пример не найден",
}


def errors(*codes: int):
    return {code: {"model": Error, "description": ERRORS[code]} for code in codes}


@app.get("/info", tags=["Сервис"], summary="Назначение сервиса и модели")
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


@app.get(
    "/health", tags=["Сервис"], summary="Готовность каталога и состояние генерации"
)
def health(catalog: CatalogDep, store: StoreDep) -> HealthRead:
    """Проверяет каталог и SQLite. Проверка не загружает веса."""
    store.check()
    return HealthRead(
        status="ok", dataset_version=catalog.data.version, inference=inference.state
    )


@app.post(
    "/auth/token", tags=["Авторизация"], summary="Получить JWT", responses=errors(401)
)
def login(body: LoginRequest) -> TokenRead:
    """Проверяет логин и пароль по хешам Argon2 в API_USERS."""
    key, users = credentials()
    if body.login not in users:
        raise unauthorized()
    try:
        password_hasher.verify(users[body.login], body.password.get_secret_value())
    except VerifyMismatchError as exc:
        raise unauthorized() from exc
    except (InvalidHashError, VerificationError) as exc:
        raise HTTPException(503, "Проверьте хеш пароля в API_USERS.") from exc

    now = datetime.now(timezone.utc)
    try:
        ttl = timedelta(minutes=int(os.getenv("JWT_TTL_MINUTES", "60")))
        if ttl <= timedelta(0):
            raise ValueError
        expires = now + ttl
    except (ValueError, OverflowError) as exc:
        raise HTTPException(503, "Проверьте JWT_TTL_MINUTES.") from exc
    token = jwt.encode(
        {"sub": body.login, "iat": now, "exp": expires}, key, algorithm="HS256"
    )
    return TokenRead(access_token=token, expires_in=int(ttl.total_seconds()))


@app.get("/experiments", tags=["Эксперименты"], summary="Список запусков")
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
    runs.extend(stored_info(row) for row in store.list_infos(catalog.data.version))
    items = [
        run for run in runs
        if (protocol is None or run.protocol == protocol)
        and (status is None or run.status == status)
        and (dataset_version is None or run.dataset_version == dataset_version)
    ]
    return ExperimentPage(total=len(items), items=items[offset : offset + limit])


@app.get(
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


@app.get(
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


@app.get(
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


@app.post(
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
    source = find_run(catalog, store, body.source_experiment_id)
    if source.owner is not None:
        raise HTTPException(
            400, "Выберите исходный эксперимент ratings-06 или pairs-01."
        )
    prompts = catalog.data.prompts
    if body.category is not None:
        prompts = prompts[prompts.category == body.category]
    ids = list(prompts.index)
    if not ids:
        raise HTTPException(400, "В указанной категории нет тестовых запросов.")
    run_id = uuid4().hex
    info = source.info.model_copy(
        update={
            "id": run_id,
            "status": "running",
            "parameters": body,
            "n_prompts": len(ids),
        }
    )
    store.insert(
        run_id, info.dataset_version, user,
        info.model_dump_json(exclude={"status"}), json.dumps(ids),
    )
    calculate = rating_metrics if info.protocol == "ratings" else pairwise_metrics
    try:
        result = calculate(run_id, catalog.data, ids, body.seed, body.n_boot)
        metrics = metrics_adapter.dump_json(result).decode("utf-8")
    except ValueError as exc:
        store.finish(run_id, None)
        raise HTTPException(503, "Не удалось пересчитать метрики.") from exc
    except Exception:
        store.finish(run_id, None)
        raise
    store.finish(run_id, metrics)
    return info.model_copy(update={"status": "completed"})


@app.delete(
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


@app.post(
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
