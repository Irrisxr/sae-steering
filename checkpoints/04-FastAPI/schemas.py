from typing import Annotated, Literal

from fastapi import Body, Query
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints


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
