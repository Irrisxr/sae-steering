import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, get_args
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import Depends, HTTPException
from pydantic import TypeAdapter

from schemas import (
    AnalysisRequest, Answer, Example, ExperimentRead, Feature, Metric, MetricMean,
    Metrics, PairwiseComparison, PairwiseMetrics, Protocol, RatingComparison,
    RatingSummary, RatingsMetrics, Scores, Tone, Vote,
)
from storage import ExperimentStore


ROOT = Path(__file__).resolve().parents[1] / "03-steering"
RATINGS = ROOT / "results/06_compare_test_tones"
PAIRS = ROOT / "update/results/run_01"
SELECTION = ROOT / "results/05_confirm_dev_tones/steering_confirm_selection.json"
METRICS = get_args(Metric)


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


def stored_info(info: dict, status: str) -> ExperimentRead:
    return ExperimentRead.model_validate({**info, "status": status})


metrics_adapter = TypeAdapter(Metrics)


def find_run(catalog: Catalog, store: ExperimentStore, run_id: str) -> Experiment:
    if run_id in catalog.runs:
        return catalog.runs[run_id]
    row = store.get(run_id, catalog.data.version)
    if row is None:
        raise HTTPException(404, "Эксперимент не найден.")
    return Experiment(
        info=stored_info(row.info, row.status),
        ids=row.prompt_ids,
        owner=row.owner,
        metrics=metrics_adapter.validate_python(row.metrics) if row.metrics is not None else None,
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


def calculate_experiment(body: AnalysisRequest, user: str, catalog: Catalog,
                         store: ExperimentStore) -> ExperimentRead:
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
        info.model_dump(mode="json", exclude={"status"}), ids,
    )
    calculate = rating_metrics if info.protocol == "ratings" else pairwise_metrics
    try:
        result = calculate(run_id, catalog.data, ids, body.seed, body.n_boot)
        metrics = metrics_adapter.dump_python(result, mode="json")
    except ValueError as exc:
        store.finish(run_id, None)
        raise HTTPException(503, "Не удалось пересчитать метрики.") from exc
    except Exception:
        store.finish(run_id, None)
        raise
    store.finish(run_id, metrics)
    return info.model_copy(update={"status": "completed"})
