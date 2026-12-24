"""Небольшой синтетический набор для HTTP-тестов."""

from typing import get_args

import pandas as pd

from catalog import Dataset
from schemas import Feature, Metric, Tone


def sample_dataset() -> Dataset:
    ids = ["test-trip-1", "test-trip-2", "test-work-1"]
    prompts = pd.DataFrame(
        {
            "category": ["travel", "travel", "work"],
            "neutral_prompt": ["Describe a train.", "Describe a trip.", "Describe an office."],
        },
        index=ids,
    )
    targets = get_args(Tone)
    ratings = []
    answers = []
    votes = []
    for prompt_id in ids:
        answers.append({
            "id": prompt_id, "target": "all", "method": "baseline",
            "answer": "Baseline example", "n_tokens": 2, "hit_limit": False,
        })
        for target in targets:
            methods = ["baseline", "prompting"]
            if target == "Sadness":
                methods.append("steering")
            for score, method in enumerate(methods, start=1):
                ratings.append({
                    "id": prompt_id, "target": target, "method": method,
                    "answer": f"{method} example", "n_tokens": 2, "hit_limit": False,
                    "repeat3": 0.0, "kl": 0.5 if method == "steering" else None,
                    "nll_sum": 2.0, "tone": score, "task": 2, "coherence": 2,
                })
            answers.append({
                "id": prompt_id, "target": target, "method": "prompting",
                "answer": "Prompting example", "n_tokens": 2, "hit_limit": False,
            })
            for metric in get_args(Metric):
                votes.append({
                    "id": prompt_id, "target": target, "metric": metric,
                    "method": "prompting", "reference": "baseline", "key": "prompting_vs_baseline",
                    "first": "A", "reverse": "B", "label": "A",
                })

    return Dataset(
        version="a" * 64, prompts=prompts, ratings=pd.DataFrame(ratings),
        answers=pd.DataFrame(answers), votes=pd.DataFrame(votes),
        instructions={tone: f"Use the {tone} tone." for tone in targets},
        features={"Sadness": Feature(layer=13, feature_id=1, label="test feature",
                                     alpha=1, fraction=0.1, sae_id="test-sae")},
        model="fixture/model", revision="fixture-revision", dtype="torch.float16",
        judge="fixture/judge", judge_revision="fixture-judge-revision",
        sae="fixture/sae", sae_revision="fixture-sae-revision",
    )
