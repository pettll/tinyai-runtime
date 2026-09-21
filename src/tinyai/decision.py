from __future__ import annotations
from dataclasses import dataclass
import math
import re
from typing import Sequence

@dataclass(frozen=True)
class DecisionResult:
    choice: str
    probabilities: dict[str, float]

    @property
    def confidence(self) -> float:
        return self.probabilities[self.choice]

class DecisionModel:
    """Tiny deterministic reference decision model.

    This is a baseline runtime implementation, not a trained SOTA classifier.
    """

    def __init__(self, *, temperature: float = 1.0) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.temperature = temperature

    @staticmethod
    def _features(text: str) -> set[str]:
        normalized = text.lower().strip()
        words = re.findall(r"[a-z0-9_]+", normalized)
        features = set(words)
        features.update(
            normalized[i:i+3]
            for i in range(max(0, len(normalized) - 2))
            if normalized[i:i+3].strip()
        )
        return features

    def predict(self, text: str, choices: Sequence[str]) -> DecisionResult:
        if not text or not text.strip():
            raise ValueError("text must not be empty")
        if not choices:
            raise ValueError("choices must not be empty")
        if len(set(choices)) != len(choices):
            raise ValueError("choices must be unique")

        text_features = self._features(text)
        scores = {}
        for choice in choices:
            cf = self._features(choice)
            scores[choice] = float(len(text_features & cf)) + 0.01 * len(cf)

        maximum = max(scores.values())
        exps = {k: math.exp((v - maximum) / self.temperature) for k, v in scores.items()}
        total = sum(exps.values())
        probabilities = {k: v / total for k, v in exps.items()}
        choice = max(probabilities, key=probabilities.get)
        return DecisionResult(choice, probabilities)

if __name__ == "__main__":
    result = DecisionModel().predict(
        "My card was charged twice.",
        ["billing", "technical support", "sales"],
    )
    print(result)
