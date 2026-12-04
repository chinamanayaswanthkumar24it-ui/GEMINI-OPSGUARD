"""Small trainable text classifier for task criticality."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

_TRAINING_CSV = Path(__file__).resolve().parents[1] / "data" / "criticality_training.csv"


class CriticalityModel:
    """Learn low, medium, and high criticality labels from labeled examples."""

    def __init__(self, training_file: Path | None = None) -> None:
        self.training_file = training_file or _TRAINING_CSV
        self.pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                )),
                ("classifier", LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                )),
            ]
        )
        self._train()

    def _train(self) -> None:
        import csv

        texts: list[str] = []
        labels: list[str] = []
        with self.training_file.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or {"text", "criticality"} - set(reader.fieldnames):
                raise ValueError(
                    "Criticality training data must contain text and criticality columns."
                )
            for row in reader:
                text = (row.get("text") or "").strip()
                label = (row.get("criticality") or "").strip().lower()
                if text and label in {"low", "medium", "high"}:
                    texts.append(text)
                    labels.append(label)
        if len(texts) < 6 or len(set(labels)) < 3:
            raise ValueError(
                "Criticality training data must contain examples for low, medium, and high."
            )
        self.pipeline.fit(texts, labels)

    def predict(self, record: dict[str, Any]) -> tuple[str, float]:
        text = " ".join(
            f"{key} {value}"
            for key, value in record.items()
            if key not in ("record_id", "classification_source")
        )
        prediction = str(self.pipeline.predict([text])[0])
        probabilities = self.pipeline.predict_proba([text])[0]
        confidence = float(max(probabilities))
        return prediction, confidence
