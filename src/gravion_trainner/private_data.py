"""Private-data training demo: train on your own data, locally.

A company drops its own labelled documents into a folder on its own
machine. This module trains a Gravion sparse n-gram classifier on
that data entirely locally -- no network calls of any kind -- and
reports honest before/after accuracy on a leakage-clean holdout:
the "before" number is a majority-class baseline that has seen no
training data, the "after" number is the locally trained model on
holdout cases it never trained on.

Honest limits: this is a classifier over answer classes, not a
free-text language model. It routes/classifies company documents
(support tickets, enquiries, internal notes) into the labels the
company provides. It does not generate prose and it does not learn
facts beyond the labels in the supplied data.

Input formats (all local files):
- a folder of subfolders, one subfolder per label, containing
  .txt/.md documents;
- a .jsonl file with {"text": ..., "label": ...} per line;
- a .csv file with text,label columns.

By Priyanshu Kumar Thakur.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Unicode word characters (letters/digits in any script, e.g.
# Devanagari), so non-Latin company documents tokenise instead of
# silently producing an empty feature set.
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
MAX_DOCUMENTS = 50_000
MAX_DOC_BYTES = 1_048_576


class PrivateDataError(RuntimeError):
    """Raised when private training data cannot be loaded or used."""


def _tokens(text: str) -> list[str]:
    # NFC-normalise so the same word written with composed vs
    # decomposed accents (café vs cafe + combining acute, common
    # across operating systems and copy-paste sources) produces the
    # same token instead of two unrelated features.
    normalised = unicodedata.normalize(
        "NFC", unicodedata.normalize("NFC", text).casefold()
    )
    words = _TOKEN.findall(normalised)
    bigrams = [f"{a} {b}" for a, b in zip(words, words[1:])]
    return words + bigrams


def load_private_documents(source: str | Path) -> list[dict[str, str]]:
    """Load labelled documents from a local folder, .jsonl or .csv."""
    path = Path(source)
    documents: list[dict[str, str]] = []
    if path.is_dir():
        for label_dir in sorted(p for p in path.iterdir() if p.is_dir()):
            label = label_dir.name.strip()
            if not label:
                continue
            for doc in sorted(label_dir.iterdir()):
                if doc.suffix.casefold() not in {".txt", ".md"} or not doc.is_file():
                    continue
                if doc.stat().st_size > MAX_DOC_BYTES:
                    raise PrivateDataError(f"document too large: {doc}")
                text = doc.read_text(encoding="utf-8", errors="strict").strip()
                if text:
                    documents.append({"text": text, "label": label})
    elif path.is_file() and path.suffix.casefold() == ".jsonl":
        for number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise PrivateDataError(f"line {number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise PrivateDataError(f"line {number}: record must be an object")
            text, label = record.get("text"), record.get("label")
            if not isinstance(text, str) or not text.strip():
                raise PrivateDataError(f"line {number}: text must be non-empty")
            if not isinstance(label, str) or not label.strip():
                raise PrivateDataError(f"line {number}: label must be non-empty")
            documents.append({"text": text.strip(), "label": label.strip()})
    elif path.is_file() and path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not {"text", "label"} <= set(
                name.strip().casefold() for name in reader.fieldnames
            ):
                raise PrivateDataError("csv must have text,label columns")
            # Normalise header spelling (" Text ", "LABEL") so row
            # lookups below find the columns the check just accepted.
            reader.fieldnames = [
                name.strip().casefold() for name in reader.fieldnames
            ]
            for number, row in enumerate(reader, 2):
                text = (row.get("text") or "").strip()
                label = (row.get("label") or "").strip()
                if not text or not label:
                    raise PrivateDataError(
                        f"line {number}: text and label must be non-empty"
                    )
                documents.append({"text": text, "label": label})
    else:
        raise PrivateDataError(
            "source must be a label-folder directory, .jsonl or .csv file"
        )
    if len(documents) > MAX_DOCUMENTS:
        raise PrivateDataError(f"too many documents (max {MAX_DOCUMENTS})")
    labels = {doc["label"] for doc in documents}
    if len(labels) < 2:
        raise PrivateDataError("need at least two labels to train a classifier")
    per_label = Counter(doc["label"] for doc in documents)
    thin = sorted(label for label, count in per_label.items() if count < 2)
    if thin:
        raise PrivateDataError(
            "each label needs at least 2 documents for a holdout split; "
            f"too few for: {', '.join(thin)}"
        )
    return documents


def _split(
    documents: list[dict[str, str]], holdout_fraction: float, seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]], int]:
    """Deterministic stratified split; near-duplicates never leak.

    A holdout document whose token set is >=0.9 similar to any train
    document moves back to train, so the surviving holdout measures
    generalisation, not memorisation.
    """
    if not 0 < holdout_fraction < 1:
        raise PrivateDataError("holdout_fraction must be between 0 and 1")
    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for doc in documents:
        by_label[doc["label"]].append(doc)
    train: list[dict[str, str]] = []
    holdout: list[dict[str, str]] = []
    for label in sorted(by_label):
        ordered = sorted(
            by_label[label],
            key=lambda d: hashlib.sha256(
                f"{seed}:{label}:{d['text']}".encode()
            ).hexdigest(),
        )
        count = max(1, round(len(ordered) * holdout_fraction))
        count = min(count, len(ordered) - 1)
        holdout.extend(ordered[:count])
        train.extend(ordered[count:])
    train_token_sets = [set(_tokens(d["text"])) for d in train]
    clean_holdout: list[dict[str, str]] = []
    moved = 0
    for doc in holdout:
        tokens = set(_tokens(doc["text"]))
        leaked = any(
            tokens
            and other
            and len(tokens & other) / len(tokens | other) >= 0.9
            for other in train_token_sets
        )
        if leaked:
            train.append(doc)
            moved += 1
        else:
            clean_holdout.append(doc)
    if not clean_holdout:
        raise PrivateDataError(
            "every holdout document leaked against training data; "
            "add more varied documents"
        )
    return train, clean_holdout, moved


class PrivateClassifier:
    """Sparse n-gram naive-Bayes classifier, trained fully locally."""

    def __init__(self) -> None:
        self.label_counts: Counter[str] = Counter()
        self.token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocabulary: set[str] = set()

    def fit(self, documents: list[dict[str, str]]) -> "PrivateClassifier":
        for doc in documents:
            self.label_counts[doc["label"]] += 1
            for token in _tokens(doc["text"]):
                self.token_counts[doc["label"]][token] += 1
                self.vocabulary.add(token)
        return self

    def predict(self, text: str) -> str:
        total = sum(self.label_counts.values())
        if not total:
            raise PrivateDataError(
                "classifier has not been trained; call fit() first"
            )
        vocab = max(1, len(self.vocabulary))
        tokens = _tokens(text) if isinstance(text, str) else []
        if not tokens:
            # Empty or punctuation-only input has no evidence; a
            # silent prior-only label looks like a real routing
            # decision to the caller.
            raise PrivateDataError(
                "text contains no usable words to classify"
            )
        best_label, best_score = "", -math.inf
        for label in sorted(self.label_counts):
            counts = self.token_counts[label]
            denominator = sum(counts.values()) + vocab
            score = math.log(self.label_counts[label] / total)
            for token in tokens:
                score += math.log((counts.get(token, 0) + 1) / denominator)
            if score > best_score:
                best_label, best_score = label, score
        return best_label

    def to_weights(self) -> dict[str, Any]:
        """JSON weights in the Gravion sparse-classifier spirit."""
        return {
            "format": "gravion-private-classifier-v1",
            "labels": sorted(self.label_counts),
            "label_counts": dict(sorted(self.label_counts.items())),
            "token_counts": {
                label: dict(sorted(counts.items()))
                for label, counts in sorted(self.token_counts.items())
            },
            "parameters": sum(
                len(counts) for counts in self.token_counts.values()
            ),
        }


def train_private_demo(
    source: str | Path,
    *,
    holdout_fraction: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Train locally on private data; return before/after report.

    No network access is used anywhere in this path: data is read
    from local files, training is in-process, and the report is a
    plain dict the caller may save locally.
    """
    documents = load_private_documents(source)
    train, holdout, moved = _split(documents, holdout_fraction, seed)
    majority = Counter(d["label"] for d in train).most_common(1)[0][0]
    before_correct = sum(1 for d in holdout if d["label"] == majority)
    model = PrivateClassifier().fit(train)
    predictions = [model.predict(d["text"]) for d in holdout]
    after_correct = sum(
        1 for doc, guess in zip(holdout, predictions) if guess == doc["label"]
    )
    per_label: dict[str, dict[str, Any]] = {}
    for label in sorted({d["label"] for d in holdout}):
        rows = [
            (doc, guess)
            for doc, guess in zip(holdout, predictions)
            if doc["label"] == label
        ]
        per_label[label] = {
            "support": len(rows),
            "correct": sum(1 for doc, guess in rows if guess == label),
        }
        per_label[label]["accuracy"] = round(
            per_label[label]["correct"] / len(rows), 4
        )
    return {
        "demo": "gravion-private-data-training",
        "network_used": False,
        "data_stays_local": True,
        "documents": len(documents),
        "labels": sorted({d["label"] for d in documents}),
        "train_documents": len(train),
        "holdout_documents": len(holdout),
        "leakage_moved_to_train": moved,
        "before": {
            "method": "majority-class baseline (no training)",
            "accuracy": round(before_correct / len(holdout), 4),
        },
        "after": {
            "method": "locally trained Gravion sparse n-gram classifier",
            "accuracy": round(after_correct / len(holdout), 4),
            "per_label": per_label,
        },
        "weights": model.to_weights(),
        "honest_limits": (
            "Classifier over the labels you provide; not a free-text "
            "language model. Quality depends on labelled example count "
            "and variety. Data never leaves this machine in this demo."
        ),
    }
