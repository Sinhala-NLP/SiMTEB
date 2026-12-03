#!/usr/bin/env python3

import argparse
import ast
import re
from collections import Counter

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer

from simteb.prepare_utils import push_dataset_dict

SOURCE_REPO = "lakshani005/SalAngaBhava"
TARGET_REPO = "sinhala-nlp/SiMTEB-SalAngaBhava"


def _normalise_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(key).strip().lower()).strip("_")


def _get(row, *names):
    by_norm = {_normalise_key(k): v for k, v in row.items()}
    for name in names:
        key = _normalise_key(name)
        if key in by_norm:
            return by_norm[key]
    return None


def _clean_field(value) -> str:
    if value is None:
        return ""
    return str(value).strip().strip("'\"")


def parse_aspects(value) -> list[str]:
    """Extract the aspect/category field (a) from (t, a, o, s) quadruples."""
    if value is None:
        return []
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "nan"}:
        return []

    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, tuple) and len(parsed) >= 4 and not isinstance(parsed[0], (list, tuple)):
            parsed = [parsed]
        if isinstance(parsed, (list, tuple)):
            aspects = []
            for item in parsed:
                if isinstance(item, (list, tuple)) and len(item) >= 4:
                    aspect = _clean_field(item[1])
                    if aspect:
                        aspects.append(aspect)
            if aspects:
                return sorted(set(aspects))
    except (ValueError, SyntaxError):
        pass

    aspects = []
    for body in re.findall(r"\(([^()]*)\)", text):
        parts = [part.strip() for part in body.split(",")]
        if len(parts) >= 4:
            aspect = _clean_field(parts[1])
            if aspect:
                aspects.append(aspect)
    return sorted(set(aspects))


def sinhala_script_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    sinhala = sum(1 for ch in letters if "\u0D80" <= ch <= "\u0DFF")
    return sinhala / len(letters)


def is_native_sinhala(row, text: str, min_ratio: float) -> bool:
    """Keep native Sinhala-script reviews and exclude romanised/code-mixed rows."""
    review_type = _get(row, "review type", "review_type", "type")
    if review_type is not None:
        value = str(review_type).strip().lower()
        if "roman" in value or "code" in value or "english" in value:
            return False
        if "pure" in value and "sinhala" in value:
            return True
    return sinhala_script_ratio(text) >= min_ratio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--min-label-count", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-sinhala-ratio",
        type=float,
        default=0.80,
        help="Fallback Sinhala-script proportion when review-type metadata is unavailable.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset(SOURCE_REPO, split="train")
    rows = []
    dropped_non_native = 0

    for row in raw:
        labels = parse_aspects(
            _get(row, "aspect sentiment annotation", "aspect_sentiment_annotation")
        )
        text = str(_get(row, "cleaned review", "cleaned_review", "review") or "").strip()
        if not text or not labels:
            continue
        if not is_native_sinhala(row, text, args.min_sinhala_ratio):
            dropped_non_native += 1
            continue
        rows.append({"text": text, "label": labels})

    print("Native-Sinhala rows with parseable aspect annotations:", len(rows))
    print("Romanised/code-mixed rows excluded:", dropped_non_native)

    label_counts = Counter(label for row in rows for label in row["label"])
    keep = {label for label, count in label_counts.items() if count >= args.min_label_count}
    rows = [
        {"text": row["text"], "label": sorted(label for label in row["label"] if label in keep)}
        for row in rows
    ]
    rows = [row for row in rows if row["label"]]

    # Deduplicate exact review text. Conflicting multilabel annotations are merged.
    by_text = {}
    for row in rows:
        by_text.setdefault(row["text"], set()).update(row["label"])
    rows = [
        {"text": text, "label": sorted(labels)}
        for text, labels in by_text.items()
    ]

    print("Rows after rare-label filtering/deduplication:", len(rows))
    print("Labels kept:", len(keep), sorted((label, label_counts[label]) for label in keep))

    labels = [row["label"] for row in rows]
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(labels)
    x = np.arange(len(rows)).reshape(-1, 1)
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=args.test_size,
        random_state=args.seed,
    )
    train_idx, test_idx = next(splitter.split(x, y))

    train = Dataset.from_list([rows[int(i)] for i in train_idx])
    test = Dataset.from_list([rows[int(i)] for i in test_idx])
    prepared = DatasetDict({"train": train, "test": test})

    print(prepared)
    print("Example:", ascii(train[0]))
    print("Exact train/test overlap:", len(set(train["text"]) & set(test["text"])))
    for split_name, split in prepared.items():
        counts = Counter(label for labels_ in split["label"] for label in labels_)
        print(split_name, len(split), "label counts", dict(sorted(counts.items())))

    if args.dry_run:
        return
    push_dataset_dict(prepared, args.repo_id)


if __name__ == "__main__":
    main()
