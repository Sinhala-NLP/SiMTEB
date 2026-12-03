#!/usr/bin/env python3

import argparse
import math
import subprocess
import tarfile
from pathlib import Path

from datasets import Dataset, DatasetDict

from simteb.prepare_utils import push_dataset_dict

SOURCE_REPO = "https://github.com/sheffieldnlp/mlqe-pe.git"
TARGET_REPO = "sinhala-nlp/SiMTEB-QE-HTER"


def clone_source(source_dir: Path):
    if source_dir.exists():
        return
    source_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", SOURCE_REPO, str(source_dir)], check=True)


def extract_archives(source_dir: Path):
    extract_root = source_dir / "_simteb_extracted"
    for archive in source_dir.rglob("*.tar.gz"):
        name = str(archive).lower().replace("_", "-")
        if "si-en" not in name:
            continue
        target = extract_root / archive.name.removesuffix(".tar.gz")
        if target.exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(target)


def detect_split(path: Path):
    text = str(path).lower().replace("_", "-")
    if "test20" in text:
        return "test20"
    if "test21" in text:
        return "test21"
    if "train" in text:
        return "train"
    if "dev" in text or "valid" in text:
        return "dev"
    if "test" in text:
        return "test"
    return None


def detect_role(path: Path):
    name = path.name.lower()
    if name.endswith(".src") or name in {"src", "source", "source.txt"}:
        return "src"
    if name.endswith(".mt") or name in {"mt", "mt.txt", "hyp", "hyp.txt"}:
        return "mt"
    if name.endswith(".hter") or name in {"hter", "hter.txt"}:
        return "hter"
    return None


def discover(source_dir: Path):
    found = {split: {role: [] for role in ("src", "mt", "hter")} for split in ("train", "dev", "test20", "test21", "test")}
    for path in source_dir.rglob("*"):
        if not path.is_file():
            continue
        normal = str(path).lower().replace("_", "-")
        if "si-en" not in normal:
            continue
        split, role = detect_split(path), detect_role(path)
        if split and role:
            found[split][role].append(path)
    for split, roles in found.items():
        if any(roles.values()):
            print(split)
            for role, paths in roles.items():
                print(" ", role, [str(p) for p in paths])
    return found


def choose(found, split, role):
    paths = found[split][role]
    if len(paths) != 1:
        raise RuntimeError(f"Expected exactly one {split}/{role} file, found {paths}")
    return paths[0]


def read_lines(path: Path):
    return path.read_text(encoding="utf-8").splitlines()


def build(src: Path, mt: Path, hter: Path):
    sources, hypotheses, scores_raw = read_lines(src), read_lines(mt), read_lines(hter)
    if not (len(sources) == len(hypotheses) == len(scores_raw)):
        raise RuntimeError(f"Length mismatch: {src}, {mt}, {hter}")
    rows = []
    for source, hypothesis, score_raw in zip(sources, hypotheses, scores_raw, strict=True):
        score = float(score_raw.strip())
        if not math.isfinite(score) or score < 0:
            raise ValueError(f"Invalid HTER: {score_raw!r}")
        source, hypothesis = source.strip(), hypothesis.strip()
        if source and hypothesis:
            rows.append({"sentence1": source, "sentence2": hypothesis, "score": score})
    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path("data/raw/mlqe-pe"))
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    clone_source(args.source_dir)
    extract_archives(args.source_dir)
    found = discover(args.source_dir)

    test_name = "test20" if all(found["test20"][r] for r in ("src", "mt", "hter")) else "test"
    mapping = {"train": "train", "dev": "validation", test_name: "test"}
    prepared = DatasetDict()
    for original, hf_split in mapping.items():
        prepared[hf_split] = build(
            choose(found, original, "src"),
            choose(found, original, "mt"),
            choose(found, original, "hter"),
        )
        scores = prepared[hf_split]["score"]
        print(hf_split, len(scores), "min", min(scores), "max", max(scores))

    print("Example:", ascii(prepared["train"][0]))
    if args.dry_run:
        return
    push_dataset_dict(prepared, args.repo_id)


if __name__ == "__main__":
    main()
