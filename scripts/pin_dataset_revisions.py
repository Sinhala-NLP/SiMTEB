#!/usr/bin/env python3

from pathlib import Path


REVISIONS = {
    # Classification
    "src/simteb/tasks/classification/misinformation.py":
        "23de597561f66e0bd7bec960470438153b7d2ecd",

    # Clustering
    "src/simteb/tasks/clustering/nsina.py":
        "d5f743717c6eef3a10caeca9efc932e65cfefd63",

    # Pair classification
    "src/simteb/tasks/pair_classification/sentiment.py":
        "8e2aeb94a541ff7df1743f8cc207d484619408dc",

    # Regression
    "src/simteb/tasks/pair_regression/qe_da.py":
        "1d71568b0019e78b144d0769a83c2bd544b59748",

    "src/simteb/tasks/pair_regression/qe_hter.py":
        "9620dfd66c1cfb9497712725a11e17a9b8014899",

    # STS
    "src/simteb/tasks/sts/musts.py":
        "ceacd71f18048ed08e00222afe58e5475009498a",

    # Bitext mining
    "src/simteb/tasks/bitext_mining/flores.py":
        "a912bfe4640beff24cc146e2a8a26803c6632119",

    "src/simteb/tasks/bitext_mining/tamsipara.py":
        "995f8b8d4d98d1090c6817fdd49259f1fa4cdcab",

    "src/simteb/tasks/bitext_mining/pali_sinhala.py":
        "8f38dd49b08b0f625a5eebdb9bcbc9abc025a930",

    # Retrieval
    "src/simteb/tasks/retrieval/nsina.py":
        "b70742c806006199ac82cdb01b42626f5f1e2bdb",

    "src/simteb/tasks/retrieval/xlsum.py":
        "828ec6f779869feb428db8660d1cbc14f2900a62",

    "src/simteb/tasks/retrieval/m2ds.py":
        "d7fff668330f85a8a2f8bc791129ff1b9e0edf50",

    "src/simteb/tasks/retrieval/sitse.py":
        "d38752cb98f1dce49ce4c9161fdea34cbd8e0ca3",

    # Reranking
    "src/simteb/tasks/reranking/xlsum.py":
        "828ec6f779869feb428db8660d1cbc14f2900a62",

    "src/simteb/tasks/reranking/m2ds.py":
        "d7fff668330f85a8a2f8bc791129ff1b9e0edf50",

    "src/simteb/tasks/reranking/sitse.py":
        "d38752cb98f1dce49ce4c9161fdea34cbd8e0ca3",

    # Multilabel classification
    "src/simteb/tasks/multilabel_classification/salangabhava.py":
        "21a2fc6ca2aadbca1ed1305d3c1e5d9231680407",

    "src/simteb/tasks/multilabel_classification/entity_types.py":
        "7b8ceb46fb876881539ef452860851e004922a65",
}


def update_file(path: Path, revision: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing task file: {path}")

    text = path.read_text(encoding="utf-8")
    original = text

    # Standard TaskMetadata dataset revision form.
    text = text.replace(
        '"revision": "main"',
        f'"revision": "{revision}"',
    )

    # Bidirectional bitext files use a shared constant.
    text = text.replace(
        'DATASET_REVISION = "main"',
        f'DATASET_REVISION = "{revision}"',
    )

    # Handle the comments currently present in the bitext files.
    lines = []

    for line in text.splitlines():
        if line.startswith("DATASET_REVISION = ") and "#" in line:
            line = line.split("#", 1)[0].rstrip()

        lines.append(line)

    text = "\n".join(lines) + "\n"

    if text == original:
        # It may already have been pinned. Check whether the correct
        # revision is present before treating that as an error.
        if revision in original:
            print(f"ALREADY PINNED  {path}")
            return

        raise RuntimeError(
            f"Could not find an unpinned revision in {path}"
        )

    path.write_text(
        text,
        encoding="utf-8",
    )

    print(f"PINNED          {path}")
    print(f"                {revision}")


def main() -> None:
    print()
    print("Pinning SiMTEB dataset revisions")
    print("=" * 60)
    print()

    for filename, revision in REVISIONS.items():
        update_file(
            Path(filename),
            revision,
        )

    print()
    print("=" * 60)
    print(
        f"Pinned {len(REVISIONS)} task-definition files."
    )
    print()


if __name__ == "__main__":
    main()