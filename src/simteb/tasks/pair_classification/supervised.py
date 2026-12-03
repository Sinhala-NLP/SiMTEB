from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from mteb._create_dataloaders import create_dataloader
from mteb.abstasks import AbsTaskClassification
from mteb.models import EncoderProtocol


class AbsTaskSupervisedPairClassification(AbsTaskClassification):
    """Few-shot supervised classification over two independently embedded texts.

    This is a SiMTEB extension for pair-labelled tasks where the label is *not*
    a binary semantic-similarity judgement.  The embedding model is frozen.

    For a pair (A, B), we encode both texts and build the fixed feature vector
    [u, v, |u-v|, u*v].  A multinomial logistic-regression probe is then fitted
    using the same 8-examples-per-label / 10-experiment convention used by MTEB
    classification.
    """

    sentence1_column_name = "sentence1"
    sentence2_column_name = "sentence2"
    # AbsTaskClassification.evaluate() uses this attribute to decide which
    # columns survive before our custom _evaluate_subset is called.
    input_column_name = ["sentence1", "sentence2"]
    label_column_name = "label"
    samples_per_label = 8
    n_experiments = 10

    @staticmethod
    def _pair_features(embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
        u = np.asarray(embeddings1, dtype=np.float32)
        v = np.asarray(embeddings2, dtype=np.float32)
        return np.concatenate([u, v, np.abs(u - v), u * v], axis=1)

    def _get_content_columns(self):
        # The base classification task assumes that a list-valued
        # input_column_name describes different modalities.  Here both
        # columns are text, so declare that explicitly for statistics/hash
        # calculation.
        return {
            self.sentence1_column_name: "text",
            self.sentence2_column_name: "text",
        }

    def _encode_column(
        self,
        model,
        dataset: Dataset,
        column_name: str,
        *,
        hf_split: str,
        hf_subset: str,
        encode_kwargs: dict[str, Any],
        num_proc: int | None,
    ) -> np.ndarray:
        selected = dataset.select_columns([column_name])
        dataloader = create_dataloader(
            selected,
            task_metadata=self.metadata,
            input_column=column_name,
            num_proc=num_proc,
            **encode_kwargs,
        )
        embeddings = model.encode(
            dataloader,
            task_metadata=self.metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            **encode_kwargs,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def _sample_indices(self, labels: list[int], experiment_num: int) -> list[int]:
        by_label: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            by_label[int(label)].append(idx)

        rng = random.Random(self.seed + experiment_num)
        selected: list[int] = []
        for label in sorted(by_label):
            candidates = by_label[label]
            if len(candidates) < self.samples_per_label:
                raise ValueError(
                    f"Label {label} has only {len(candidates)} examples, but "
                    f"samples_per_label={self.samples_per_label}."
                )
            selected.extend(rng.sample(candidates, self.samples_per_label))
        return selected

    def _evaluate_subset(
        self,
        model,
        data_split: DatasetDict,
        *,
        encode_kwargs,
        hf_split: str,
        hf_subset: str,
        prediction_folder=None,
        num_proc: int | None = None,
        timer,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not isinstance(model, EncoderProtocol):
            raise TypeError("Expected an MTEB encoder model.")

        train = data_split[self.train_split]
        test = data_split[hf_split]

        train_labels = [int(x) for x in train[self.label_column_name]]
        test_labels = np.asarray(test[self.label_column_name], dtype=np.int64)

        experiment_indices = [
            self._sample_indices(train_labels, experiment_num)
            for experiment_num in range(self.n_experiments)
        ]
        union_indices = sorted(set().union(*map(set, experiment_indices)))
        union_train = train.select(union_indices)
        index_to_union = {idx: pos for pos, idx in enumerate(union_indices)}

        with timer("Encoding pair-classification training input 1", split=hf_split, subset=hf_subset):
            train_e1 = self._encode_column(
                model,
                union_train,
                self.sentence1_column_name,
                hf_split=self.train_split,
                hf_subset=hf_subset,
                encode_kwargs=encode_kwargs,
                num_proc=num_proc,
            )
        with timer("Encoding pair-classification training input 2", split=hf_split, subset=hf_subset):
            train_e2 = self._encode_column(
                model,
                union_train,
                self.sentence2_column_name,
                hf_split=self.train_split,
                hf_subset=hf_subset,
                encode_kwargs=encode_kwargs,
                num_proc=num_proc,
            )
        train_features = self._pair_features(train_e1, train_e2)

        with timer("Encoding pair-classification test input 1", split=hf_split, subset=hf_subset):
            test_e1 = self._encode_column(
                model,
                test,
                self.sentence1_column_name,
                hf_split=hf_split,
                hf_subset=hf_subset,
                encode_kwargs=encode_kwargs,
                num_proc=num_proc,
            )
        with timer("Encoding pair-classification test input 2", split=hf_split, subset=hf_subset):
            test_e2 = self._encode_column(
                model,
                test,
                self.sentence2_column_name,
                hf_split=hf_split,
                hf_subset=hf_subset,
                encode_kwargs=encode_kwargs,
                num_proc=num_proc,
            )
        test_features = self._pair_features(test_e1, test_e2)

        per_experiment: list[dict[str, float]] = []
        for experiment_num, selected in enumerate(experiment_indices):
            positions = [index_to_union[i] for i in selected]
            x_train = train_features[positions]
            y_train = np.asarray([train_labels[i] for i in selected], dtype=np.int64)

            clf = LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                random_state=self.seed + experiment_num,
            )
            clf.fit(x_train, y_train)
            pred = clf.predict(test_features)

            per_experiment.append(
                {
                    "accuracy": float(accuracy_score(test_labels, pred)),
                    "f1": float(f1_score(test_labels, pred, average="macro", zero_division=0)),
                    "precision": float(
                        precision_score(test_labels, pred, average="macro", zero_division=0)
                    ),
                    "recall": float(
                        recall_score(test_labels, pred, average="macro", zero_division=0)
                    ),
                }
            )

        keys = ["accuracy", "f1", "precision", "recall"]
        result: dict[str, Any] = {
            key: float(np.mean([score[key] for score in per_experiment])) for key in keys
        }
        result["scores_per_experiment"] = per_experiment
        return result
