from __future__ import annotations

from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from mteb._create_dataloaders import create_dataloader
from mteb.abstasks import AbsTaskRegression
from mteb.models import EncoderProtocol


class AbsTaskPairRegression(AbsTaskRegression):
    """SiMTEB pair regression over frozen embeddings.

    Inputs A and B are independently embedded.  A fixed pair representation
    [u, v, |u-v|, u*v] is fed to a Ridge regression probe.

    To mirror MTEB's supervised Regression protocol, the probe uses at most
    2,048 labelled training pairs and is repeated over 10 random/stratified
    samples.  The embedding model itself is never updated.
    """

    sentence1_column_name = "sentence1"
    sentence2_column_name = "sentence2"
    input_column_name = ["sentence1", "sentence2"]
    label_column_name = "score"
    train_split = "train"
    n_samples = 2048
    n_experiments = 10
    ridge_alpha = 1.0

    @staticmethod
    def _pair_features(embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
        u = np.asarray(embeddings1, dtype=np.float32)
        v = np.asarray(embeddings2, dtype=np.float32)
        return np.concatenate([u, v, np.abs(u - v), u * v], axis=1)

    def _get_content_columns(self):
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

    def _sample_indices(self, scores: np.ndarray, experiment_num: int) -> np.ndarray:
        n = len(scores)
        if n <= self.n_samples:
            return np.arange(n)

        # Quantile bins give a regression analogue of stratified sampling.
        quantiles = np.quantile(scores, np.linspace(0.0, 1.0, 11))
        quantiles = np.unique(quantiles)
        if len(quantiles) <= 2:
            rng = np.random.default_rng(self.seed + experiment_num)
            return np.sort(rng.choice(n, size=self.n_samples, replace=False))

        bins = np.digitize(scores, quantiles[1:-1], right=True)
        indices = np.arange(n)
        try:
            selected, _ = train_test_split(
                indices,
                train_size=self.n_samples,
                random_state=self.seed + experiment_num,
                stratify=bins,
            )
            return np.sort(selected)
        except ValueError:
            rng = np.random.default_rng(self.seed + experiment_num)
            return np.sort(rng.choice(n, size=self.n_samples, replace=False))

    @staticmethod
    def _safe_corr(func, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        try:
            value = func(y_true, y_pred).statistic
        except AttributeError:
            value = func(y_true, y_pred)[0]
        if value is None or not np.isfinite(value):
            return 0.0
        return float(value)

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
        y_train_all = np.asarray(train[self.label_column_name], dtype=np.float64)
        y_test = np.asarray(test[self.label_column_name], dtype=np.float64)

        experiment_indices = [
            self._sample_indices(y_train_all, experiment_num)
            for experiment_num in range(self.n_experiments)
        ]
        union_indices = np.unique(np.concatenate(experiment_indices))
        union_train = train.select(union_indices.tolist())
        index_to_union = {int(idx): pos for pos, idx in enumerate(union_indices.tolist())}

        with timer("Encoding pair-regression training input 1", split=hf_split, subset=hf_subset):
            train_e1 = self._encode_column(
                model,
                union_train,
                self.sentence1_column_name,
                hf_split=self.train_split,
                hf_subset=hf_subset,
                encode_kwargs=encode_kwargs,
                num_proc=num_proc,
            )
        with timer("Encoding pair-regression training input 2", split=hf_split, subset=hf_subset):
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

        with timer("Encoding pair-regression test input 1", split=hf_split, subset=hf_subset):
            test_e1 = self._encode_column(
                model,
                test,
                self.sentence1_column_name,
                hf_split=hf_split,
                hf_subset=hf_subset,
                encode_kwargs=encode_kwargs,
                num_proc=num_proc,
            )
        with timer("Encoding pair-regression test input 2", split=hf_split, subset=hf_subset):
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
        for selected in experiment_indices:
            positions = [index_to_union[int(idx)] for idx in selected]
            x_train = train_features[positions]
            y_train = y_train_all[selected]

            reg = Ridge(alpha=self.ridge_alpha, solver="lsqr")
            reg.fit(x_train, y_train)
            pred = reg.predict(test_features)

            mse = float(mean_squared_error(y_test, pred))
            per_experiment.append(
                {
                    "pearson": self._safe_corr(pearsonr, y_test, pred),
                    "spearman": self._safe_corr(spearmanr, y_test, pred),
                    "mae": float(mean_absolute_error(y_test, pred)),
                    "mse": mse,
                    "rmse": float(np.sqrt(mse)),
                    "r2": float(r2_score(y_test, pred)),
                }
            )

        keys = ["pearson", "spearman", "mae", "mse", "rmse", "r2"]
        result: dict[str, Any] = {
            key: float(np.mean([score[key] for score in per_experiment])) for key in keys
        }
        result["scores_per_experiment"] = per_experiment
        return result
