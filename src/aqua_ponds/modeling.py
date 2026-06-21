from __future__ import annotations

from datetime import datetime
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from aqua_ponds.config import DEFAULT_THRESHOLD, F1_WEIGHT, RANDOM_STATE, ROC_AUC_WEIGHT
from aqua_ponds.features import SatelliteFeatureEngineer


def log_step(message: str, verbose: bool = True) -> None:
    if verbose:
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {message}", flush=True)


class SoftVotingPipelines:
    """Average probabilities from already-fitted sklearn pipelines."""

    def __init__(self, pipelines: dict[str, Pipeline], weights: dict[str, float]) -> None:
        self.pipelines = pipelines
        total_weight = float(sum(weights.values()))
        if total_weight <= 0:
            raise ValueError("SoftVotingPipelines requires positive weights.")
        self.weights = {name: float(weight) / total_weight for name, weight in weights.items()}
        missing = set(self.weights) - set(self.pipelines)
        if missing:
            raise ValueError(f"Missing pipelines for weights: {sorted(missing)}")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        positive = np.zeros(len(X), dtype=float)
        for name, weight in self.weights.items():
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
                positive += weight * self.pipelines[name].predict_proba(X)[:, 1]
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= DEFAULT_THRESHOLD).astype(int)

    def primary_pipeline(self) -> Pipeline:
        primary_name = max(self.weights, key=self.weights.get)
        return self.pipelines[primary_name]


def challenge_score(
    y_true,
    probabilities,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, float]:
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    f1 = f1_score(y_true, predictions)
    auc = roc_auc_score(y_true, probabilities)
    return {
        "f1": float(f1),
        "roc_auc": float(auc),
        "challenge_score": float(F1_WEIGHT * f1 + ROC_AUC_WEIGHT * auc),
    }


def make_estimator(model_name: str, params: dict[str, Any], random_state: int = RANDOM_STATE, n_jobs: int = -1):
    model_name = model_name.lower()
    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        defaults = {
            "objective": "binary",
            "boosting_type": "gbdt",
            "random_state": random_state,
            "n_jobs": n_jobs,
            "verbosity": -1,
            "subsample_freq": 1,
        }
        defaults.update(params)
        return LGBMClassifier(**defaults)

    if model_name == "xgboost":
        from xgboost import XGBClassifier

        defaults = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "random_state": random_state,
            "n_jobs": n_jobs,
            "verbosity": 0,
        }
        defaults.update(params)
        return XGBClassifier(**defaults)

    raise ValueError(f"Unsupported model name: {model_name}")


def make_pipeline(estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", SatelliteFeatureEngineer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ]
    )


def suggest_params(trial, model_name: str, neg_pos_ratio: float) -> dict[str, Any]:
    model_name = model_name.lower()
    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.16, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 96),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 80),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight",
                max(0.50, neg_pos_ratio * 0.60),
                neg_pos_ratio * 1.60,
            ),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 900),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.18, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 25.0),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 4.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight",
                max(0.50, neg_pos_ratio * 0.60),
                neg_pos_ratio * 1.60,
            ),
        }
    raise ValueError(f"Unsupported model name: {model_name}")


def cross_validate_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    params: dict[str, Any],
    folds: int = 5,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    verbose: bool = False,
    log_prefix: str = "",
) -> tuple[dict[str, float], pd.DataFrame]:
    y = pd.Series(y).reset_index(drop=True)
    X = X.reset_index(drop=True)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)

    oof = np.zeros(len(X), dtype=float)
    fold_rows = []
    prefix = f"{log_prefix} " if log_prefix else ""
    log_step(f"{prefix}{model_name}: starting {folds}-fold cross-validation on {len(X)} rows", verbose)
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y), start=1):
        log_step(
            f"{prefix}{model_name}: fold {fold}/{folds} fitting "
            f"(train={len(train_idx)}, valid={len(valid_idx)})",
            verbose,
        )
        estimator = make_estimator(model_name, params, random_state=random_state + fold, n_jobs=n_jobs)
        pipeline = make_pipeline(estimator)
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        log_step(f"{prefix}{model_name}: fold {fold}/{folds} predicting validation rows", verbose)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
            probabilities = pipeline.predict_proba(X.iloc[valid_idx])[:, 1]
        oof[valid_idx] = probabilities
        row = challenge_score(y.iloc[valid_idx], probabilities)
        row["fold"] = fold
        fold_rows.append(row)
        log_step(
            f"{prefix}{model_name}: fold {fold}/{folds} done "
            f"score={row['challenge_score']:.5f}, f1={row['f1']:.5f}, auc={row['roc_auc']:.5f}",
            verbose,
        )

    overall = challenge_score(y, oof)
    fold_metrics = pd.DataFrame(fold_rows)
    overall.update(
        {
            "folds": folds,
            "model": model_name,
            "fold_f1_mean": float(fold_metrics["f1"].mean()),
            "fold_roc_auc_mean": float(fold_metrics["roc_auc"].mean()),
            "fold_challenge_score_mean": float(fold_metrics["challenge_score"].mean()),
        }
    )
    oof_frame = pd.DataFrame({"label": y, f"{model_name}_oof_probability": oof})
    log_step(
        f"{prefix}{model_name}: cross-validation complete "
        f"score={overall['challenge_score']:.5f}, f1={overall['f1']:.5f}, auc={overall['roc_auc']:.5f}",
        verbose,
    )
    return overall, oof_frame


def tune_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    n_trials: int,
    folds: int,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    verbose: bool = True,
    verbose_folds: bool = False,
):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y = pd.Series(y).reset_index(drop=True)
    neg_pos_ratio = float((y == 0).sum() / max((y == 1).sum(), 1))
    log_step(f"{model_name}: Optuna tuning started ({n_trials} trials, {folds} folds)", verbose)

    def objective(trial):
        trial_label = f"{model_name}: trial {trial.number + 1}/{n_trials}"
        log_step(f"{trial_label} started", verbose)
        params = suggest_params(trial, model_name, neg_pos_ratio)
        metrics, _ = cross_validate_model(
            X=X,
            y=y,
            model_name=model_name,
            params=params,
            folds=folds,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose_folds,
            log_prefix=trial_label,
        )
        trial.set_user_attr("f1", metrics["f1"])
        trial.set_user_attr("roc_auc", metrics["roc_auc"])
        log_step(
            f"{trial_label} complete score={metrics['challenge_score']:.5f}, "
            f"f1={metrics['f1']:.5f}, auc={metrics['roc_auc']:.5f}",
            verbose,
        )
        return metrics["challenge_score"]

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=f"{model_name}_challenge_score")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log_step(
        f"{model_name}: Optuna tuning complete. Best score={study.best_value:.5f} "
        f"from trial {study.best_trial.number + 1}",
        verbose,
    )
    return study.best_params, study


def fit_final_pipeline(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    params: dict[str, Any],
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    verbose: bool = False,
) -> Pipeline:
    log_step(f"{model_name}: fitting final pipeline on {len(X)} rows", verbose)
    estimator = make_estimator(model_name, params, random_state=random_state, n_jobs=n_jobs)
    pipeline = make_pipeline(estimator)
    pipeline.fit(X, y)
    log_step(f"{model_name}: final pipeline fitted", verbose)
    return pipeline


def optimize_oof_blend(
    oof_predictions: pd.DataFrame,
    model_names: list[str],
    step: float = 0.01,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    if len(model_names) != 2:
        raise ValueError("optimize_oof_blend currently supports exactly two models.")

    y_true = oof_predictions["label"].astype(int)
    left, right = model_names
    left_prob = oof_predictions[f"{left}_oof_probability"].astype(float).to_numpy()
    right_prob = oof_predictions[f"{right}_oof_probability"].astype(float).to_numpy()

    best_weights = {left: 1.0, right: 0.0}
    best_probabilities = left_prob
    best_metrics = challenge_score(y_true, left_prob, threshold=threshold)

    grid = np.arange(0.0, 1.0 + step / 2.0, step)
    for left_weight in grid:
        right_weight = 1.0 - left_weight
        probabilities = left_weight * left_prob + right_weight * right_prob
        metrics = challenge_score(y_true, probabilities, threshold=threshold)
        if metrics["challenge_score"] > best_metrics["challenge_score"]:
            best_metrics = metrics
            best_weights = {left: float(left_weight), right: float(right_weight)}
            best_probabilities = probabilities

    best_metrics.update(
        {
            "folds": None,
            "model": "blend_" + "_".join(model_names),
            "fold_f1_mean": None,
            "fold_roc_auc_mean": None,
            "fold_challenge_score_mean": None,
        }
    )
    return best_weights, best_metrics, best_probabilities


def fit_final_ensemble(
    X: pd.DataFrame,
    y: pd.Series,
    best_params_by_model: dict[str, dict[str, Any]],
    weights: dict[str, float],
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    verbose: bool = False,
) -> SoftVotingPipelines:
    pipelines = {
        model_name: fit_final_pipeline(
            X=X,
            y=y,
            model_name=model_name,
            params=best_params_by_model[model_name],
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        for model_name in weights
        if weights[model_name] > 0
    }
    active_weights = {model_name: weight for model_name, weight in weights.items() if weight > 0}
    return SoftVotingPipelines(pipelines=pipelines, weights=active_weights)


def save_pipeline_artifacts(
    pipeline,
    output_dir: Path,
    metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_dir / "best_pipeline.joblib")
    if isinstance(pipeline, Pipeline):
        primary_pipeline = pipeline
    elif hasattr(pipeline, "primary_pipeline"):
        primary_pipeline = pipeline.primary_pipeline()
    else:
        primary_pipeline = None

    if primary_pipeline is not None:
        preprocessor = Pipeline(primary_pipeline.steps[:-1])
    else:
        preprocessor = None
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def predict_submission(
    pipeline: Pipeline,
    test: pd.DataFrame,
    sample_submission: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
        probabilities = pipeline.predict_proba(test)[:, 1]
    submission = sample_submission.copy()
    submission["TargetRAUC"] = probabilities
    submission["TargetF1"] = (probabilities >= threshold).astype(int)
    return submission


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
