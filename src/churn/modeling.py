"""Treinamento, validação cruzada e avaliação de modelos de churn."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import ID_COLUMN, NUMERIC_FEATURES, prepare_dataset

RANDOM_STATE = 42
TEST_SIZE = 0.25
DEFAULT_THRESHOLD = 0.50


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Cria pré-processamento numérico e categórico dentro do pipeline."""
    numeric = [col for col in NUMERIC_FEATURES if col in feature_columns]
    categorical = [col for col in feature_columns if col not in numeric]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
    )


def build_candidates(feature_columns: list[str]) -> dict[str, Pipeline]:
    """Define baseline e modelos candidatos com estado aleatório reprodutível."""
    candidates: dict[str, Pipeline] = {}
    estimators = {
        "baseline_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    for name, estimator in estimators.items():
        candidates[name] = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_columns)),
                ("classifier", estimator),
            ]
        )
    return candidates


def train_and_evaluate(
    raw: pd.DataFrame,
    reports_dir: str | Path,
    models_dir: str | Path,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
) -> dict[str, Any]:
    """Seleciona por AP em validação cruzada no treino e avalia no holdout uma vez."""
    X, y, customer_ids, quality = prepare_dataset(raw)
    min_class_count = int(y.value_counts().min())
    if min_class_count < 3:
        raise ValueError("São necessárias ao menos três observações em cada classe para validação.")

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X,
        y,
        customer_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    n_splits = min(5, int(y_train.value_counts().min()))
    if n_splits < 2:
        raise ValueError("A amostra de treinamento é pequena demais para validação cruzada.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    candidates = build_candidates(list(X.columns))
    scoring = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "f1": "f1",
    }

    cv_rows: list[dict[str, Any]] = []
    for name, estimator in candidates.items():
        result = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
            error_score="raise",
        )
        cv_rows.append(
            {
                "model": name,
                **{
                    f"{metric}_mean": float(np.mean(result[f"test_{metric}"]))
                    for metric in scoring
                },
                **{
                    f"{metric}_std": float(np.std(result[f"test_{metric}"], ddof=1))
                    for metric in scoring
                },
            }
        )

    cv_results = pd.DataFrame(cv_rows).sort_values(
        ["average_precision_mean", "roc_auc_mean"],
        ascending=False,
        kind="stable",
    )
    eligible = cv_results[cv_results["model"] != "baseline_prior"]
    champion_name = str(eligible.iloc[0]["model"])
    champion = candidates[champion_name]
    champion.fit(X_train, y_train)

    probabilities = champion.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= DEFAULT_THRESHOLD).astype("int8")
    metrics: dict[str, Any] = {
        "selected_model": champion_name,
        "selection_metric": "average_precision",
        "decision_threshold": DEFAULT_THRESHOLD,
        "random_state": random_state,
        "test_size": test_size,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_churn_prevalence": float(y_test.mean()),
        "holdout": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_churn_yes": float(precision_score(y_test, predictions, zero_division=0)),
            "recall_churn_yes": float(recall_score(y_test, predictions, zero_division=0)),
            "f1_churn_yes": float(f1_score(y_test, predictions, zero_division=0)),
            "average_precision": float(average_precision_score(y_test, probabilities)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "brier_score": float(brier_score_loss(y_test, probabilities)),
        },
        "confusion_matrix_labels_no_yes": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
    }
    class_report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["No churn", "Churn"],
        output_dict=True,
        zero_division=0,
    )

    precision, recall, thresholds = precision_recall_curve(y_test, probabilities)
    curve = pd.DataFrame(
        {
            "threshold": np.append(thresholds, np.nan),
            "precision": precision,
            "recall": recall,
        }
    )

    prediction_output = pd.DataFrame(
        {
            ID_COLUMN: ids_test.to_numpy(),
            "churn_real": y_test.to_numpy(),
            "probabilidade_churn": probabilities,
            "churn_previsto_limiar_050": predictions,
        }
    )
    prediction_output["churn_real"] = prediction_output["churn_real"].map(
        {0: "No", 1: "Yes"}
    )
    prediction_output["churn_previsto_limiar_050"] = (
        prediction_output["churn_previsto_limiar_050"].map({0: "No", 1: "Yes"})
    )

    preprocessor = champion.named_steps["preprocessor"]
    classifier = champion.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importance: pd.DataFrame | None = None
    if hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
        importance = pd.DataFrame(
            {"feature": feature_names, "importance": values, "signed_effect": np.nan}
        )
    elif hasattr(classifier, "coef_"):
        values = classifier.coef_[0]
        importance = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": np.abs(values),
                "signed_effect": values,
            }
        )
    if importance is not None:
        importance = importance.sort_values("importance", ascending=False)

    reports = Path(reports_dir)
    models = Path(models_dir)
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    (reports / "data_quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (reports / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (reports / "classification_report.json").write_text(
        json.dumps(class_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cv_results.to_csv(reports / "cross_validation.csv", index=False)
    prediction_output.to_csv(
        reports / "holdout_predictions.csv", index=False, encoding="utf-8"
    )
    curve.to_csv(reports / "precision_recall_curve.csv", index=False)
    if importance is not None:
        importance.to_csv(
            reports / "feature_importance.csv", index=False, encoding="utf-8"
        )
    joblib.dump(
        {
            "pipeline": champion,
            "model_name": champion_name,
            "threshold": DEFAULT_THRESHOLD,
            "feature_columns": list(X.columns),
            "target_mapping": {"No": 0, "Yes": 1},
        },
        models / "churn_model.joblib",
    )
    return {
        "metrics": metrics,
        "cross_validation": cv_results.to_dict(orient="records"),
        "quality": quality,
    }
