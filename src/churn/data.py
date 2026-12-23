"""Validação e preparação de dados Telco Customer Churn."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

TARGET = "Churn"
ID_COLUMN = "customerID"
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
REQUIRED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    TARGET,
]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Carrega CSV do Kaggle com customerID preservado como texto."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {file_path}. Execute scripts/01_baixar_dataset.py."
        )
    return pd.read_csv(file_path, dtype={ID_COLUMN: "string"})


def prepare_dataset(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """Valida o esquema e retorna X, y binário, IDs e relatório de qualidade.

    O ID é preservado para rastreabilidade das predições, mas removido de X.
    TotalCharges em branco só é convertido para zero quando tenure também é zero.
    """
    if raw.empty:
        raise ValueError("O dataset está vazio.")

    missing_columns = sorted(set(REQUIRED_COLUMNS).difference(raw.columns))
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing_columns}")

    df = raw[REQUIRED_COLUMNS].copy()
    customer_ids = df[ID_COLUMN].astype("string").str.strip()
    if (
        customer_ids.isna().any()
        or customer_ids.eq("").any()
        or customer_ids.duplicated().any()
    ):
        raise ValueError("customerID contém valores vazios, ausentes ou duplicados após normalização.")
    df[ID_COLUMN] = customer_ids

    target_text = df[TARGET].astype("string").str.strip().str.lower()
    y = target_text.map({"no": 0, "yes": 1})
    if y.isna().any():
        values = sorted(target_text.dropna().unique().tolist())
        raise ValueError(f"Valores inesperados em Churn: {values}")

    for col in ["SeniorCitizen", "tenure", "MonthlyCharges"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"A coluna numérica {col} contém valores ausentes ou inválidos.")

    total_text = df["TotalCharges"].astype("string").str.strip()
    blank_total = total_text.isna() | total_text.eq("")
    total_numeric = pd.to_numeric(total_text, errors="coerce")
    invalid_total = total_numeric.isna() & ~blank_total
    if invalid_total.any():
        examples = total_text.loc[invalid_total].head(5).tolist()
        raise ValueError(
            f"TotalCharges contém valores não numéricos que não são campos em branco: {examples}"
        )
    non_finite = total_numeric.isin([float("inf"), float("-inf")])
    if non_finite.any():
        raise ValueError("TotalCharges contém valores infinitos.")
    missing_total = blank_total
    if missing_total.any():
        tenure_missing_total = df.loc[missing_total, "tenure"]
        if not tenure_missing_total.eq(0).all():
            raise ValueError(
                "TotalCharges possui valores ausentes em clientes com tenure diferente de zero. "
                "Revise o arquivo antes de imputar."
            )
        total_numeric.loc[missing_total] = 0.0
    df["TotalCharges"] = total_numeric

    if not df["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("SeniorCitizen deve conter somente os códigos 0 e 1.")
    if not df["tenure"].mod(1).eq(0).all():
        raise ValueError("tenure deve ser informado em meses inteiros.")
    if (df[NUMERIC_FEATURES] < 0).any().any():
        raise ValueError("Variáveis numéricas de duração/cobrança não podem ser negativas.")

    ids = df[ID_COLUMN].astype("string").reset_index(drop=True)
    X = df.drop(columns=[ID_COLUMN, TARGET]).reset_index(drop=True)
    y = y.astype("int8").reset_index(drop=True)

    categorical_missing = {
        col: int(X[col].isna().sum())
        for col in X.columns
        if col not in NUMERIC_FEATURES
    }
    quality: dict[str, Any] = {
        "rows": int(len(df)),
        "columns_in_source": int(raw.shape[1]),
        "target_distribution": {
            "No": int((y == 0).sum()),
            "Yes": int((y == 1).sum()),
        },
        "churn_rate": float(y.mean()),
        "duplicate_customer_ids": int(raw[ID_COLUMN].duplicated().sum()),
        "totalcharges_missing_before_rule": int(missing_total.sum()),
        "totalcharges_missing_rule": (
            "preenchido com zero somente porque tenure = 0 em todas as linhas afetadas"
            if missing_total.any()
            else "nenhum valor ausente detectado"
        ),
        "categorical_missing_values": categorical_missing,
        "predictor_columns": list(X.columns),
        "excluded_columns": [ID_COLUMN, TARGET],
    }
    return X, y, ids, quality
