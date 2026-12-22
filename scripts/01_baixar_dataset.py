#!/usr/bin/env python3
"""Baixa a cópia pública licenciada do Telco Customer Churn, sem token Kaggle."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DESTINO = ROOT / "data" / "raw"
ARQUIVO = DESTINO / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SOURCE_URL = (
    "https://huggingface.co/datasets/labatt28/telco-customer-churn-raw/"
    "resolve/8e0cfde/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)
SOURCE_PAGE = "https://huggingface.co/datasets/labatt28/telco-customer-churn-raw"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    DESTINO.mkdir(parents=True, exist_ok=True)
    temporary = ARQUIVO.with_suffix(".csv.part")
    try:
        response = requests.get(
            SOURCE_URL,
            stream=True,
            timeout=(20, 180),
            headers={"User-Agent": "telco-churn-portfolio/1.0"},
        )
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", "").lower():
            raise ValueError("A fonte retornou HTML em vez do CSV.")
        total = 0
        with temporary.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
                    total += len(chunk)
        if total < 100_000:
            raise ValueError(f"CSV inesperadamente pequeno ({total} bytes).")
        temporary.replace(ARQUIVO)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    import pandas as pd

    frame = pd.read_csv(ARQUIVO, dtype={"customerID": "string"})
    expected = {"customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"}
    missing = sorted(expected.difference(frame.columns))
    if missing:
        ARQUIVO.unlink(missing_ok=True)
        raise ValueError(f"Colunas obrigatórias ausentes na fonte pública: {missing}")
    if len(frame) != 7043:
        raise ValueError(f"Esperadas 7.043 linhas no snapshot Telco; encontradas {len(frame)}.")
    if frame["customerID"].isna().any() or frame["customerID"].duplicated().any():
        raise ValueError("customerID contém valores ausentes ou duplicados.")

    manifest = {
        "dataset": "Telco Customer Churn",
        "source_page": SOURCE_PAGE,
        "source_file": SOURCE_URL,
        "source_revision": "8e0cfde",
        "license": "CC-BY-4.0 (conforme cartão do dataset no Hugging Face)",
        "attribution": "labatt28 — telco-customer-churn-raw (Hugging Face)",
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "size_bytes": int(ARQUIVO.stat().st_size),
        "sha256": sha256(ARQUIVO),
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Cópia pública do arquivo WA_Fn-UseC_-Telco-Customer-Churn.csv; não representa uma operadora brasileira.",
    }
    (DESTINO / "manifesto_telco.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
