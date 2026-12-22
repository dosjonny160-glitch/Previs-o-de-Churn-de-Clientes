#!/usr/bin/env python3
"""Baixa o dataset original do Kaggle usando a CLI oficial."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINO = ROOT / "data" / "raw"
ARQUIVO_ESPERADO = DESTINO / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DATASET = "blastchar/telco-customer-churn"


def main() -> None:
    DESTINO.mkdir(parents=True, exist_ok=True)
    if ARQUIVO_ESPERADO.exists():
        print(f"Arquivo já existe: {ARQUIVO_ESPERADO}")
        return
    kaggle_cli = shutil.which("kaggle")
    if kaggle_cli is None:
        raise SystemExit(
            "Kaggle CLI não encontrado. Instale as dependências e configure as credenciais da API."
        )

    comando = [
        kaggle_cli,
        "datasets",
        "download",
        "-d",
        DATASET,
        "-p",
        str(DESTINO),
        "--unzip",
    ]
    try:
        subprocess.run(comando, check=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "Falha no download do Kaggle. Confira a autenticação e os termos de acesso da conta."
        ) from exc

    if not ARQUIVO_ESPERADO.exists():
        arquivos = sorted(p.name for p in DESTINO.glob("*.csv"))
        raise SystemExit(
            f"O arquivo esperado não foi encontrado após o download. CSVs encontrados: {arquivos}"
        )
    print(f"Dataset disponível em: {ARQUIVO_ESPERADO}")


if __name__ == "__main__":
    main()
