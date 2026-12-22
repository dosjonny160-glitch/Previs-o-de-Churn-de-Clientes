#!/usr/bin/env python3
"""Executa auditoria, comparação de modelos e avaliação final do holdout."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn.data import load_dataset  # noqa: E402
from churn.modeling import train_and_evaluate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    )
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()

    raw = load_dataset(args.data)
    result = train_and_evaluate(raw, args.reports_dir, args.models_dir)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"Relatórios gravados em: {args.reports_dir}")
    print(f"Modelo gravado em: {args.models_dir / 'churn_model.joblib'}")


if __name__ == "__main__":
    main()
