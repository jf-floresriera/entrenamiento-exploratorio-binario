"""Tabla S6 (Etapa 3): clasificación a nivel de lesión de los seis modelos.

Lee results/etapa3/etapa3.json ("principal_30img": 30 imágenes de prueba,
795 lesiones de referencia, 26 hojas) y escribe
results/etapa3/TableS6_lesion_level.csv.

- Exactitud = lesiones bien clasificadas / todas las lesiones de referencia,
  con su IC 95 % (bootstrap de hojas, 5.000 réplicas) tal como está en el JSON.
- Recall por clase y macro-F1 (media sin ponderar de los F1 por clase).
- Las lesiones sin píxeles predichos ("no detectadas") cuentan como error.

Uso:
    python scripts/tabla_s6_etapa3.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "etapa3" / "etapa3.json"
OUT = ROOT / "results" / "etapa3" / "TableS6_lesion_level.csv"

CLASSES = ["TS", "CR", "FAW"]


def metrics(cm):
    """cm: filas = clase de referencia (TS, CR, FAW);
    columnas = [no detectada, TS, CR, FAW]."""
    cm = np.asarray(cm, dtype=float)
    pred = cm[:, 1:]
    tp = np.diag(pred)
    support = cm.sum(axis=1)
    predicted = pred.sum(axis=0)
    recall = tp / support
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        "recall": recall,
        "macro_f1": f1.mean(),
        "undetected_pct": 100 * cm[:, 0].sum() / cm.sum(),
        "accuracy": tp.sum() / cm.sum(),
    }


def main():
    data = json.loads(SRC.read_text(encoding="utf-8"))["principal_30img"]
    mats, acc_ci = data["matrices"], data["lesion"]["media"]
    rows = []
    for model, cm in mats.items():
        m = metrics(cm)
        acc, lo, hi = acc_ci[model]
        assert abs(acc - m["accuracy"]) < 1e-9, model
        rows.append({
            "Model": model,
            "Accuracy": f"{acc:.3f}",
            "Accuracy_CI95_low": f"{lo:.3f}",
            "Accuracy_CI95_high": f"{hi:.3f}",
            **{f"Recall_{c}": f"{r:.3f}" for c, r in zip(CLASSES, m["recall"])},
            "Macro_F1": f"{m['macro_f1']:.3f}",
            "Undetected_pct": f"{m['undetected_pct']:.1f}",
        })
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Guardado: {OUT}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
