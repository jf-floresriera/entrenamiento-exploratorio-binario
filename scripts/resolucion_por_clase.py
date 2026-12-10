# -*- coding: utf-8 -*-
"""
Chequeo de atajos (shortcut learning): resolucion de imagen por fuente, ano y clase.

En el robot, todas las imagenes de 2025 del 10-14 de julio son Bad y todas las del
22 de julio son Good. Si ademas Bad y Good tienen resoluciones distintas (p. ej.
640x480 del modo continuo frente a 3840x2880 del Stop-and-Go), el modelo puede
aprender la camara o la mision en lugar de la calidad. Este script lo cuantifica
leyendo solo el encabezado de cada imagen (rapido, no carga pixeles).

Uso:
    python scripts/resolucion_por_clase.py --data_dir E:/experiments_binary/cls_data_grouped --out results/audit/resolucion_por_clase.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from PIL import Image

EXT = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="results/audit/resolucion_por_clase.csv")
    a = ap.parse_args()
    rows = []
    for p in Path(a.data_dir).glob("*/*/*"):
        if p.suffix.lower() not in EXT or p.parts[-3] not in ("train", "val", "test"):
            continue
        n = p.name
        fuente = "phone" if n.startswith("phone_") else "robot"
        if fuente == "robot":
            fuente += "2025" if re.search(r"_2025-\d{2}-\d{2}_\d{2}-", n) else "2024"
        with Image.open(p) as im:
            w, h = im.size
        rows.append(dict(split=p.parts[-3], clase=p.parts[-2], fuente=fuente, resolucion=f"{max(w, h)}x{min(w, h)}"))
    df = pd.DataFrame(rows)
    tab = df.groupby(["fuente", "clase", "resolucion"]).size().unstack("clase", fill_value=0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(a.out)
    print(tab.to_string())
    # Alerta: resolucion que aparece casi solo en una clase dentro de una fuente
    for fuente, g in tab.groupby(level=0):
        share = g.div(g.sum(axis=1), axis=0)
        for (f, res), r in share.iterrows():
            tot = int(g.loc[(f, res)].sum())
            if tot >= 30 and r.max() >= 0.95:
                print(f"ALERTA {f} {res}: {r.idxmax()} = {r.max()*100:.0f}% de {tot} imagenes")


if __name__ == "__main__":
    main()
