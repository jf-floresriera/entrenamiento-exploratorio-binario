# -*- coding: utf-8 -*-
"""
Re-particion del robot (Solinftec) por GRUPOS TEMPORALES para eliminar la fuga
entre train / val / test.

Problema que corrige (medido sobre manifiesto_combinado.csv):
  - En cls_data_combined, el 67 % de las imagenes de test del robot tienen una
    imagen de train tomada a <= 2 s (otra camara de la misma parada o el cuadro
    siguiente) y el 99 % a <= 5 min. Es una particion casi aleatoria por imagen.

Que hace:
  1. Lee la fecha y hora del nombre del archivo del robot
     (2024: "<punto>Cam<X>AAAA-MM-DD_HHMMSS.jpg"; 2025: "AAAA-MM-DD_HH-MM-SS.ffffff_<uuid>_1.jpg").
  2. Agrupa por ventanas fijas de --bin_minutes (por defecto 10 min). Todas las
     camaras y cuadros de la misma ventana van a la MISMA particion.
  3. Reparte los grupos con StratifiedGroupKFold (7 folds ~ 72/14/14) probando
     varias semillas, y elige la que deja particiones mas cercanas a 70/15/15
     tras igualar Good = Bad (submuestreo aleatorio, semilla 42).
  4. Las imagenes de celular conservan su particion (ya se dividieron por grupos pHash).
  5. Escribe un manifiesto nuevo y, si no es --dry_run, COPIA (o enlaza) las
     imagenes a una carpeta nueva. No modifica ni borra nada del dataset original.

Uso (Windows):
    python scripts/make_grouped_split.py --src E:/experiments_binary/cls_data_combined --dst E:/experiments_binary/cls_data_grouped --dry_run
    python scripts/make_grouped_split.py --src E:/experiments_binary/cls_data_combined --dst E:/experiments_binary/cls_data_grouped --link
"""
import argparse
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

P24 = re.compile(r"^(\d*)Cam(One|Two|Three|Four)(\d{4}-\d{2}-\d{2})_(\d{6})")
P25 = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})")


def parse_time(name: str):
    n = name.replace(" (copy)", "")
    m = P24.match(n)
    if m:
        h = m[4]
        return pd.Timestamp(f"{m[3]} {h[:2]}:{h[2:4]}:{h[4:]}")
    m = P25.match(n)
    if m:
        return pd.Timestamp(f"{m[1]} {m[2]}:{m[3]}:{m[4]}")
    return pd.NaT


def nearest_seconds(a: pd.Series, b: pd.Series):
    """Para cada tiempo de b, distancia en s a la imagen mas cercana de a."""
    x = np.sort(a.values.astype("datetime64[s]").astype("int64"))
    y = b.values.astype("datetime64[s]").astype("int64")
    if len(x) == 0 or len(y) == 0:
        return np.array([])
    i = np.searchsorted(x, y)
    return np.minimum(np.abs(y - x[np.clip(i - 1, 0, len(x) - 1)]), np.abs(x[np.clip(i, 0, len(x) - 1)] - y))


def leak_report(df):
    out = {}
    tr = df[df.split_nuevo == "train"].t
    for sp in ("val", "test"):
        d = nearest_seconds(tr, df[df.split_nuevo == sp].t)
        out[sp] = {f"<= {k} s": round(float((d <= k).mean() * 100), 1) for k in (2, 10, 60, 300)}
    return out


def balance(df, rng):
    keep = []
    for sp, g in df.groupby("split_nuevo"):
        n = g.clase.value_counts().min()
        for _, gc in g.groupby("clase"):
            keep.append(gc.sample(n=n, random_state=rng))
    return pd.concat(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="carpeta cls_data_combined (con manifiesto_combinado.csv)")
    ap.add_argument("--dst", required=True, help="carpeta nueva de salida")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--bin_minutes", type=int, default=10)
    ap.add_argument("--n_seeds", type=int, default=300)
    ap.add_argument("--dry_run", action="store_true", help="solo calcula y reporta, no copia")
    ap.add_argument("--link", action="store_true", help="enlaces duros en vez de copias (mismo disco)")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    man = pd.read_csv(a.manifest or src / "manifiesto_combinado.csv")
    man = man[man.split != "excluida"].copy()

    robot = man[man.fuente == "solinftec"].copy()
    phone = man[man.fuente == "phone"].copy()
    robot["t"] = robot.archivo_original.map(parse_time)
    bad = robot[robot.t.isna()]
    if len(bad):
        raise SystemExit(f"{len(bad)} nombres del robot sin fecha reconocible, p. ej. {bad.archivo_original.head(3).tolist()}")
    robot["grupo"] = robot.t.dt.floor(f"{a.bin_minutes}min").dt.strftime("%Y-%m-%d_%H%M")

    # Elegir la semilla cuya particion, ya balanceada, queda mas cerca de 70/15/15
    best = None
    for seed in range(a.n_seeds):
        sgk = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
        fold = np.zeros(len(robot), int)
        for f, (_, te) in enumerate(sgk.split(robot, robot.clase, robot.grupo)):
            fold[te] = f
        sp = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
        ct = pd.crosstab(sp, robot.clase.values)
        if not {"train", "val", "test"} <= set(ct.index):
            continue
        n = ct.min(axis=1) * 2                      # tamano de cada particion tras igualar clases
        frac = n / n.sum()
        score = abs(frac["test"] - 0.15) + abs(frac["val"] - 0.15) - n.sum() / len(robot) * 0.05
        if best is None or score < best[0]:
            best = (score, seed, sp, n.to_dict())
    _, seed, sp, sizes = best
    robot["split_nuevo"] = sp
    robot_bal = balance(robot, 42)
    excl = robot.drop(robot_bal.index).assign(split_nuevo="excluida_balance_grupos")
    phone["split_nuevo"] = phone.split
    phone["grupo"] = "phone_pHash"

    new = pd.concat([robot_bal, excl, phone], ignore_index=True)
    used = new[new.split_nuevo != "excluida_balance_grupos"]
    report = dict(
        bin_minutes=a.bin_minutes, semilla_elegida=seed,
        grupos_robot=int(robot.grupo.nunique()),
        conteos=pd.crosstab([used.split_nuevo, used.fuente], used.clase).reset_index().to_dict("records"),
        totales={k: int(v) for k, v in used.split_nuevo.value_counts().items()},
        excluidas_por_balance=int(len(excl)),
        fuga_robot_antes=leak_report(robot.assign(split_nuevo=robot.split)),
        fuga_robot_despues=leak_report(robot_bal),
        clase_por_fecha_robot=pd.crosstab(robot.t.dt.date.astype(str), robot.clase).to_dict("index"),
    )
    tot = sum(report["totales"].values())
    report["porcentajes"] = {k: round(v / tot * 100, 1) for k, v in report["totales"].items()}
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))

    dst.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(dst / "reporte_particion_por_grupos.json", "w", encoding="utf-8"), indent=2,
              ensure_ascii=False, default=str)
    new.drop(columns=["t"], errors="ignore").to_csv(dst / "manifiesto_grouped.csv", index=False)
    if a.dry_run:
        print("\n--dry_run: no se copiaron imagenes. Manifiesto y reporte escritos en", dst)
        return

    missing = 0
    for r in used.itertuples():
        s = src / r.split / r.clase / r.archivo
        t = dst / r.split_nuevo / r.clase / r.archivo
        if not s.exists():
            missing += 1
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.exists():
            continue
        if a.link:
            try:
                os.link(s, t)
                continue
            except OSError:
                pass
        shutil.copy2(s, t)
    print(f"Listo. Imagenes no encontradas en origen: {missing}")
    for sp in ("train", "val", "test"):
        print(sp, {c: len(list((dst / sp / c).glob('*'))) for c in ("Bad", "Good")})


if __name__ == "__main__":
    main()
