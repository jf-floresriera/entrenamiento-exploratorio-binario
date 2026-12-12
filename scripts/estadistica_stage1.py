"""Pruebas estadísticas para comparar los 6 modelos de la Etapa 1 sobre el mismo test.

Lee las predicciones por imagen de cada corrida (per_image_test.csv, solo en el PC de
entrenamiento, nunca en git) y escribe en results/estadistica/ únicamente resultados
agregados (sin rutas ni nombres de imagen).

Pruebas (todas pareadas, porque los 6 modelos ven las mismas 1.118 imágenes):
  - McNemar exacto por par de modelos y semilla (corrección de Holm por semilla).
  - Friedman sobre la exactitud por imagen promediada en las 3 semillas + post-hoc de Nemenyi
    (rangos medios y diferencia crítica, Demšar 2006).
  - Wilcoxon de rangos con signo por par (exactitud por imagen promediada; Holm).
  - Bootstrap pareado (5.000 réplicas de imágenes) de la diferencia de exactitud, con IC 95 %.

Uso:  python scripts/estadistica_stage1.py [--runs E:/stage1_runs]
"""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
MODELOS = ["resnet50", "densenet201", "inceptionv3", "xception", "yolov8n_cls", "yolo11n_cls"]
SEMILLAS = [42, 123, 2026]
Q05_NEMENYI = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949}  # Demšar (2006), tabla 5a


def holm(p):
    p = np.asarray(p, float)
    orden = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    acum = 0.0
    for i, idx in enumerate(orden):
        acum = max(acum, (m - i) * p[idx])
        adj[idx] = min(1.0, acum)
    return adj


def cargar(runs):
    """Devuelve correctas[modelo][semilla] (vector 0/1 alineado por imagen) y la fuente de cada imagen."""
    base = None
    corr = {}
    for m in MODELOS:
        corr[m] = {}
        for s in SEMILLAS:
            df = pd.read_csv(Path(runs) / f"{m}_seed{s}" / "per_image_test.csv")
            df["key"] = df["image_path"].map(lambda p: "/".join(Path(p).parts[-2:]).lower())
            df = df.set_index("key").sort_index()
            if base is None:
                base = df.index
                fuente = np.where(df.index.str.contains("/phone_"), "phone", "robot")
                verdad = df["true"].to_numpy()
            assert df.index.equals(base), f"{m} {s}: el test no coincide"
            corr[m][s] = (df["true"] == df["pred"]).to_numpy().astype(int)
    return corr, fuente, verdad


def mcnemar(a, b):
    """a, b: vectores 0/1 de aciertos. Devuelve b01, b10 y p exacto (binomial bilateral)."""
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else stats.binomtest(n01, n, 0.5).pvalue
    return n01, n10, p


def bootstrap_par(x, y, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(B, n))
    d = x[idx].mean(1) - y[idx].mean(1)
    obs = x.mean() - y.mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return obs, lo, hi, p


def analizar(corr, mask, B):
    pares = list(itertools.combinations(MODELOS, 2))
    media = {m: np.mean([corr[m][s][mask] for s in SEMILLAS], axis=0) for m in MODELOS}  # por imagen

    # McNemar por semilla
    mc = []
    for s in SEMILLAS:
        filas = [(a, b, *mcnemar(corr[a][s][mask], corr[b][s][mask])) for a, b in pares]
        ph = holm([f[4] for f in filas])
        for f, q in zip(filas, ph):
            mc.append({"seed": s, "a": f[0], "b": f[1], "a_ok_b_mal": f[2], "a_mal_b_ok": f[3],
                       "p": f[4], "p_holm": float(q)})

    # McNemar entre modelos para elegir el mejor:
    #  "voto": predicción de consenso de las 3 semillas (mayoría por imagen; n = imágenes)
    #  "agrupado": las 3 semillas apiladas (n = 3 x imágenes)
    def mc_tabla(vec):
        filas = [(a, b, *mcnemar(vec[a], vec[b])) for a, b in pares]
        out = []
        for f, q in zip(filas, holm([f[4] for f in filas])):
            n = f[2] + f[3]
            chi = (abs(f[2] - f[3]) - 1) ** 2 / n if n else 0.0
            out.append({"a": f[0], "b": f[1], "a_ok_b_mal": f[2], "a_mal_b_ok": f[3], "chi2_cc": float(chi),
                        "p": f[4], "p_holm": float(q)})
        return out
    voto = {m: (np.sum([corr[m][s][mask] for s in SEMILLAS], 0) >= 2).astype(int) for m in MODELOS}
    agr = {m: np.concatenate([corr[m][s][mask] for s in SEMILLAS]) for m in MODELOS}
    mc_modelos = {"voto": {"acc": {m: float(voto[m].mean()) for m in MODELOS}, "pares": mc_tabla(voto)},
                  "agrupado": {"acc": {m: float(agr[m].mean()) for m in MODELOS}, "pares": mc_tabla(agr)}}

    # Friedman + Nemenyi (bloques = imágenes; valor = exactitud media en 3 semillas)
    X = np.column_stack([media[m] for m in MODELOS])
    N, k = X.shape
    fr = stats.friedmanchisquare(*[X[:, j] for j in range(k)])
    rangos = np.apply_along_axis(lambda r: stats.rankdata(-r), 1, X).mean(0)  # 1 = mejor
    se = np.sqrt(k * (k + 1) / (6 * N))
    cd = Q05_NEMENYI[k] * se
    nem = []
    for i, j in itertools.combinations(range(k), 2):
        z = abs(rangos[i] - rangos[j]) / se
        p = float(stats.studentized_range.sf(z * np.sqrt(2), k, np.inf))
        nem.append({"a": MODELOS[i], "b": MODELOS[j], "dif_rango": float(abs(rangos[i] - rangos[j])), "p": p})

    # Wilcoxon por par (Holm)
    wl = []
    for a, b in pares:
        d = media[a] - media[b]
        if np.all(d == 0):
            wl.append({"a": a, "b": b, "W": None, "p": 1.0, "n_distintas": 0})
            continue
        r = stats.wilcoxon(media[a], media[b], zero_method="wilcox")
        wl.append({"a": a, "b": b, "W": float(r.statistic), "p": float(r.pvalue), "n_distintas": int((d != 0).sum())})
    for w, q in zip(wl, holm([w["p"] for w in wl])):
        w["p_holm"] = float(q)

    # Bootstrap pareado
    bs = []
    for a, b in pares:
        obs, lo, hi, p = bootstrap_par(media[a], media[b], B=B)
        bs.append({"a": a, "b": b, "dif": float(obs), "ci": [float(lo), float(hi)], "p": float(p)})
    for w, q in zip(bs, holm([w["p"] for w in bs])):
        w["p_holm"] = float(q)

    return {"n": int(N), "k": k,
            "acc_media": {m: float(media[m].mean()) for m in MODELOS},
            "mcnemar": mc, "mcnemar_modelos": mc_modelos,
            "friedman": {"chi2": float(fr.statistic), "p": float(fr.pvalue),
                         "rangos": {m: float(r) for m, r in zip(MODELOS, rangos)}, "cd": float(cd)},
            "nemenyi": nem, "wilcoxon": wl, "bootstrap": bs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.environ.get("STAGE1_OUT_DIR", "E:/stage1_runs"))
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    corr, fuente, _ = cargar(a.runs)
    out = {"global": analizar(corr, np.ones(len(fuente), bool), a.B),
           "phone": analizar(corr, fuente == "phone", a.B),
           "robot": analizar(corr, fuente == "robot", a.B),
           "nota": "Pruebas pareadas sobre el mismo test. Friedman/Nemenyi, Wilcoxon y bootstrap usan "
                   "la exactitud por imagen promediada en las 3 semillas; McNemar se hace por semilla."}
    dst = REPO / "results" / "estadistica"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "estadistica_stage1.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    g = out["global"]
    pd.DataFrame(g["bootstrap"]).to_csv(dst / "bootstrap_pareado_global.csv", index=False)
    pd.DataFrame(g["mcnemar"]).to_csv(dst / "mcnemar_por_semilla_global.csv", index=False)
    pd.DataFrame(g["wilcoxon"]).to_csv(dst / "wilcoxon_global.csv", index=False)
    pd.DataFrame(g["nemenyi"]).to_csv(dst / "nemenyi_global.csv", index=False)
    for k in ("voto", "agrupado"):
        pd.DataFrame(g["mcnemar_modelos"][k]["pares"]).to_csv(dst / f"mcnemar_modelos_{k}_global.csv", index=False)
    for nombre, r in out.items():
        if nombre == "nota":
            continue
        print(f"\n== {nombre} (n={r['n']}) Friedman chi2={r['friedman']['chi2']:.2f} p={r['friedman']['p']:.3g} "
              f"CD={r['friedman']['cd']:.3f}")
        print("   rangos:", {m: round(v, 3) for m, v in r["friedman"]["rangos"].items()})
        sig = [f"{b['a']}-{b['b']} {100*b['dif']:+.2f} [{100*b['ci'][0]:+.2f},{100*b['ci'][1]:+.2f}] p_holm={b['p_holm']:.3g}"
               for b in r["bootstrap"] if b["p_holm"] < 0.05]
        print("   bootstrap sig:", sig or "ninguno")
        print("   nemenyi sig:", [f"{x['a']}-{x['b']} p={x['p']:.3g}" for x in r["nemenyi"] if x["p"] < 0.05] or "ninguno")
        print("   wilcoxon sig:", [f"{x['a']}-{x['b']} p_holm={x['p_holm']:.3g}" for x in r["wilcoxon"] if x["p_holm"] < 0.05] or "ninguno")
        print("   mcnemar sig (semillas):", [f"{x['seed']} {x['a']}-{x['b']} p_holm={x['p_holm']:.3g}" for x in r["mcnemar"] if x["p_holm"] < 0.05] or "ninguno")
    print(f"\nEscrito {dst.relative_to(REPO)}")


if __name__ == "__main__":
    main()
