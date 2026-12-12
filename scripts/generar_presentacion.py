"""Genera results/presentacion/index.html a partir de los resultados agregados de la Etapa 1.

Solo lee archivos que ya están en git (results/metricas_por_corrida, results/histories,
results/audit). No toca imágenes, manifiestos ni CSV por imagen.

Uso:  python scripts/generar_presentacion.py [--print]
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
PLANTILLA = REPO / "scripts" / "presentacion_plantilla.html"
SALIDA = RES / "presentacion" / "index.html"

MODELOS = ["resnet50", "densenet201", "inceptionv3", "xception", "yolov8n_cls", "yolo11n_cls"]
NOMBRES = {"resnet50": "ResNet50", "densenet201": "DenseNet201", "inceptionv3": "InceptionV3",
           "xception": "Xception", "yolov8n_cls": "YOLOv8n-cls", "yolo11n_cls": "YOLOv11n-cls"}
SEMILLAS = [42, 123, 2026]
SUBGRUPOS = ["robot2024", "robot2025", "phone"]

# Valores del manuscrito (Tabla 1 y Figura 2; ver docs/diagnostico_etapa1.md).
# Test balanceado 597/597 = 1.194 imágenes, una sola corrida.
MANUSCRITO = {
    "resnet50":    {"acc": 0.925, "cm": [[542, 55], [35, 562]]},
    "densenet201": {"acc": 0.910, "cm": [[571, 26], [81, 516]]},
    "inceptionv3": {"acc": 0.892, "acc_figura": 0.502, "cm": [[596, 1], [594, 3]]},
    "xception":    {"acc": 0.974, "cm": [[581, 16], [15, 582]], "val_max": 0.913},
    "yolov8n_cls": {"acc": 0.919, "cm": [[569, 28], [69, 528]]},
    "yolo11n_cls": {"acc": 0.930, "cm": [[538, 59], [24, 573]]},
}


def leer_historia(path):
    filas = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            def num(k):
                v = r.get(k, "")
                return round(float(v), 5) if v not in ("", None) else None
            filas.append({"ep": int(float(r["epoch"])), "tr": num("train_acc"), "va": num("val_acc"),
                          "trl": num("train_loss"), "val": num("val_loss")})
    return filas


def media_de(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)


def construir():
    corridas = []
    for m in MODELOS:
        for s in SEMILLAS:
            j = json.loads((RES / "metricas_por_corrida" / f"{m}_seed{s}_metrics.json").read_text(encoding="utf-8"))
            t = j["test"]
            sub = {}
            for g in SUBGRUPOS:
                sub[g] = {"n": t[g]["n"], "acc": round(t[g]["accuracy"], 5), "cm": t[g]["cm"],
                          "ci": [round(x, 4) for x in t["ci95"][g]["acc_ci"]]}
            corridas.append({
                "model": m, "seed": s, "batch": j.get("batch"), "resumed": j.get("resumed"),
                "best_epoch": j["best_epoch"], "epochs": j["epochs_run"],
                "val": round(j["best_val_acc"], 5), "test": round(t["accuracy"], 5),
                "f1": round(t["f1_macro"], 5), "kappa": round(t["kappa"], 4), "mcc": round(t["mcc"], 4),
                "auc": round(t["roc_auc"], 4), "cm": t["cm"],
                "ci": [round(x, 4) for x in t["ci95"]["global"]["acc_ci"]],
                "kwh": round(j["energy_kwh"], 5), "co2_ep": round(j["co2_g_per_epoch"], 3),
                "min": round(j["train_minutes"], 1), "ms_img": round(t["sec_per_image_mean"] * 1000, 1),
                "sub": sub,
                "hist": leer_historia(RES / "histories" / f"{m}_seed{s}.csv"),
            })

    resumen = {}
    for m in MODELOS:
        rs = [c for c in corridas if c["model"] == m]
        d = {}
        for k in ["test", "val", "f1", "kappa", "mcc", "auc", "kwh", "co2_ep", "min", "ms_img", "epochs"]:
            d[k] = media_de([c[k] for c in rs])
        for g in SUBGRUPOS:
            d[g] = media_de([c["sub"][g]["acc"] for c in rs])
            d[g + "_ci"] = [st.mean(c["sub"][g]["ci"][0] for c in rs), st.mean(c["sub"][g]["ci"][1] for c in rs)]
        d["cm_sum"] = [[sum(c["cm"][i][j] for c in rs) for j in range(2)] for i in range(2)]
        for g in SUBGRUPOS:
            d["cm_" + g] = [[sum(c["sub"][g]["cm"][i][j] for c in rs) for j in range(2)] for i in range(2)]
        d["cv_test"] = 100 * d["test"][1] / d["test"][0]
        resumen[m] = d

    auditoria = json.loads((RES / "audit" / "summary.json").read_text(encoding="utf-8"))
    particion = json.loads((RES / "audit" / "reporte_particion_por_grupos.json").read_text(encoding="utf-8"))
    est = RES / "estadistica" / "estadistica_stage1.json"
    estadistica = json.loads(est.read_text(encoding="utf-8")) if est.exists() else None
    return {
        "estadistica": estadistica,
        "modelos": MODELOS, "nombres": NOMBRES, "semillas": SEMILLAS, "subgrupos": SUBGRUPOS,
        "manuscrito": MANUSCRITO, "corridas": corridas, "resumen": resumen,
        "auditoria": {"imagenes": auditoria["images"],
                      "duplicados_exactos": auditoria["exact_duplicate_groups_across_splits"],
                      "casi_duplicados": auditoria["near_duplicate_pairs_across_splits"],
                      "grupos_robot": particion.get("grupos_robot"),
                      "clase_por_fecha": particion.get("clase_por_fecha_robot"),
                      "bin_minutes": particion.get("bin_minutes")},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true", help="imprime la tabla resumen en consola")
    a = ap.parse_args()
    datos = construir()
    if a.print:
        for m, d in datos["resumen"].items():
            f = lambda k: f"{d[k][0]:.3f}±{d[k][1]:.3f}"
            print(f"{m:12s} test {f('test')} val {f('val')} f1 {f('f1')} cv {d['cv_test']:.2f}% "
                  f"r24 {f('robot2024')} [{d['robot2024_ci'][0]:.3f},{d['robot2024_ci'][1]:.3f}] "
                  f"r25 {f('robot2025')} phone {f('phone')} [{d['phone_ci'][0]:.2f},{d['phone_ci'][1]:.2f}] "
                  f"kwh {d['kwh'][0]:.3f} co2ep {d['co2_ep'][0]:.2f} ms {d['ms_img'][0]:.1f} "
                  f"ep {d['epochs'][0]:.1f} cm {d['cm_sum']}")
        print("batches", {c["batch"] for c in datos["corridas"]}, "resumed",
              sum(bool(c["resumed"]) for c in datos["corridas"]))
    html = PLANTILLA.read_text(encoding="utf-8").replace(
        "/*__DATOS__*/null", json.dumps(datos, ensure_ascii=False, separators=(",", ":")))
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(REPO)} ({SALIDA.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
