# -*- coding: utf-8 -*-
"""
Stage 1 (IQA Good/Bad) - benchmark unificado y reproducible.

Un solo script entrena, evalua y resume los 6 modelos del articulo
(ResNet50, DenseNet201, InceptionV3, Xception, YOLOv8n-cls, YOLO11n-cls)
con 3 semillas, usando EXACTAMENTE el mismo preprocesamiento en
entrenamiento, validacion y prueba. Cada numero de la Tabla 1, la Tabla S2
y la Figura 2 sale de los archivos que este script escribe.

Estructura esperada del dataset (ImageFolder / Ultralytics-cls):
    DATA_DIR/
        train/Bad  train/Good
        val/Bad    val/Good
        test/Bad   test/Good

Uso (Windows, desde la carpeta del script):
    # 1) prueba rapida (1 epoca, 1 semilla, pocos lotes) para verificar que todo corre
    python stage1_iqa_benchmark.py train --data_dir E:/experiments_binary/cls_data_grouped --out_dir E:/stage1_runs --smoke

    # 2) corrida completa (6 modelos x 3 semillas)
    python stage1_iqa_benchmark.py train --data_dir E:/experiments_binary/cls_data_grouped --out_dir E:/stage1_runs

    # 3) tablas finales (Tabla 1 = media +- DE, Tabla S2 = por corrida)
    python stage1_iqa_benchmark.py aggregate --out_dir E:/stage1_runs

Recomendado: --manifest <manifiesto.csv> para reportar metricas por fuente
(robot / celular) y del robot por ano (2024 manual / 2025 autonomo), con IC 95 %
por bootstrap. Alternativa sin manifiesto: --phone_pattern "^phone_".
Si una corrida ya termino (existe su metrics.json) se salta; asi puedes
interrumpir y reanudar.
"""
import argparse
import copy
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

CLASSES = ["Bad", "Good"]          # orden alfabetico = orden de ImageFolder
TORCH_MODELS = ["resnet50", "densenet201", "inceptionv3", "xception"]
YOLO_MODELS = {"yolov8n_cls": "yolov8n-cls.pt", "yolo11n_cls": "yolo11n-cls.pt"}
ALL_MODELS = TORCH_MODELS + list(YOLO_MODELS)
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Carbon:
    """Un EmissionsTracker NUEVO por corrida: la energia no se acumula entre modelos."""

    def __init__(self, out_dir: Path, name: str):
        self.tracker = None
        try:
            from codecarbon import EmissionsTracker
            self.tracker = EmissionsTracker(project_name=name, output_dir=str(out_dir),
                                            output_file="emissions.csv", log_level="error",
                                            save_to_file=True, allow_multiple_runs=True)
        except Exception as e:  # codecarbon no instalado o sin permisos
            print(f"  [aviso] CodeCarbon desactivado: {e}")

    def __enter__(self):
        if self.tracker:
            self.tracker.start()
        return self

    def snapshot(self):
        """(kWh, kg CO2) medidos hasta ahora en este tramo; se guarda en resume.pt en cada epoca
        para que, si el proceso se corta, la energia del tramo anterior no se pierda."""
        if not self.tracker:
            return 0.0, 0.0
        try:
            d = self.tracker._prepare_emissions_data()
            return float(d.energy_consumed), float(d.emissions)
        except Exception:
            return 0.0, 0.0

    def __exit__(self, *a):
        self.kg = None
        self.kwh = None
        if self.tracker:
            self.kg = self.tracker.stop()
            try:
                self.kwh = float(self.tracker.final_emissions_data.energy_consumed)
            except Exception:
                self.kwh = None


# ----------------------------------------------------------------------------
# Modelos torch: UNA sola funcion construye el modelo para entrenar y para evaluar
# (asi no se repite el error de InceptionV3 con transform_input distinto).
# ----------------------------------------------------------------------------
def build_torch_model(name: str, pretrained: bool):
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
        cfg = dict(size=224, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    elif name == "densenet201":
        m = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, len(CLASSES))
        cfg = dict(size=224, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    elif name == "inceptionv3":
        # transform_input/aux_logits/init_weights SIEMPRE iguales en train y en test
        m = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None,
                                aux_logits=True, transform_input=True, init_weights=False)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
        m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, len(CLASSES))
        cfg = dict(size=299, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    elif name == "xception":
        import timm
        m = timm.create_model("legacy_xception", pretrained=pretrained, num_classes=len(CLASSES))
        dc = timm.data.resolve_data_config({}, model=m)   # Xception usa media/DE 0.5 y 299 px
        cfg = dict(size=dc["input_size"][-1], mean=list(dc["mean"]), std=list(dc["std"]))
    else:
        raise ValueError(name)
    return m, cfg


def make_transforms(cfg, train: bool):
    # IQA: NO usar aumentos fotometricos (brillo/contraste/blur) porque cambian la etiqueta
    # (una imagen Good sobreexpuesta artificialmente pasa a ser Bad). Solo geometricos suaves.
    t = [transforms.Resize((cfg["size"], cfg["size"]))]
    if train:
        t += [transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(10)]
    t += [transforms.ToTensor(), transforms.Normalize(cfg["mean"], cfg["std"])]
    return transforms.Compose(t)


def run_epoch(model, loader, crit, opt, dev, train: bool, is_inception: bool, max_batches=None):
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for i, (x, y) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            if train and is_inception:            # InceptionOutputs(logits, aux_logits)
                logits = out.logits
                loss = crit(logits, y) + 0.4 * crit(out.aux_logits, y)
            else:
                logits = out.logits if hasattr(out, "logits") else out
                loss = crit(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
    return tot_loss / max(n, 1), correct / max(n, 1)


def _atomic_save(obj, path: Path):
    """Escribe a un temporal y lo renombra: un corte de luz no deja el archivo a medias."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)
    os.replace(tmp, path)


def train_torch(name, seed, a, run_dir: Path, cc=None):
    dev = device()
    t_seg = time.time()
    prior = dict(kwh=0.0, kg=0.0, sec=0.0, segments=0)   # energia/tiempo de tramos anteriores al corte
    set_seed(seed)
    model, cfg = build_torch_model(name, pretrained=True)
    model.to(dev)
    tr = datasets.ImageFolder(Path(a.data_dir) / "train", make_transforms(cfg, True))
    va = datasets.ImageFolder(Path(a.data_dir) / "val", make_transforms(cfg, False))
    assert tr.classes == CLASSES and va.classes == CLASSES, (tr.classes, va.classes)
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, generator=g, pin_memory=True,
                    drop_last=True)  # evita lote de 1 imagen (BatchNorm falla)
    vl = DataLoader(va, a.batch, shuffle=False, num_workers=a.workers, pin_memory=True)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    mb = 3 if a.smoke else None
    best, best_ep, wait, hist = -1.0, 0, 0, []
    start_ep = 1
    ck = run_dir / "resume.pt"
    if ck.exists() and not a.smoke:            # reanudar tras corte de luz / reinicio / caida
        # map_location="cpu": los estados de RNG deben quedar como ByteTensor en CPU;
        # load_state_dict copia pesos y optimizador al dispositivo del modelo.
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        best, best_ep, wait, hist = st["best"], st["best_ep"], st["wait"], st["hist"]
        start_ep = st["ep"] + 1
        g.set_state(st["g"]); torch.set_rng_state(st["torch_rng"]); np.random.set_state(st["np_rng"])
        random.setstate(st["py_rng"])
        if torch.cuda.is_available() and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        prior = st.get("prior", prior)
        prior["segments"] = prior.get("segments", 0) + 1
        print(f"  [reanudado] {run_dir.name} desde la epoca {start_ep} (mejor val {best:.4f} en ep {best_ep}); "
              f"tramos previos: {prior['segments']}, {prior['sec']/60:.1f} min, {prior['kwh']:.4f} kWh")
        if wait >= a.patience:
            start_ep = a.epochs + 1
    for ep in range(start_ep, a.epochs + 1):
        t0 = time.time()
        trl, tra = run_epoch(model, tl, crit, opt, dev, True, name == "inceptionv3", mb)
        vll, vla = run_epoch(model, vl, crit, None, dev, False, name == "inceptionv3", mb)
        sched.step(vla)
        hist.append(dict(epoch=ep, train_loss=trl, train_acc=tra, val_loss=vll, val_acc=vla,
                         lr=opt.param_groups[0]["lr"], seconds=time.time() - t0))
        print(f"  ep {ep:02d} train_loss {trl:.4f} acc {tra:.4f} | val_loss {vll:.4f} acc {vla:.4f}")
        if vla > best:                         # criterio unico para los 6 modelos: max val accuracy
            best, best_ep, wait = vla, ep, 0
            _atomic_save(model.state_dict(), run_dir / "best.pt")
        else:
            wait += 1
        if not a.smoke:
            kwh, kg = cc.snapshot() if cc else (0.0, 0.0)
            acc = dict(kwh=prior["kwh"] + kwh, kg=prior["kg"] + kg, sec=prior["sec"] + time.time() - t_seg,
                       segments=prior.get("segments", 0))
            _atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ep=ep,
                              best=best, best_ep=best_ep, wait=wait, hist=hist, g=g.get_state(),
                              torch_rng=torch.get_rng_state(), np_rng=np.random.get_state(),
                              py_rng=random.getstate(), prior=acc,
                              cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), ck)
        if wait >= a.patience:
            break
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    return dict(best_epoch=best_ep, best_val_acc=best, epochs_run=len(hist), _prior=prior)


def train_yolo(name, seed, a, run_dir: Path, cc=None):
    from ultralytics import YOLO
    import shutil
    ydir = run_dir / "yolo"
    if ydir.exists():
        # Los YOLO-cls tardan pocos minutos: si un corte deja la corrida a medias se repite
        # desde cero (misma semilla). Asi energia, tiempo y pesos son de UNA corrida limpia.
        print(f"  [reinicio limpio] {run_dir.name}: se borra la corrida YOLO incompleta")
        shutil.rmtree(ydir, ignore_errors=True)
    model = YOLO(YOLO_MODELS[name])
    model.train(data=str(a.data_dir), epochs=a.epochs, patience=a.patience, batch=a.batch,
                imgsz=224, optimizer="AdamW", lr0=a.lr, cos_lr=False, warmup_epochs=0,
                seed=seed, deterministic=True, workers=a.workers,
                # sin aumentos fotometricos (cambian la etiqueta de calidad)
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.0, auto_augment=None,
                fliplr=0.5, degrees=10.0, scale=0.0, translate=0.0, mosaic=0.0, mixup=0.0,
                project=str(run_dir), name="yolo", exist_ok=True, verbose=False,
                fraction=0.02 if a.smoke else 1.0, plots=False)
    return _yolo_info(run_dir)


def _yolo_info(run_dir: Path):
    res = pd.read_csv(run_dir / "yolo" / "results.csv")
    res.columns = [c.strip() for c in res.columns]
    hist = pd.DataFrame(dict(epoch=res["epoch"], train_loss=res["train/loss"], train_acc=np.nan,
                             val_loss=res["val/loss"], val_acc=res["metrics/accuracy_top1"]))
    hist.to_csv(run_dir / "history.csv", index=False)
    i = int(hist["val_acc"].idxmax())
    return dict(best_epoch=int(hist.loc[i, "epoch"]), best_val_acc=float(hist.loc[i, "val_acc"]),
                epochs_run=len(hist))


# ----------------------------------------------------------------------------
# Evaluacion: mismo preprocesamiento que en entrenamiento, checkpoint "best"
# ----------------------------------------------------------------------------
def load_predictor(name, run_dir: Path):
    """Devuelve f(PIL)->prob[Bad,Good] (sin tiempo de disco) y la config."""
    dev = device()
    if name in TORCH_MODELS:
        model, cfg = build_torch_model(name, pretrained=False)
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev))
        model.to(dev).eval()
        tf = make_transforms(cfg, False)

        @torch.no_grad()
        def predict(img):
            out = model(tf(img).unsqueeze(0).to(dev))
            out = out.logits if hasattr(out, "logits") else out
            return torch.softmax(out, 1)[0].cpu().numpy()
        return predict
    from ultralytics import YOLO
    model = YOLO(str(run_dir / "yolo" / "weights" / "best.pt"))
    order = [list(model.names.values()).index(c) for c in CLASSES]

    def predict(img):
        r = model.predict(img, imgsz=224, verbose=False)[0]
        return r.probs.data.cpu().numpy()[order]
    return predict


def metrics_from(y, p, prob_bad):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y, p, labels=[0, 1])
    try:
        auc = roc_auc_score((np.array(y) == 0).astype(int), prob_bad)
    except ValueError:
        auc = float("nan")
    return dict(n=int(len(y)), accuracy=accuracy_score(y, p), precision_macro=pr.mean(),
                recall_macro=rc.mean(), f1_macro=f1.mean(), balanced_accuracy=balanced_accuracy_score(y, p),
                precision_Bad=pr[0], recall_Bad=rc[0], precision_Good=pr[1], recall_Good=rc[1],
                kappa=cohen_kappa_score(y, p), mcc=matthews_corrcoef(y, p), roc_auc=auc,
                cm=cm.tolist())  # filas = verdadero [Bad, Good]; columnas = predicho


def subgroup_masks(df, a):
    """Subgrupos de test: por fuente (manifiesto) y robot por ano (2024 manual / 2025 autonomo)."""
    masks = {}
    names = df["image_path"].map(lambda x: Path(x).name)
    if a.manifest and Path(a.manifest).exists():
        man = pd.read_csv(a.manifest).drop_duplicates("archivo").set_index("archivo")
        fuente = names.map(man["fuente"])
        masks["phone"] = (fuente == "phone").values
        masks["robot"] = (fuente == "solinftec").values
    elif a.phone_pattern:
        is_phone = df["image_path"].str.contains(a.phone_pattern, regex=True).values
        masks["phone"], masks["robot"] = is_phone, ~is_phone
    if "robot" in masks:
        y2025 = names.str.contains(r"(?:^|_)2025-\d{2}-\d{2}_\d{2}-", regex=True).values
        masks["robot2024"] = masks["robot"] & ~y2025
        masks["robot2025"] = masks["robot"] & y2025
    return masks


def bootstrap_ci(df, masks, n_boot=1000, seed=0):
    """IC 95 % por bootstrap de accuracy y F1 macro (global y por subgrupo)."""
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(seed)
    y_all = df["true"].map(CLASSES.index).values
    p_all = df["pred"].map(CLASSES.index).values
    res = {}
    for tag, m in [("global", np.ones(len(df), bool))] + list(masks.items()):
        y, p = y_all[m], p_all[m]
        if len(y) < 2:
            continue
        acc, f1 = [], []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            acc.append((y[i] == p[i]).mean())
            f1.append(f1_score(y[i], p[i], average="macro", labels=[0, 1], zero_division=0))
        res[tag] = dict(n=int(len(y)), acc_ci=[float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
                        f1_ci=[float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))])
    return res


def evaluate(name, a, run_dir: Path, split="test"):
    pred = load_predictor(name, run_dir)
    ds = datasets.ImageFolder(Path(a.data_dir) / split)
    assert ds.classes == CLASSES, ds.classes
    samples = ds.samples[:20] if a.smoke else ds.samples
    rows, times = [], []
    for k, (path, y) in enumerate(samples):
        img = Image.open(path).convert("RGB")       # lectura de disco FUERA del cronometro
        if k == 0:
            for _ in range(5):
                pred(img)                           # calentamiento de GPU
        sync(); t0 = time.perf_counter()
        prob = pred(img)
        sync(); dt = time.perf_counter() - t0
        times.append(dt)
        rows.append(dict(image_path=path, true=CLASSES[y], pred=CLASSES[int(prob.argmax())],
                         prob_Bad=float(prob[0]), prob_Good=float(prob[1]), seconds=dt))
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / f"per_image_{split}.csv", index=False)
    y = [CLASSES.index(v) for v in df["true"]]
    p = [CLASSES.index(v) for v in df["pred"]]
    out = metrics_from(y, p, df["prob_Bad"].values)
    out["sec_per_image_mean"] = float(np.mean(times[1:] if len(times) > 1 else times))
    out["sec_per_image_sd"] = float(np.std(times[1:] if len(times) > 1 else times))
    for tag, mask in subgroup_masks(df, a).items():
        if mask.sum():
            sub = df[mask]
            out[tag] = metrics_from([CLASSES.index(v) for v in sub["true"]],
                                    [CLASSES.index(v) for v in sub["pred"]], sub["prob_Bad"].values)
    if split == "test":
        out["ci95"] = bootstrap_ci(df, subgroup_masks(df, a))
    return out


# ----------------------------------------------------------------------------
# Comandos
# ----------------------------------------------------------------------------
def cmd_train(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [a.seeds[0]] if a.smoke else a.seeds
    if a.smoke:
        a.epochs = 1
    # Auditoria basica de fuga: mismo nombre de archivo en dos particiones
    names = {s: {p.name for p in (Path(a.data_dir) / s).rglob("*") if p.is_file()} for s in ("train", "val", "test")}
    leak = {f"{x}&{y}": len(names[x] & names[y]) for x, y in (("train", "val"), ("train", "test"), ("val", "test"))}
    print("Nombres de archivo repetidos entre particiones:", leak)
    counts = {s: {c: len(list((Path(a.data_dir) / s / c).glob("*"))) for c in CLASSES} for s in ("train", "val", "test")}
    print("Imagenes por particion:", counts)
    _atomic_json(dict(leak_by_filename=leak, counts=counts, args=vars(a)), out / "dataset_audit.json")

    overrides = dict(o.split("=") for o in (a.batch_override or []))
    base_batch = a.batch
    for seed in seeds:
        for name in a.models:
            a.batch = int(overrides.get(name, base_batch))
            run_dir = out / f"{name}_seed{seed}"
            if (run_dir / "metrics.json").exists() and not a.smoke:
                print(f"[saltado] {run_dir.name} ya existe")
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            if not a.smoke and name in TORCH_MODELS and (run_dir / "resume.pt").exists():
                (run_dir / "RESUMED").write_text("reanudada desde resume.pt; energia y tiempo suman todos los tramos "
                                                 "(la energia del ultimo tramo antes de cada corte puede faltar)")
            print(f"\n=== {name} | semilla {seed} | batch {a.batch} ===", flush=True)
            with Carbon(run_dir, f"{name}_seed{seed}") as cc:
                t0 = time.time()
                info = (train_torch(name, seed, a, run_dir, cc) if name in TORCH_MODELS
                        else train_yolo(name, seed, a, run_dir, cc))
                seg_minutes = (time.time() - t0) / 60
            prior = info.pop("_prior", dict(kwh=0.0, kg=0.0, sec=0.0, segments=0))
            info["train_minutes"] = seg_minutes + prior["sec"] / 60
            info["batch"] = a.batch
            info["resumed"] = (run_dir / "RESUMED").exists()
            info["resume_segments"] = prior.get("segments", 0)
            info["energy_kwh"] = (cc.kwh + prior["kwh"]) if cc.kwh is not None else None
            info["co2_kg"] = (cc.kg + prior["kg"]) if cc.kg is not None else None
            info["co2_g_per_epoch"] = (info["co2_kg"] * 1000 / info["epochs_run"]) if info["co2_kg"] else None
            res = dict(model=name, seed=seed, **info,
                       val=evaluate(name, a, run_dir, "val"), test=evaluate(name, a, run_dir, "test"))
            _atomic_json(res, run_dir / "metrics.json")   # su existencia marca la corrida como terminada
            if (run_dir / "resume.pt").exists():
                (run_dir / "resume.pt").unlink()
            t = res["test"]
            print(f"  TEST acc {t['accuracy']:.4f} F1 {t['f1_macro']:.4f} CM {t['cm']} | "
                  f"{info['energy_kwh']} kWh | {t['sec_per_image_mean']*1000:.1f} ms/img")


def cmd_aggregate(a):
    out = Path(a.out_dir)
    runs = [json.load(open(p)) for p in sorted(out.glob("*_seed*/metrics.json"))]
    if not runs:
        raise SystemExit("No hay metrics.json en " + str(out))
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "balanced_accuracy", "kappa", "mcc",
            "roc_auc", "sec_per_image_mean"]
    per_run = []
    for r in runs:
        row = dict(model=r["model"], seed=r["seed"], best_epoch=r["best_epoch"], epochs_run=r["epochs_run"],
                   best_val_acc=r["best_val_acc"], energy_kwh=r["energy_kwh"], co2_kg=r["co2_kg"],
                   co2_g_per_epoch=r["co2_g_per_epoch"], train_minutes=r["train_minutes"],
                   test_n=r["test"]["n"], test_cm=json.dumps(r["test"]["cm"]))
        row.update({f"test_{k}": r["test"][k] for k in keys})
        for tag in ("phone", "robot", "robot2024", "robot2025"):
            if tag in r["test"]:
                row[f"{tag}_n"] = r["test"][tag]["n"]
                row[f"{tag}_accuracy"] = r["test"][tag]["accuracy"]
                row[f"{tag}_f1_macro"] = r["test"][tag]["f1_macro"]
        per_run.append(row)
    s2 = pd.DataFrame(per_run).sort_values(["model", "seed"])
    s2.to_csv(out / "TableS2_per_run.csv", index=False)

    num = [c for c in s2.columns if c not in ("model", "seed", "test_cm") and pd.api.types.is_numeric_dtype(s2[c])]
    g = s2.groupby("model")[num]
    mean, sd = g.mean(), g.std(ddof=1)
    cv = (sd / mean * 100).add_suffix("_CV%")
    t1 = mean.add_suffix("_mean").join(sd.add_suffix("_SD")).join(cv)
    t1 = t1.reindex([m for m in ALL_MODELS if m in t1.index])
    t1.to_csv(out / "Table1_mean_SD.csv")

    # Matriz de confusion sumada sobre semillas y la de cada semilla, para la Figura 2
    cms = {}
    for r in runs:
        cms.setdefault(r["model"], {})[str(r["seed"])] = r["test"]["cm"]
    json.dump(cms, open(out / "Figure2_confusion_matrices_by_seed.json", "w"), indent=2)

    pretty = pd.DataFrame({
        k: [f"{mean.loc[m, 'test_' + k]:.3f} ± {sd.loc[m, 'test_' + k]:.3f}" if f"test_{k}" in mean.columns else ""
            for m in t1.index] for k in ("precision_macro", "accuracy", "recall_macro", "f1_macro")},
        index=t1.index)
    pretty["energy_kWh"] = [f"{mean.loc[m, 'energy_kwh']:.3f}" if pd.notna(mean.loc[m, "energy_kwh"]) else "" for m in t1.index]
    pretty["CO2_g_per_epoch"] = [f"{mean.loc[m, 'co2_g_per_epoch']:.2f}" if pd.notna(mean.loc[m, "co2_g_per_epoch"]) else "" for m in t1.index]
    pretty["ms_per_image"] = [f"{mean.loc[m, 'test_sec_per_image_mean']*1000:.1f}" for m in t1.index]
    pretty.to_csv(out / "Table1_for_manuscript.csv")
    print(pretty.to_string())
    print(f"\nArchivos escritos en {out}: TableS2_per_run.csv, Table1_mean_SD.csv, "
          f"Table1_for_manuscript.csv, Figure2_confusion_matrices_by_seed.json")

    # Figura 2 (estilo del manuscrito): alta resolucion en <out>/figuras y, para la corrida
    # principal, PNG+PDF en results/figuras del repositorio (se suben a GitHub).
    import subprocess, sys
    fig_script = Path(__file__).resolve().parent / "scripts" / "figura2_stage1.py"
    main_out = Path(os.environ.get("STAGE1_OUT_DIR", "E:/stage1_runs")).resolve()
    targets = [(out / "figuras", ["png", "tiff", "pdf", "svg"])]
    if out.resolve() == main_out:
        targets.append((Path(__file__).resolve().parent / "results" / "figuras", ["png", "pdf"]))
    for dest, fmts in targets:
        for seed in ("42", "all"):
            r = subprocess.run([sys.executable, str(fig_script), "--runs", str(out), "--seed", seed,
                                "--out", str(dest), "--formats", *fmts], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[aviso] figura {seed}: {r.stderr[-300:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data_dir", required=True)
    t.add_argument("--out_dir", required=True)
    t.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    t.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    t.add_argument("--epochs", type=int, default=25)
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--batch_override", nargs="*", default=[], help="batch por modelo, p. ej. xception=16")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--manifest", default=None,
                   help="manifiesto CSV (columnas archivo, fuente) para metricas por fuente y por ano del robot")
    t.add_argument("--phone_pattern", default=None, help="alternativa al manifiesto: regex sobre la ruta")
    t.add_argument("--smoke", action="store_true", help="prueba rapida: 1 epoca, 1 semilla, pocos lotes")
    g = sub.add_parser("aggregate")
    g.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    cmd_train(a) if a.cmd == "train" else cmd_aggregate(a)


if __name__ == "__main__":
    main()
