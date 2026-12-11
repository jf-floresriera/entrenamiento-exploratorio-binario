# -*- coding: utf-8 -*-
"""
Supervisor tolerante a fallos de la corrida principal de la Etapa 1.

Que hace:
  * Lanza cada combinacion modelo x semilla en un SUBPROCESO propio
    (stage1_iqa_benchmark.py train --models M --seeds S). Si una se cae
    (error de CUDA, disco USB desconectado, etc.) las demas no se pierden.
  * Reintenta cada corrida fallida (por defecto 3 intentos). Las CNN reanudan
    desde la ultima epoca guardada (resume.pt); los YOLO se repiten desde cero.
  * Si falta memoria de GPU, reintenta esa corrida con batch 16 y lo anota en
    results/BITACORA.md (regla 4 de AGENTS.md).
  * Candado de instancia unica: si ya hay un supervisor vivo, el segundo sale.
    (Ayer dos corridas simultaneas se pisaron en la misma carpeta.)
  * Mantiene el PC despierto mientras corre (sin cambiar la configuracion de energia).
  * Espera a que el disco E: y la GPU esten disponibles antes de empezar.
  * Escribe ESTADO.txt / ESTADO.json en OUT_DIR con el avance y logs por corrida.
  * Al terminar: agrega las tablas, copia a results/ solo tablas e historiales,
    escribe COMPLETADO.txt y quita el arranque automatico.

Uso:  E:\\envs\\stage1\\python.exe -u scripts\\supervisor.py
Relanzar es siempre seguro: salta lo terminado y reanuda lo incompleto.
"""
import argparse
import ctypes
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "stage1_iqa_benchmark.py"
ALL_MODELS = ["resnet50", "densenet201", "inceptionv3", "xception", "yolov8n_cls", "yolo11n_cls"]
STARTUP_CMD = Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs/Startup/stage1_iqa_entrenamiento.cmd"


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Log:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg, also=None):
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if also:
            with open(also, "a", encoding="utf-8") as f:
                f.write(line + "\n")


PUBLISH = True   # False en pruebas (--epochs): no tocar results/ ni la bitacora
PUSH = True      # subir results/ a GitHub tras cada corrida terminada


def publish_results(out: Path, log, msg):
    """Copia a results/ SOLO tablas agregadas, metricas por corrida e historiales (sin imagenes,
    pesos ni CSV por imagen) y, si PUSH, hace commit y push de results/ a la rama actual."""
    if not PUBLISH:
        return
    res = REPO / "results"
    try:
        subprocess.run([sys.executable, "-u", str(SCRIPT), "aggregate", "--out_dir", str(out)], cwd=str(REPO),
                       capture_output=True, text=True)
        (res / "histories").mkdir(parents=True, exist_ok=True)
        (res / "metricas_por_corrida").mkdir(parents=True, exist_ok=True)
        for f in ("Table1_for_manuscript.csv", "Table1_mean_SD.csv", "TableS2_per_run.csv",
                  "Figure2_confusion_matrices_by_seed.json", "ESTADO.txt"):
            if (out / f).exists():
                shutil.copy2(out / f, res / f)
        for d in out.glob("*_seed*"):
            if (d / "history.csv").exists():
                shutil.copy2(d / "history.csv", res / "histories" / f"{d.name}.csv")
            if (d / "metrics.json").exists():
                shutil.copy2(d / "metrics.json", res / "metricas_por_corrida" / f"{d.name}_metrics.json")
    except Exception as e:
        log(f"[aviso] no se pudo copiar a results/: {e}")
        return
    if not PUSH:
        return
    git = ["git", "-C", str(REPO)]
    try:
        subprocess.run(git + ["add", "results"], capture_output=True)
        r = subprocess.run(git + ["commit", "-m", msg, "--", "results"], capture_output=True, text=True)
        if r.returncode != 0 and "nothing" not in (r.stdout + r.stderr):
            log(f"[aviso] git commit: {(r.stdout + r.stderr)[-300:]}")
        r = subprocess.run(git + ["push", "-u", "origin", "HEAD"], capture_output=True, text=True, timeout=180)
        log("Reporte subido a GitHub." if r.returncode == 0 else f"[aviso] git push fallo (se reintenta en la "
            f"siguiente corrida): {r.stderr[-300:]}")
    except Exception as e:
        log(f"[aviso] git: {e}")


def bitacora(msg):
    if not PUBLISH:
        return
    p = REPO / "results" / "BITACORA.md"
    with open(p, "a", encoding="utf-8") as f:
        f.write(f"- {now()} — {msg}\n")


# ---------------------------------------------------------------- candado
def acquire_lock(out: Path, log):
    import psutil
    lock = out / "supervisor.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
            if pid != os.getpid() and psutil.pid_exists(pid):
                cmd = " ".join(psutil.Process(pid).cmdline())
                if "supervisor.py" in cmd:
                    log(f"Ya hay un supervisor corriendo (PID {pid}). Esta ventana no hace nada.")
                    return False
        except Exception:
            pass
        log("Candado viejo de una corrida que se cayo: se reemplaza.")
    lock.write_text(str(os.getpid()))
    return True


def release_lock(out: Path):
    lock = out / "supervisor.lock"
    try:
        if lock.exists() and lock.read_text().strip() == str(os.getpid()):
            lock.unlink()
    except Exception:
        pass


def keep_awake(on=True):
    """Evita que Windows suspenda el equipo mientras este proceso viva."""
    try:
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_AWAYMODE = 0x80000000, 0x00000001, 0x00000040
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_AWAYMODE if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


# ---------------------------------------------------------------- prerequisitos
def wait_prereqs(a, log):
    while True:
        missing = [p for p in (a.data_dir, a.manifest) if p and not Path(p).exists()]
        if missing:
            log(f"Esperando el disco/datos: no existe {missing}. Reintento en 60 s (conecta el disco E:).")
            time.sleep(60)
            continue
        r = subprocess.run([sys.executable, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            log(f"La GPU no esta disponible (codigo {r.returncode}). Reintento en 60 s. {r.stderr[-300:]}")
            time.sleep(60)
            continue
        return


def snapshot_env(out: Path, log):
    d = out / "logs"
    d.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        frz = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        (d / f"pip_freeze_{stamp}.txt").write_text(frz, encoding="utf-8")
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
        (d / f"nvidia_smi_{stamp}.txt").write_text(smi, encoding="utf-8")
        git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "stage1_iqa_benchmark.py",
                                "scripts"], capture_output=True, text=True).stdout.strip()
        (d / f"codigo_{stamp}.txt").write_text(
            f"commit {git}\ncambios sin commit:\n{dirty}\npython {sys.version}\n", encoding="utf-8")
        shutil.copy2(SCRIPT, d / f"stage1_iqa_benchmark_{stamp}.py")   # copia exacta del codigo usado
    except Exception as e:
        log(f"[aviso] no se pudo guardar el entorno: {e}")


# ---------------------------------------------------------------- estado
def write_state(out: Path, jobs, current=None, last_line=""):
    done = sum(j["status"] == "terminada" for j in jobs)
    lines = [f"Avance Etapa 1 — actualizado {now()}",
             f"Terminadas: {done}/{len(jobs)}" + (f"   (en curso: {current})" if current else ""),
             f"Ultima linea: {last_line.strip()}", ""]
    for j in jobs:
        extra = f"  {j['minutes']:.0f} min" if j.get("minutes") else ""
        extra += f"  intentos {j['attempts']}" if j["attempts"] else ""
        extra += f"  batch {j['batch']}" if j.get("batch") else ""
        lines.append(f"  {j['run']:<24} {j['status']:<12}{extra}")
    (out / "ESTADO.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp = out / "ESTADO.json.tmp"
    tmp.write_text(json.dumps(dict(updated=now(), jobs=jobs), indent=2), encoding="utf-8")
    os.replace(tmp, out / "ESTADO.json")


# ---------------------------------------------------------------- una corrida
def run_job(a, j, jobs, out: Path, log):
    run_log = out / "logs" / f"{j['run']}.log"
    cmd = [sys.executable, "-u", str(SCRIPT), "train", "--data_dir", a.data_dir, "--out_dir", str(out),
           "--models", j["model"], "--seeds", str(j["seed"])]
    if a.manifest:
        cmd += ["--manifest", a.manifest]
    if j.get("batch"):
        cmd += ["--batch_override", f"{j['model']}={j['batch']}"]
    if a.epochs:                                     # solo para pruebas; la corrida real usa 25
        cmd += ["--epochs", str(a.epochs)]
    log(f">>> {j['run']} intento {j['attempts']}: {' '.join(cmd[2:])}", also=run_log)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    oom = False
    t0 = time.time()
    with open(run_log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        last_state = 0.0
        for line in p.stdout:
            f.write(line); f.flush()
            if "Warning" in line or "warnings.warn" in line or "self.tracker = Emissions" in line:
                continue                              # ruido: queda en el log de la corrida
            print(f"    {line}", end="", flush=True)
            if "out of memory" in line.lower():
                oom = True
            if time.time() - last_state > 20 or line.lstrip().startswith(("ep ", "TEST", "[reanudado]")):
                write_state(out, jobs, j["run"], line)
                last_state = time.time()
        code = p.wait()
    j["minutes"] = (j.get("minutes") or 0) + (time.time() - t0) / 60
    ok = code == 0 and (out / j["run"] / "metrics.json").exists()
    return ok, code, oom


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    # Copia byte a byte en el SSD interno (el USB da ~20 MB/s en lecturas aleatorias);
    # se verifica con SHA-256 al arrancar y, si falla, se usa el original en E:.
    # Rutas: argumento > variable de entorno (scripts/config_local.cmd) > valor de este PC
    env = os.environ.get
    ap.add_argument("--data_dir", default=env("STAGE1_DATA_DIR", "G:/stage1_data/cls_data_grouped"))
    ap.add_argument("--data_dir_fallback", default=env("STAGE1_DATA_FALLBACK", "E:/experiments_binary/cls_data_grouped"))
    ap.add_argument("--out_dir", default=env("STAGE1_OUT_DIR", "E:/stage1_runs"))
    ap.add_argument("--manifest", default=env("STAGE1_MANIFEST",
                                              "E:/experiments_binary/cls_data_grouped/manifiesto_grouped.csv"))
    ap.add_argument("--no_push", action="store_true", help="no subir results/ a GitHub")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    ap.add_argument("--max_retries", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=None, help="solo pruebas; por defecto el del protocolo (25)")
    a = ap.parse_args()
    global PUBLISH
    PUBLISH = a.epochs is None
    global PUSH
    PUSH = PUBLISH and not a.no_push
    os.environ.setdefault("TORCH_HOME", "E:/envs/cache/torch")
    os.environ.setdefault("HF_HOME", "E:/envs/cache/hf")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "logs" / "supervisor.log")
    if not acquire_lock(out, log):
        return 0
    keep_awake(True)
    try:
        log("=" * 70)
        log(f"Supervisor iniciado (PID {os.getpid()}). Datos: {a.data_dir}  Salida: {out}")
        if a.data_dir_fallback and a.data_dir != a.data_dir_fallback:
            ok = Path(a.data_dir).exists() and subprocess.run(
                [sys.executable, str(REPO / "scripts" / "verificar_copia.py"), a.data_dir, a.manifest]).returncode == 0
            if not ok:
                log(f"[aviso] la copia {a.data_dir} no esta o no coincide con el manifiesto; "
                    f"se usa el original {a.data_dir_fallback} (mismas imagenes, mas lento).")
                bitacora(f"Copia en SSD no valida; se entrena desde {a.data_dir_fallback}.")
                a.data_dir = a.data_dir_fallback
            else:
                log("Copia del dataset en SSD verificada (SHA-256 identico al manifiesto).")
        wait_prereqs(a, log)
        snapshot_env(out, log)

        prev = {}
        if (out / "ESTADO.json").exists():
            try:
                prev = {j["run"]: j for j in json.loads((out / "ESTADO.json").read_text(encoding="utf-8"))["jobs"]}
            except Exception:
                prev = {}
        jobs = []
        for s in a.seeds:
            for m in a.models:
                run = f"{m}_seed{s}"
                j = dict(run=run, model=m, seed=s, status="pendiente", attempts=0, minutes=None, batch=None)
                if run in prev:
                    j.update(batch=prev[run].get("batch"), minutes=prev[run].get("minutes"))
                if (out / run / "metrics.json").exists():
                    j["status"] = "terminada"
                elif (out / run).exists():
                    j["status"] = "incompleta"
                jobs.append(j)
        n_done = sum(j["status"] == "terminada" for j in jobs)
        log(f"Corridas: {n_done}/{len(jobs)} terminadas; "
            f"incompletas (se reanudan): {[j['run'] for j in jobs if j['status'] == 'incompleta']}")
        bitacora(f"Supervisor iniciado: {n_done}/{len(jobs)} corridas terminadas.")
        write_state(out, jobs)

        for pasada in (1, 2):                        # 2a pasada: reintenta las que fallaron en la 1a
            for j in jobs:
                if j["status"] == "terminada":
                    continue
                if pasada == 2 and j["status"] != "fallida":
                    continue
                tries = 0
                while tries < a.max_retries:
                    tries += 1
                    j["attempts"] += 1
                    j["status"] = "en curso"
                    write_state(out, jobs, j["run"])
                    ok, code, oom = run_job(a, j, jobs, out, log)
                    if ok:
                        j["status"] = "terminada"
                        log(f"<<< {j['run']} terminada ({j['minutes']:.1f} min acumulados)")
                        write_state(out, jobs)
                        n = sum(x["status"] == "terminada" for x in jobs)
                        publish_results(out, log, f"Resultados Etapa 1: {j['run']} terminada ({n}/{len(jobs)})")
                        break
                    j["status"] = "fallida"
                    log(f"!!! {j['run']} fallo (codigo {code}){' por memoria de GPU' if oom else ''}.")
                    if oom and (j.get("batch") or 32) > 16:
                        j["batch"] = 16
                        bitacora(f"{j['run']}: sin memoria de GPU con batch 32; se reintenta con batch 16 "
                                 f"(desviacion del protocolo, regla 4).")
                    bitacora(f"{j['run']}: fallo intento {j['attempts']} (codigo {code}); log en "
                             f"{out / 'logs' / (j['run'] + '.log')}.")
                    write_state(out, jobs)
                    wait_prereqs(a, log)             # si se desconecto el disco o la GPU, espera
                    time.sleep(30)
                write_state(out, jobs)

        failed = [j["run"] for j in jobs if j["status"] != "terminada"]
        log("Generando tablas (aggregate)...")
        subprocess.run([sys.executable, "-u", str(SCRIPT), "aggregate", "--out_dir", str(out)], cwd=str(REPO))
        res = REPO / "results" if PUBLISH else out / "_results_prueba"
        (res / "histories").mkdir(parents=True, exist_ok=True)
        for f in ("Table1_for_manuscript.csv", "Table1_mean_SD.csv", "TableS2_per_run.csv",
                  "Figure2_confusion_matrices_by_seed.json"):
            if (out / f).exists():
                shutil.copy2(out / f, res / f)
        for d in out.glob("*_seed*"):
            if (d / "history.csv").exists():
                shutil.copy2(d / "history.csv", res / "histories" / f"{d.name}.csv")
        if failed:
            log(f"TERMINADO CON FALLAS: {failed}. Revisa los logs en {out / 'logs'}. "
                f"Relanzar el supervisor las reintenta.")
            bitacora(f"Corrida principal terminada con fallas: {failed}.")
        else:
            (out / "COMPLETADO.txt").write_text(f"{len(jobs)}/{len(jobs)} corridas terminadas {now()}\n",
                                                encoding="utf-8")
            log("TODAS LAS CORRIDAS TERMINARON. Tablas copiadas a results/.")
            bitacora("Corrida principal completa (18/18). Tablas en results/.")
            if PUBLISH and STARTUP_CMD.exists():
                STARTUP_CMD.unlink()
                log("Arranque automatico desactivado (ya no hace falta).")
        write_state(out, jobs)
        publish_results(out, log, "Resultados Etapa 1: corrida principal " +
                        ("completa" if not failed else f"terminada con fallas {failed}"))
        return 0 if not failed else 1
    finally:
        keep_awake(False)
        release_lock(out)


if __name__ == "__main__":
    sys.exit(main())
