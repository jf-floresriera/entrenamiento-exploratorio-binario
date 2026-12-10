# -*- coding: utf-8 -*-
"""
Auditoria de fuga entre particiones: busca imagenes identicas o casi identicas
entre train / val / test usando SHA-256 (exactas) y dHash de 64 bits (casi iguales:
mismo encuadre, otro recorte, compresion o desenfoque leve, p. ej. una "Bad"
sintetica generada a partir de una "Good" de test).

Uso:
    python scripts/audit_near_duplicates.py --data_dir F:/experiments_binary/cls_data_combined --out results/audit

Escribe SOLO conteos y nombres de archivo (sin rutas absolutas ni imagenes):
    results/audit/summary.json
    results/audit/cross_split_pairs.csv   (split_a, file_a, split_b, file_b, hamming)
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def dhash(path, size=8):
    img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="results/audit")
    ap.add_argument("--max_hamming", type=int, default=4, help="0-64; <=4 se considera casi identica")
    a = ap.parse_args()
    root, out = Path(a.data_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    items = []  # (split, class, name, sha, dhash)
    for s in SPLITS:
        for p in sorted((root / s).rglob("*")):
            if p.suffix.lower() in EXT:
                try:
                    items.append((s, p.parent.name, p.name, sha(p), dhash(p)))
                except Exception as e:
                    print("no se pudo leer", p.name, e)
    print(f"{len(items)} imagenes leidas")

    by_sha = {}
    for it in items:
        by_sha.setdefault(it[3], []).append(it)
    exact_cross = [g for g in by_sha.values() if len({x[0] for x in g}) > 1]

    hashes = np.array([it[4] for it in items], dtype=np.uint64)
    splits = np.array([it[0] for it in items])
    pairs = []
    for i in range(len(items)):
        x = np.bitwise_xor(hashes[i + 1:], hashes[i])
        # popcount de 64 bits
        d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        for j in np.nonzero((d <= a.max_hamming) & (splits[i + 1:] != splits[i]))[0]:
            k = i + 1 + j
            pairs.append((items[i][0], f"{items[i][1]}/{items[i][2]}",
                          items[k][0], f"{items[k][1]}/{items[k][2]}", int(d[j])))

    with open(out / "cross_split_pairs.csv", "w", encoding="utf-8") as f:
        f.write("split_a,file_a,split_b,file_b,hamming\n")
        for r in pairs:
            f.write(",".join(map(str, r)) + "\n")
    counts = {s: int((splits == s).sum()) for s in SPLITS}
    summary = dict(images=counts, exact_duplicate_groups_across_splits=len(exact_cross),
                   near_duplicate_pairs_across_splits=len(pairs), max_hamming=a.max_hamming,
                   pairs_by_split_combo={})
    for r in pairs:
        key = "&".join(sorted((r[0], r[2])))
        summary["pairs_by_split_combo"][key] = summary["pairs_by_split_combo"].get(key, 0) + 1
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
