# -*- coding: utf-8 -*-
"""Verifica que una copia del dataset sea identica byte a byte al manifiesto (SHA-256)
y que train/val/test/clase de cada imagen coincidan con la particion por grupos."""
import hashlib, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

root, manifest = Path(sys.argv[1]), sys.argv[2]
man = pd.read_csv(manifest)
col = "split_nuevo" if "split_nuevo" in man.columns else "split"
man = man[man[col].isin(["train", "val", "test"])]
expected = {(s, c, a): h for s, c, a, h in zip(man[col], man["clase"], man["archivo"], man["sha256"])}
found = {(p.parent.parent.name, p.parent.name, p.name): p for p in root.glob("*/*/*") if p.is_file()}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

keys = sorted(set(expected) & set(found))
with ThreadPoolExecutor(8) as ex:
    bad = [k for k, h in zip(keys, ex.map(lambda k: sha(found[k]), keys)) if h != expected[k]]
falt, sobr = set(expected) - set(found), set(found) - set(expected)
print(f"esperadas {len(expected)} | encontradas {len(found)} | faltan {len(falt)} | sobran {len(sobr)} | sha distinto {len(bad)}")
for x in list(falt)[:5] + list(sobr)[:5] + bad[:5]:
    print("  ", x)
sys.exit(0 if not (falt or sobr or bad) else 1)
