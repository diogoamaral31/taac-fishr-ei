"""Leitura dos .npz de referência e escrita incremental dos CSV."""
import contextlib
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

from common import ROOT, ref_path

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from shared.results_io import COLUMNS  # noqa: E402  formato comum do grupo


def load_ref(noise, seed):
    path = ref_path(noise, seed)
    if not path.exists():
        raise FileNotFoundError("%s não existe; correr primeiro cmnist/reference.py" % path)
    with np.load(path) as npz:
        return {key: npz[key] for key in npz.files}


def check_ref_matches(ref, data):
    y = data["train"]["y"].cpu().numpy().astype(np.int8)
    if not np.array_equal(ref["y"], y):
        raise ValueError("o .npz de referência não corresponde aos dados gerados "
                         "(MNIST diferente ou código de dados alterado?)")


@contextlib.contextmanager
def file_lock(path, timeout=600):
    """Lock simples entre processos (ficheiro .lock criado com O_EXCL).

    Permite correr vários scripts em paralelo (p.ex. um por ruído) a escrever
    no mesmo CSV/JSON sem perder linhas.
    """
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.time() - start > timeout:
                # lock órfão de um processo que morreu: assume-se e continua
                try:
                    os.remove(str(lock))
                except OSError:
                    pass
                start = time.time()
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            os.remove(str(lock))
        except OSError:
            pass


def upsert_rows(path, rows, key_fields, fieldnames):
    """Junta `rows` ao CSV, substituindo linhas com a mesma chave."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path):
        _upsert_rows(path, rows, key_fields, fieldnames)


def _upsert_rows(path, rows, key_fields, fieldnames):
    keys = {tuple(str(row[k]) for k in key_fields) for row in rows}
    kept = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f)
                    if tuple(str(r.get(k)) for k in key_fields) not in keys]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(kept)
        writer.writerows(rows)


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


RESULT_KEY = ("dataset", "method", "setting", "seed")
RESULT_COLUMNS = COLUMNS
