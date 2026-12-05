"""Converte os resultados já corridos para o formato pedido para o notebook final.

Não volta a treinar nada. Faz duas coisas:

1. setting passa de "noise=0.05" para o número simples "0.05" / "0.1" / "0.25"
   em results/raw/cmnist.csv e nos CSV de results/cmnist/.
2. partition_purity de results/raw/cmnist.csv passa a ser medida contra o
   ambiente verdadeiro (true_env), como no resto do grupo. Para isso volta a
   gerar cada divisão a partir do .npz de referência (mesma seed e mesmos
   hiperparâmetros) e confirma que os tamanhos dos grupos batem com os de
   split_stats.csv. A pureza contra os grupos cor concorda / discorda fica em
   split_stats.csv (coluna purity_color_group).

Pode correr-se mais de uma vez.
"""
import time

import numpy as np

from common import RAW_CSV, RESULTS_DIR, parse_setting, setting_name
from grid_io import RESULT_COLUMNS, load_ref, read_rows
from run_grid import ERM_CSV, STATS_CSV, STATS_FIELDS
from select_inference import SELECTION_CSV, SELECTION_FIELDS, hparams_for
import csv
import splits


def write_rows(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)


def fix_settings(path, fieldnames):
    rows = read_rows(path)
    if not rows:
        return rows
    for r in rows:
        r["setting"] = setting_name(parse_setting(r["setting"]))
    write_rows(path, rows, fieldnames)
    print("setting convertido em", path)
    return rows


def main():
    for path, fields in ((ERM_CSV, RESULT_COLUMNS), (SELECTION_CSV, SELECTION_FIELDS)):
        fix_settings(path, fields)
    raw = fix_settings(RAW_CSV, RESULT_COLUMNS)
    stats = fix_settings(STATS_CSV, STATS_FIELDS)
    stats_by_key = {(r["method"], r["setting"], str(r["seed"])): r for r in stats}

    mismatches = []
    refs = {}
    for r in raw:
        if r.get("dataset") != "cmnist":
            continue
        noise, seed, name = parse_setting(r["setting"]), int(r["seed"]), r["method"]
        key = (noise, seed)
        if key not in refs:
            refs.clear()
            refs[key] = load_ref(noise, seed)
        ref = refs[key]
        is_val = ref["is_val"].astype(bool)
        start = time.time()
        split = splits.make_split(name, ref, seed, hparams_for(noise))
        n_env1 = int(split[~is_val].sum())
        purity_env = splits.partition_purity(split[~is_val], ref["true_env"][~is_val])
        purity_cg = splits.partition_purity(split[~is_val], ref["group"][~is_val])
        r["partition_purity"] = round(purity_env, 5)
        st = stats_by_key.get((name, r["setting"], str(seed)))
        if st is not None:
            if str(st.get("n_env1")) != str(n_env1):
                mismatches.append((r["setting"], seed, name, st.get("n_env1"), n_env1))
            st["purity_true_env"] = round(purity_env, 5)
            st["purity_color_group"] = round(purity_cg, 5)
        print("%s seed=%d %-10s pureza amb. %.3f  cor %.3f  (%.0fs)" % (
            r["setting"], seed, name, purity_env, purity_cg, time.time() - start), flush=True)

    write_rows(RAW_CSV, raw, RESULT_COLUMNS)
    write_rows(STATS_CSV, stats, STATS_FIELDS)
    print("escrito", RAW_CSV, "e", STATS_CSV)
    if mismatches:
        print("AVISO: %d divisões regeneradas com tamanhos diferentes dos da grelha:" % len(mismatches))
        for m in mismatches:
            print("  setting=%s seed=%d %s: grelha n_env1=%s, agora %d" % m)
    else:
        print("OK: todas as divisões regeneradas batem com split_stats.csv")


if __name__ == "__main__":
    main()
