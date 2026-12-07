"""Grelha final do Colored MNIST: Fishr sobre 5 divisões x 3 ruídos x 10 seeds.

Para cada (ruído, seed) lê data/cmnist/ref_{ruído}_{seed}.npz, gera as divisões
true, random, erm_errors, eiil e fishr_ei, treina o Fishr (hiperparâmetros do
artigo) nos 90% de treino com cada divisão e escreve:

  results/raw/cmnist.csv                 formato comum; method = nome da divisão,
                                         setting = 0.05 / 0.1 / 0.25,
                                         partition_purity contra o ambiente
                                         verdadeiro (true_env), como no resto
                                         do grupo
  results/cmnist/split_stats.csv         tamanhos dos grupos e se colapsou
  results/cmnist/erm_reference.csv       exatidão do ERM de referência (contexto)
  data/cmnist/preds/{ruído}_{seed}_{divisão}.npz
                                         predições no teste original e com as
                                         cores trocadas, para cmnist/xai.py

Uma divisão colapsada (grupo com < 5% do treino) é treinada e reportada na
mesma, marcada como falhada em split_stats.csv; não se remove.
Retoma onde parou: células já no CSV são saltadas (usar --overwrite para refazer).

Exemplos:
  python cmnist/run_grid.py                                 # tudo o que for possível
  python cmnist/run_grid.py --splits true random eiil       # sábado, antes do fishr_ei.py
  python cmnist/run_grid.py --splits erm_errors fishr_ei    # quando o fishr_ei.py existir
"""
import argparse
import time

import numpy as np
import torch

from common import (DATA_DIR, GRID_SEEDS, MIN_GROUP_FRACTION, NOISES, RAW_CSV,
                    RESULTS_DIR, SPLITS, accuracy, get_device, make_data,
                    predict, setting_name, swap_colors, train_fishr)
from grid_io import (RESULT_COLUMNS, RESULT_KEY, check_ref_matches, load_ref,
                     read_rows, upsert_rows)
from select_inference import hparams_for
import splits

PRED_DIR = DATA_DIR / "preds"
STATS_CSV = RESULTS_DIR / "split_stats.csv"
STATS_FIELDS = ["method", "setting", "seed", "n_env0", "n_env1",
                "min_group_fraction", "collapsed", "inference_n_steps", "inference_lr",
                "purity_true_env", "purity_color_group"]
ERM_CSV = RESULTS_DIR / "erm_reference.csv"


def done_keys():
    return {(r["method"], r["setting"], str(r["seed"]))
            for r in read_rows(RAW_CSV) if r.get("dataset") == "cmnist"}


def run_cell(noise, seed, wanted, device, args, done):
    setting = setting_name(noise)
    todo = [s for s in wanted if args.overwrite or (s, setting, str(seed)) not in done]
    if not todo:
        return
    ref = load_ref(noise, seed)
    data = make_data(noise, seed, args.mnist_root, device)
    check_ref_matches(ref, data)
    train, test = data["train"], data["test"]
    is_val = ref["is_val"].astype(bool)
    fit = torch.as_tensor(~is_val, device=device)
    test_x_cf = swap_colors(test["x"])
    inference_hp = hparams_for(noise)
    hp_override = {"steps": args.fishr_steps} if args.fishr_steps else None

    upsert_rows(ERM_CSV, [{
        "dataset": "cmnist", "method": "erm_reference", "setting": setting, "seed": seed,
        "train_acc": float(ref["train_acc"]), "test_acc": float(ref["test_acc"]),
    }], RESULT_KEY, RESULT_COLUMNS)

    for name in todo:
        if name in ("eiil", "fishr_ei") and name not in inference_hp:
            print("AVISO: sem hiperparâmetros escolhidos para %s a ruído %.2f; a usar os "
                  "valores por defeito. Correr select_inference.py primeiro." % (name, noise),
                  flush=True)
            if name == "fishr_ei":
                continue
        start = time.time()
        split = splits.make_split(name, ref, seed, inference_hp)
        stats = splits.split_stats(split, is_val)
        purity = splits.partition_purity(split[~is_val], ref["true_env"][~is_val])
        purity_group = splits.partition_purity(split[~is_val], ref["group"][~is_val])
        env = torch.as_tensor(split, dtype=torch.float32, device=device)
        model, metrics = train_fishr(train["x"][fit], train["y"][fit], env[fit],
                                     test["x"], test["y"], seed=seed, hp=hp_override)
        _, test_logits = predict(model, test["x"])
        _, cf_logits = predict(model, test_x_cf)

        PRED_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            PRED_DIR / ("%.2f_%d_%s.npz" % (noise, seed, name)),
            pred=(test_logits > 0).cpu().numpy().astype(np.int8),
            pred_cf=(cf_logits > 0).cpu().numpy().astype(np.int8),
            y=test["y"].cpu().numpy().astype(np.int8),
            color=test["color"].cpu().numpy().astype(np.int8),
            digit_lt5=test["digit_lt5"].cpu().numpy().astype(np.int8),
        )
        upsert_rows(RAW_CSV, [{
            "dataset": "cmnist", "method": name, "setting": setting, "seed": seed,
            "train_acc": round(metrics["train_acc"], 5),
            "test_acc": round(metrics["test_acc"], 5),
            "worst_group_acc": "", "partition_purity": round(purity, 5),
        }], RESULT_KEY, RESULT_COLUMNS)
        hp = inference_hp.get(name) or (splits.EIIL_DEFAULT if name == "eiil" else {})
        upsert_rows(STATS_CSV, [{
            "method": name, "setting": setting, "seed": seed,
            "n_env0": stats["n_env0"], "n_env1": stats["n_env1"],
            "min_group_fraction": round(stats["min_group_fraction"], 4),
            "collapsed": int(stats["min_group_fraction"] < MIN_GROUP_FRACTION),
            "inference_n_steps": hp.get("n_steps", ""), "inference_lr": hp.get("lr", ""),
            "purity_true_env": round(purity, 5), "purity_color_group": round(purity_group, 5),
        }], ("method", "setting", "seed"), STATS_FIELDS)
        flag = "  COLAPSOU" if stats["min_group_fraction"] < MIN_GROUP_FRACTION else ""
        print("%s seed=%d %-10s treino %.3f teste %.3f pureza %.3f (%.0fs)%s" % (
            setting, seed, name, metrics["train_acc"], metrics["test_acc"], purity,
            time.time() - start, flag), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--noises", type=float, nargs="+", default=list(NOISES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(GRID_SEEDS))
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    parser.add_argument("--mnist-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fishr-steps", type=int, default=None, help="só para testes rápidos")
    args = parser.parse_args()

    wanted = list(args.splits)
    if "fishr_ei" in wanted and not splits.shared_available():
        print("AVISO: shared/fishr_ei.py ainda não existe; a saltar fishr_ei.", flush=True)
        wanted.remove("fishr_ei")
    device = get_device()
    print("device:", device, "divisões:", wanted, flush=True)
    done = done_keys()
    for noise in args.noises:
        for seed in args.seeds:
            run_cell(noise, seed, wanted, device, args, done)
    print("CSV:", RAW_CSV)


if __name__ == "__main__":
    main()
