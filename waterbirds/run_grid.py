"""Grelha final do Waterbirds: Fishr treinado sobre 5 divisões do treino x seeds.

Divisões (coluna `method`, iguais ao CMNIST): true, random, erm_errors, eiil, fishr_ei.
Mais duas linhas de referência: `erm` (o ERM de referência de reference.py) e `erm_control`
(ERM parado no passo do anneal, o controlo do confound do calendário).

Para cada seed e divisão treina o Fishr (regressão logística sobre features fixas) numa grelha
de lambda x l2. A divisão inferida NUNCA usa o teste:
    erm_errors : error_split(pred do ERM de referência, y)
    eiil       : waterbirds/eiil.py sobre os gradientes do ERM de referência
    fishr_ei   : shared.fishr_ei.infer_envs sobre os mesmos gradientes

REGRA DE SELEÇÃO (README): por método, lambda, l2 e (no EIIL) passos/lr da inferência são
escolhidos pela worst-group accuracy na VALIDAÇÃO oficial do Waterbirds, média das seeds. O
teste só é lido para reportar. Escreve:
    results/raw/waterbirds.csv        formato comum, setting = "default"
    waterbirds/grid_val.csv           grelha completa com val_wga (não vai para results/)
    waterbirds/selected_hparams.json  o que a regra escolheu
    waterbirds/diagnostics.csv        tamanho dos grupos, pureza, colapso, por (seed, divisão)
    data/waterbirds/preds_seed*.npz   predições de teste (para a árvore substituta)

    python waterbirds/reference.py          # primeiro
    python waterbirds/run_grid.py           # grelha completa, 10 seeds
    python waterbirds/run_grid.py --quick   # teste rápido do pipeline (2 seeds, grelha mínima)
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared.fishr_ei import error_split, infer_envs, partition_purity  # noqa: E402
from shared.results_io import write_rows  # noqa: E402
from shared.seeds import SEEDS_WATERBIRDS  # noqa: E402
from waterbirds.common import (DEV, REF_DIR, group_accuracies, load_all, make_envs,  # noqa: E402
                               predict, train_one)
from waterbirds.eiil import eiil_split  # noqa: E402

HERE = Path(__file__).resolve().parent
GRID_CSV, DIAG_CSV, SEL_JSON = HERE / "grid_val.csv", HERE / "diagnostics.csv", HERE / "selected_hparams.json"
SPLITS = ["true", "random", "erm_errors", "eiil", "fishr_ei"]
EIIL_CANDIDATES = [(2000, 1e-2), (10000, 1e-3)]       # (passos, lr) da inferência do EIIL
DEFAULT_LAMBDAS = [1e2, 1e3, 1e4, 1e5, 1e6]           # lambda >= 1e5 já satura
DEFAULT_L2S = [1e-3, 1e-2, 1e-1]


def evaluate(D, w, b):
    pred_te = predict(D["Xte"], w, b)
    te_g, te_acc_unw = group_accuracies(pred_te, D["yte"], D["gte"])
    va_g, _ = group_accuracies(predict(D["Xva"], w, b), D["yva"], D["gva"])
    tr_acc = float((predict(D["Xtr"], w, b) == D["ytr"]).mean())
    return dict(train_acc=tr_acc, test_acc=float((te_g * D["train_w"]).sum()),  # convenção do README
                worst_group_acc=float(te_g.min()), val_wga=float(va_g.min()),
                test_acc_unweighted=te_acc_unw), pred_te


def inferred_splits(ref, seed, D, eiil_candidates):
    """Divisões do treino para a seed. Devolve {nome: (split int8, infer_str, info)}."""
    out = {}
    out["true"] = (make_envs(D["gtr"], seed, "true", 0.9).astype(np.int8), "", {})
    out["random"] = (make_envs(D["gtr"], seed, "random", 0.9).astype(np.int8), "", {})
    out["erm_errors"] = (error_split(ref["pred"], ref["y"]), "", {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")               # o aviso de colapso fica no diagnóstico
        _, s, info = infer_envs(ref["grads"], ref["y"], n_steps=100, seed=seed, return_info=True)
    out["fishr_ei"] = (s, "", info)
    for steps, lr in eiil_candidates:
        s, obj = eiil_split(ref["grads"], ref["theta"], steps, lr, seed, DEV)
        out[f"eiil|steps={steps},lr={lr:g}"] = (s, f"steps={steps},lr={lr:g}", {"objective": obj})
    return out


def run_seed(D, seed, args):
    ref = np.load(REF_DIR / f"ref_{seed}.npz")
    agree = ref["true_env"]
    rows, diag, preds = [], [], {}
    theta = torch.tensor(ref["theta"], device=DEV)
    w0, b0 = theta[:-1].clone(), theta[-1].clone()

    # ERM de referência (a linha `erm` do CSV)
    m, p = evaluate(D, w0, b0)
    rows.append(dict(method="erm", setting=f"l2={float(ref['l2']):g}", infer="", seed=seed,
                     partition_purity=np.nan, **m))
    preds[f"erm|{seed}"] = p

    # controlo do confound: ERM parado no passo do anneal
    for l2 in args.l2s:
        w, b = train_one(D["Xtr"], D["Ytr"], torch.tensor(make_envs(D["gtr"], seed, "random", 0.9),
                         device=DEV), "erm", 0.0, l2, seed, args.anneal, args.anneal, args.bs, args.lr)
        m, p = evaluate(D, w, b)
        rows.append(dict(method="erm_control", setting=f"l2={l2:g}", infer="", seed=seed,
                         partition_purity=np.nan, **m))
        preds[f"erm_control|l2={l2:g}|{seed}"] = p

    for key, (split, infer, info) in inferred_splits(ref, seed, D, args.eiil_candidates).items():
        method = key.split("|")[0]
        frac1 = float(split.mean())
        purity = partition_purity(split, agree) if 0 < split.sum() < len(split) else np.nan
        failed = not (0 < split.sum() < len(split))
        diag.append(dict(seed=seed, method=method, infer=infer, frac_group1=frac1,
                         min_group_frac=min(frac1, 1 - frac1), purity=purity, failed=failed,
                         **{k: v for k, v in info.items() if k in ("objective", "steps", "converged")}))
        env = torch.tensor(split.astype(np.int64), device=DEV)
        for lam, l2 in itertools.product(args.lambdas, args.l2s):
            setting = f"lambda={lam:g},l2={l2:g}"
            if failed:     # grupo vazio: não dá para treinar; fica registado, não é removido
                rows.append(dict(method=method, setting=setting, infer=infer, seed=seed,
                                 partition_purity=np.nan, train_acc=np.nan, test_acc=np.nan,
                                 worst_group_acc=np.nan, val_wga=np.nan, test_acc_unweighted=np.nan))
                continue
            t0 = time.time()
            w, b = train_one(D["Xtr"], D["Ytr"], env, "fishr", lam, l2, seed, args.steps,
                             args.anneal, args.bs, args.lr)
            m, p = evaluate(D, w, b)
            rows.append(dict(method=method, setting=setting, infer=infer, seed=seed,
                             partition_purity=purity, **m))
            preds[f"{method}|{infer}|{setting}|{seed}"] = p
            print(f"  seed={seed} {method:10s} {infer:18s} {setting:20s} val_wga={m['val_wga']:.3f} "
                  f"test_wga={m['worst_group_acc']:.3f} purity={purity:.3f} ({time.time() - t0:.1f}s)",
                  flush=True)
    return rows, diag, preds


def select(grid):
    """Por método, a configuração (infer, setting) com maior val_wga médio (só validação)."""
    chosen = {}
    for method, g in grid.groupby("method"):
        stats = g.groupby(["infer", "setting"], dropna=False)["val_wga"].agg(["mean", "count"])
        stats = stats[stats["count"] == stats["count"].max()]       # só configs completas
        infer, setting = stats["mean"].idxmax()
        chosen[method] = dict(infer="" if pd.isna(infer) else infer, setting=setting,
                              val_wga_mean=float(stats["mean"].max()))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_WATERBIRDS)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--anneal", type=int, default=300)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    ap.add_argument("--l2s", type=float, nargs="+", default=DEFAULT_L2S)
    ap.add_argument("--resume", action="store_true", help="salta as seeds já em grid_val.csv")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    args.eiil_candidates = EIIL_CANDIDATES
    if args.quick:
        args.seeds, args.lambdas, args.l2s = args.seeds[:2], [1e3], [1e-2]
        args.steps, args.anneal, args.eiil_candidates = 200, 60, [(200, 1e-2)]

    D = load_all()
    print("device:", DEV, "| seeds:", args.seeds, "| lambdas:", args.lambdas, "| l2s:", args.l2s)
    grid = pd.read_csv(GRID_CSV) if args.resume and GRID_CSV.exists() else pd.DataFrame()
    diag = pd.read_csv(DIAG_CSV) if args.resume and DIAG_CSV.exists() else pd.DataFrame()
    done = set(grid["seed"]) if len(grid) else set()
    for seed in args.seeds:
        if seed in done:
            print(f"[seed {seed}] já feita, a saltar")
            continue
        t0 = time.time()
        rows, d, preds = run_seed(D, seed, args)
        grid = pd.concat([grid, pd.DataFrame(rows)], ignore_index=True)
        diag = pd.concat([diag, pd.DataFrame(d)], ignore_index=True)
        grid["dataset"] = "waterbirds"
        grid.to_csv(GRID_CSV, index=False)
        diag.to_csv(DIAG_CSV, index=False)
        np.savez(REF_DIR / f"preds_seed{seed}.npz", **{k.replace("/", "_"): v for k, v in preds.items()})
        print(f"[seed {seed}] feita em {time.time() - t0:.0f}s", flush=True)

    grid = grid[grid["seed"].isin(args.seeds)]
    chosen = select(grid)
    SEL_JSON.write_text(json.dumps(chosen, indent=2, ensure_ascii=False))
    final = []
    for method, c in chosen.items():
        g = grid[(grid["method"] == method) & (grid["setting"] == c["setting"]) &
                 (grid["infer"].fillna("") == c["infer"])]
        print(f"selecionado {method:12s} {c['infer']:18s} {c['setting']:20s} val_wga={c['val_wga_mean']:.3f}")
        for r in g.to_dict("records"):
            final.append({**r, "dataset": "waterbirds", "setting": "default"})
    path = write_rows("waterbirds", final)
    print("escrito:", path)


if __name__ == "__main__":
    main()
