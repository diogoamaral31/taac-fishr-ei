"""Escolha dos hiperparâmetros da inferência (passos, lr) do EIIL e do Fishr-EI.

Regra (também no cmnist/README.md):
  * Só se usam as seeds de seleção (100, 101, 102), que não entram na grelha,
    e só a validação (10% de cada ambiente de treino). Nem o teste nem os
    ambientes verdadeiros entram na escolha.
  * Para cada candidato: infere-se a divisão sobre treino+validação, treina-se
    o Fishr (hiperparâmetros do artigo) só no treino e mede-se a exatidão na
    validação.
  * Critério: pior exatidão de grupo na validação, tomando como grupos os de
    todas as partições sem etiquetas de ambiente disponíveis para esse método
    (os dois grupos de cada candidato do método e os acertos/erros do ERM de
    referência). Grupos com menos de 5% da validação não contam. Cada método é
    escolhido de forma independente, por isso o EIIL pode ser fechado antes de
    existir o shared/fishr_ei.py.
  * Candidatos cuja divisão põe menos de 5% do treino num grupo (colapso) não
    podem ser escolhidos.
  * Escolhe-se, por nível de ruído e por método, o candidato com a melhor
    média do critério nas seeds de seleção.

Saída: results/cmnist/inference_hparams.json (lido por run_grid.py) e
results/cmnist/inference_selection.csv (todos os candidatos).

Exemplo:
  python cmnist/select_inference.py                     # eiil e fishr_ei
  python cmnist/select_inference.py --methods eiil      # se o fishr_ei.py ainda não existir
"""
import argparse
import itertools
import json
import time

import numpy as np
import torch

from common import (MIN_GROUP_FRACTION, NOISES, RESULTS_DIR, SELECTION_SEEDS, setting_name,
                    get_device, make_data, predict, train_fishr)
from grid_io import check_ref_matches, file_lock, load_ref, upsert_rows
import splits

HP_JSON = RESULTS_DIR / "inference_hparams.json"
SELECTION_CSV = RESULTS_DIR / "inference_selection.csv"
SELECTION_FIELDS = ["setting", "seed", "method", "n_steps", "lr", "min_group_fraction",
                    "eligible", "val_acc", "worst_group_val_acc"]


def load_hparams():
    if HP_JSON.exists():
        return json.loads(HP_JSON.read_text(encoding="utf-8"))
    return {}


def hparams_for(noise):
    """Hiperparâmetros escolhidos para um nível de ruído ({} se não houver)."""
    return load_hparams().get("%.2f" % noise, {})


def worst_group_accuracy(correct, groupings, min_fraction):
    accs = []
    n = len(correct)
    for grouping in groupings:
        for g in (0, 1):
            mask = grouping == g
            if mask.sum() >= min_fraction * n:
                accs.append(correct[mask].mean())
    return float(min(accs)) if accs else float(correct.mean())


def run_seed(noise, seed, candidates, device, mnist_root, hp_override):
    ref = load_ref(noise, seed)
    data = make_data(noise, seed, mnist_root, device)
    check_ref_matches(ref, data)
    train, test = data["train"], data["test"]
    is_val = ref["is_val"].astype(bool)
    fit = torch.as_tensor(~is_val, device=device)
    y_val = ref["y"][is_val]

    results = []
    for method, n_steps, lr in candidates:
        start = time.time()
        split = splits.make_split(method, ref, seed,
                                  {method: {"n_steps": n_steps, "lr": lr}})
        stats = splits.split_stats(split, is_val)
        env = torch.as_tensor(split, dtype=torch.float32, device=device)
        model, _ = train_fishr(train["x"][fit], train["y"][fit], env[fit],
                               test["x"][:1], test["y"][:1], seed=seed, hp=hp_override)
        _, logits = predict(model, train["x"][~fit])
        correct = ((logits > 0).cpu().numpy().astype(np.int8) == y_val)
        results.append(dict(method=method, n_steps=n_steps, lr=lr, split=split,
                            correct=correct, **stats))
        print("  %-8s passos=%-6d lr=%-7g grupo mín=%.3f val=%.3f (%.0fs)" % (
            method, n_steps, lr, stats["min_group_fraction"], correct.mean(),
            time.time() - start), flush=True)

    base_grouping = splits.erm_errors_split(ref)[is_val]
    rows = []
    for r in results:
        groupings = [base_grouping] + [o["split"][is_val] for o in results
                                       if o["method"] == r["method"]]
        rows.append({
            "setting": setting_name(noise), "seed": seed, "method": r["method"],
            "n_steps": r["n_steps"], "lr": r["lr"],
            "min_group_fraction": round(r["min_group_fraction"], 4),
            "eligible": int(r["min_group_fraction"] >= MIN_GROUP_FRACTION),
            "val_acc": round(float(r["correct"].mean()), 5),
            "worst_group_val_acc": round(worst_group_accuracy(
                r["correct"], groupings, MIN_GROUP_FRACTION), 5),
        })
    return rows


def choose(rows, method):
    by_candidate = {}
    for row in rows:
        if row["method"] != method:
            continue
        key = (int(row["n_steps"]), float(row["lr"]))
        by_candidate.setdefault(key, []).append(row)
    scored = []
    for (n_steps, lr), cand_rows in by_candidate.items():
        eligible = all(int(r["eligible"]) for r in cand_rows)
        score = float(np.mean([float(r["worst_group_val_acc"]) for r in cand_rows]))
        scored.append((eligible, score, -n_steps, n_steps, lr))
    if not scored:
        return None
    scored.sort(reverse=True)  # elegíveis primeiro, depois melhor critério, depois menos passos
    eligible, score, _, n_steps, lr = scored[0]
    return {"n_steps": n_steps, "lr": lr, "score": round(score, 5),
            "all_candidates_collapsed": not eligible}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--noises", type=float, nargs="+", default=list(NOISES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SELECTION_SEEDS))
    parser.add_argument("--methods", nargs="+", default=["eiil", "fishr_ei"],
                        choices=["eiil", "fishr_ei"])
    parser.add_argument("--eiil-steps", type=int, nargs="+", default=[1000, 10000])
    parser.add_argument("--eiil-lrs", type=float, nargs="+", default=[1e-3, 1e-2])
    parser.add_argument("--fishr-ei-steps", type=int, nargs="+", default=[100])
    # shared/fishr_ei.py ignora o lr (procura combinatória): um só candidato
    parser.add_argument("--fishr-ei-lrs", type=float, nargs="+", default=[0.0])
    parser.add_argument("--mnist-root", default=None)
    parser.add_argument("--fishr-steps", type=int, default=None, help="só para testes rápidos")
    args = parser.parse_args()

    methods = list(args.methods)
    if "fishr_ei" in methods and not splits.shared_available():
        print("AVISO: shared/fishr_ei.py ainda não existe; só se escolhe o EIIL. "
              "Voltar a correr com --methods fishr_ei quando existir.", flush=True)
        methods.remove("fishr_ei")
    grids = {"eiil": (args.eiil_steps, args.eiil_lrs),
             "fishr_ei": (args.fishr_ei_steps, args.fishr_ei_lrs)}
    candidates = [(m, s, lr) for m in methods for s, lr in itertools.product(*grids[m])]
    hp_override = {"steps": args.fishr_steps} if args.fishr_steps else None
    device = get_device()

    chosen = load_hparams()
    for noise in args.noises:
        rows = []
        for seed in args.seeds:
            print("seleção ruído=%.2f seed=%d" % (noise, seed), flush=True)
            rows += run_seed(noise, seed, candidates, device, args.mnist_root, hp_override)
            upsert_rows(SELECTION_CSV, rows, ("setting", "seed", "method", "n_steps", "lr"),
                        SELECTION_FIELDS)
        tag = "%.2f" % noise
        HP_JSON.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(HP_JSON):
            # reler dentro do lock: outro processo (outro ruído) pode ter escrito
            chosen = load_hparams()
            chosen.setdefault(tag, {})
            for method in methods:
                choice = choose(rows, method)
                chosen[tag][method] = choice
                print("ruído %s %s -> %s" % (tag, method, choice), flush=True)
            HP_JSON.write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print("escrito", HP_JSON)


if __name__ == "__main__":
    main()
