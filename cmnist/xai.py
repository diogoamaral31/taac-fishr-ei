"""XAI post-hoc do Colored MNIST, a partir das predições guardadas por run_grid.py.

1. Contrafactual de cor: troca-se o canal de cor em todas as imagens de teste
   e mede-se a fração de predições que mudam. Um modelo que usa a cor muda
   muito; um modelo que usa a forma muda pouco.
2. Árvore substituta global: árvore de profundidade 2 sobre (cor, dígito < 5)
   a prever a saída do modelo no teste. Reporta-se a fidelidade (exatidão da
   árvore a imitar o modelo) e a variável na raiz.

Saídas:
  results/cmnist/xai.csv                uma linha por (divisão, ruído, seed)
  results/xai/cmnist_xai.csv            a mesma tabela, na pasta que o notebook final lê
  results/figures/cmnist_xai_table.md   médias com IC a 95% e raiz mais frequente
"""
import argparse
from collections import Counter

import numpy as np
from scipy import stats
from sklearn.tree import DecisionTreeClassifier

import csv

from common import DATA_DIR, ROOT, RESULTS_DIR, SPLITS, parse_setting, setting_name

PRED_DIR = DATA_DIR / "preds"
XAI_CSV = RESULTS_DIR / "xai.csv"
SHARED_XAI_CSV = ROOT / "results" / "xai" / "cmnist_xai.csv"
XAI_FIELDS = ["method", "setting", "seed", "cf_flip_rate", "tree_fidelity", "tree_root",
              "importance_color", "importance_digit_lt5"]
FEATURES = ("cor", "digito<5")


def analyse(npz):
    pred, pred_cf = npz["pred"], npz["pred_cf"]
    flip_rate = float(np.mean(pred != pred_cf))
    X = np.stack([npz["color"], npz["digit_lt5"]], axis=1)
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, pred)
    fidelity = float(tree.score(X, pred))
    root = FEATURES[tree.tree_.feature[0]] if tree.tree_.node_count > 1 else "nenhuma"
    return {"cf_flip_rate": round(flip_rate, 5), "tree_fidelity": round(fidelity, 5),
            "tree_root": root,
            "importance_color": round(float(tree.feature_importances_[0]), 4),
            "importance_digit_lt5": round(float(tree.feature_importances_[1]), 4)}


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) < 2:
        return mean, float("nan")
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return mean, half


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = []
    for path in sorted(PRED_DIR.glob("*.npz")):
        noise, seed, method = path.stem.split("_", 2)
        with np.load(path) as npz:
            rows.append({"dataset": "cmnist", "method": method,
                         "setting": setting_name(noise), "seed": int(seed), **analyse(npz)})
    if not rows:
        raise SystemExit("sem predições em %s; correr run_grid.py primeiro" % PRED_DIR)
    rows.sort(key=lambda r: (parse_setting(r["setting"]), SPLITS.index(r["method"]), r["seed"]))
    for out_csv in (XAI_CSV, SHARED_XAI_CSV):
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["dataset"] + XAI_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    lines = ["| ruído | divisão | n | troca de predição com cor trocada | fidelidade da árvore | raiz |",
             "|---|---|---|---|---|---|"]
    for setting in sorted({r["setting"] for r in rows}, key=parse_setting):
        for method in SPLITS:
            cell = [r for r in rows if r["setting"] == setting and r["method"] == method]
            if not cell:
                continue
            flip, flip_h = mean_ci([r["cf_flip_rate"] for r in cell])
            fid, fid_h = mean_ci([r["tree_fidelity"] for r in cell])
            roots = Counter(r["tree_root"] for r in cell).most_common(1)[0]
            lines.append("| %s | %s | %d | %.3f ± %.3f | %.3f ± %.3f | %s (%d/%d) |" % (
                "%.2f" % parse_setting(setting), method, len(cell), flip, flip_h, fid, fid_h,
                roots[0], roots[1], len(cell)))
    out = ROOT / "results" / "figures" / "cmnist_xai_table.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("Colored MNIST, XAI post-hoc (média ± meia-largura do IC a 95%)\n\n"
                   + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("escrito", XAI_CSV, SHARED_XAI_CSV, "e", out)


if __name__ == "__main__":
    main()
