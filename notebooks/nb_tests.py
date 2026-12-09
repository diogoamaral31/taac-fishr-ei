"""Helpers for the tests notebook: every statistical test and check behind the claims of the main notebook."""
import re

import numpy as np
import pandas as pd
from scipy import stats as sps

from nb_utils import NAME, DATASET, ORDER, RES, NS, show, stats, report, penalty_curves, _mech, _noise_label


def _p(df):
    return {c: "{:.4f}" for c in df.columns if c.startswith("p") or "adjusted" in c}


def family(res, which):
    r = res[res.family == which].sort_values(["dataset", "setting"], kind="stable")
    t = pd.DataFrame({"dataset": r.dataset.map(DATASET), "label noise": r.setting.map(_noise_label), "A": r.a.map(NAME), "B": r.b.map(NAME),
                      "mean A (%)": 100 * r.mean_a, "mean B (%)": 100 * r.mean_b, "A − B (points)": 100 * r.mean_diff, "p": r.p, "adjusted p": r.p_holm,
                      "significant": r.significant.map({True: "yes", False: "no"})})
    return show(t, f"{which.capitalize()} family: paired two-sided Wilcoxon over 10 seeds, Holm within each dataset", formats=_p(t))


def gap_closed(df):
    rows = []
    for ds in ("cmnist", "waterbirds"):
        g = stats.gap_closed_table(df[df.dataset == ds], metric=report.METRIC[ds])
        g = g[~g.method.isin(["erm", "erm_control"])]
        g = g.assign(_s=g.setting.map(_noise_label), _o=g.method.map(ORDER.index)).sort_values(["_s", "_o"])
        for _, r in g.iterrows():
            rows.append({"dataset": DATASET[ds], "label noise": _noise_label(r.setting), "split": NAME[r.method], "G": r.G,
                         "bootstrap 95% CI": f"[{r.G_ci_low:.2f}, {r.G_ci_high:.2f}]"})
    return show(pd.DataFrame(rows), "Gap closed G = (split − random) / (true − random)", digits=2)


def schedule_control(df):
    wb = df[df.dataset == "waterbirds"]
    s = stats.summary_table(wb[wb.method.isin(["erm", "erm_control", "random", "true"])], metrics=("worst_group_acc", "test_acc"))
    t = pd.DataFrame({"model": s.method.map(NAME), "worst group (%)": 100 * s.worst_group_acc_mean, "± CI": 100 * s.worst_group_acc_ci,
                      "average accuracy (%)": 100 * s.test_acc_mean})
    return show(t, "Waterbirds: control for the training schedule (ERM stopped at the step where Fishr activates its penalty)")


def toy_table():
    txt = (RES.parent / "theory" / "toy" / "results.txt").read_text(encoding="utf-8").split("variante:")[1]
    rows = []
    for line in txt.splitlines()[2:]:
        if not re.match(r"^\d", line.strip()):
            break
        v = line.split()
        rows.append({"label noise": float(v[0]), "ERM weight on shape": float(v[1]), "ERM weight on colour": float(v[2]),
                     "Fishr-EI purity": float(v[3]), "ERM-error split purity": float(v[6]), "trivial purity (one group)": float(v[-1])})
    return show(pd.DataFrame(rows), "Linear synthetic example (5 seeds): purity of the recovered colour groups", digits=3,
                formats={"label noise": "{:.2f}", "ERM weight on shape": "{:.2f}", "ERM weight on colour": "{:.2f}"})


def shape_gap_correlations():
    d = pd.read_csv(RES / "cmnist" / "diag_sweep.csv")
    rows = []
    for name, g in (("all 80 runs", d), ("label noise 0.05", d[d.noise == 0.05]), ("label noise 0.25", d[d.noise == 0.25])):
        for v, lab in (("shape_gap", "shape gap"), ("purity_color", "colour purity")):
            r, p = sps.pearsonr(g.test_acc, g[v])
            rows.append({"runs": name, "variable": lab, "Pearson r with OOD test accuracy": r, "p": p, "n": len(g)})
    return show(pd.DataFrame(rows), "Colored MNIST diagnostic: variables associated with the test accuracy", digits=2, formats={"p": "{:.2g}"})


def contribution_variance():
    """Share of the variation of log h that is common to all the coordinates of an example (data of Figure 9 of the report)."""
    rows = []
    for nz in (0.05, 0.25):
        L = np.log10(_mech(nz)["heat"] + 1e-6)
        rows.append({"label noise": nz, "examples": L.shape[0], "coordinates": L.shape[1],
                     "variance explained by the level of the example (%)": 100 * L.mean(1).var() / (L - L.mean(0)).var()})
    return show(pd.DataFrame(rows), "Variation of log h around the column averages (480 sampled examples, 40 coordinates)", digits=0, formats={"label noise": "{:.2f}"})


def closed_form_check():
    rows = []
    for nz in (0.05, 0.25):
        cs, out = penalty_curves(_mech(nz))
        i = int(np.argmin(np.abs(cs - (1 - nz))))
        for name, (meas, closed) in out.items():
            rows.append({"label noise": nz, "split": name, "measured penalty at c = 1 − noise": meas[i], "closed form": closed[i],
                         "× λ (91 257)": 91257 * closed[i]})
    return show(pd.DataFrame(rows), "Closed form ½(ρ₁ − ρ₀)²(2c − 1)² against the measured Fishr penalty", digits=2,
                formats={"measured penalty at c = 1 − noise": "{:.2e}", "closed form": "{:.2e}", "label noise": "{:.2f}", "× λ (91 257)": "{:,.1f}"})


# ----------------------------------------------------------------------------- noise study
def per_seed(job):
    f = pd.read_csv(NS / job / "final.csv")
    return f.groupby(["method", "seed"]).metric.mean().unstack("method") * 100


LEVELS = (("waterbirds", (0, .05, .10, .25)), ("celebA", (0, .05, .10, .25)), ("civilcomments", (0, .05, .10, .25)), ("PACS", (0, .10, .25)))


def noise_rule_recomputed():
    rows = []
    for ds, levels in LEVELS:
        block = []
        for nz in levels:
            P = per_seed(f"{ds}_noise{nz:.2f}")
            for other in ("eiil", "erm_errors"):
                diff = P["fishr_ei"] - P[other]
                block.append({"dataset": DATASET[ds], "noise": nz, "Fishr-EI vs": NAME[other], "difference (points)": diff.mean(),
                              "seeds won": f"{int((diff > 0).sum())}/{len(diff)}", "p": sps.wilcoxon(P["fishr_ei"], P[other]).pvalue})
        for b, h in zip(block, stats.holm([b["p"] for b in block])):
            b["Holm p"] = h; rows.append(b)
    t = pd.DataFrame(rows)
    saved = pd.read_csv(NS / "H1_rule.csv")
    gap = np.abs(np.sort(t["Holm p"].values) - np.sort(saved.p_holm.values)).max()
    return show(t, f"Noise study, primary comparisons recomputed from the per-seed results (largest gap to the saved file: {gap:.1e})",
                formats={"p": "{:.4f}", "Holm p": "{:.4f}", "noise": "{:.2f}"})


def flips_all():
    H = pd.read_csv(NS / "H2_mechanism.csv")
    H = H[H.method.isin(["random", "erm_errors", "eiil", "fishr_ei"])]
    t = pd.DataFrame({"dataset": H.dataset.map(DATASET), "noise": H.noise, "split": H.method.map(NAME), "small group (%)": 100 * H.frac_small,
                      "mislabelled, small group (%)": 100 * H.flip_small, "mislabelled, large group (%)": 100 * H.flip_large,
                      "share of the mislabelled in the small group (%)": 100 * H.share_in_small, "p (higher rate in the small group)": H.p_gap_gt_0})
    return show(t, "H2: concentration of the mislabelled examples in the small group (one-sided paired Wilcoxon test, 10 seeds)",
                formats={"p (higher rate in the small group)": "{:.4f}", "noise": "{:.2f}"})


def h_error_correlation():
    rows = []
    for j in sorted(NS.glob("*_noise0.*")):
        if (j / "mechanism.npz").exists():
            ds, nz = j.name.split("_noise")
            rows.append({"dataset": DATASET[ds], "noise": float(nz), "correlation of h with the squared error": float(np.load(j / "mechanism.npz")["h_resid_corr"])})
    t = pd.DataFrame(rows).pivot(index="dataset", columns="noise", values="correlation of h with the squared error")
    t.columns = [f"noise {c:.2f}" for c in t.columns]
    t = t.map(lambda v: "not run" if pd.isna(v) else f"{v:.2f}").reindex([DATASET[d] for d, _ in LEVELS])
    return show(t.reset_index(), "Correlation between h (summed over coordinates) and the squared error, one seed per setting", digits=2)


def h3():
    H = pd.read_csv(NS / "H3_points.csv")
    rows = []
    for v, lab in (("noise_gap", "noise gap (small − large group)"), ("purity", "purity")):
        g = H.dropna(subset=[v, "adv"]); r, p = sps.spearmanr(g[v], g.adv)
        rows.append({"variable": lab, "Spearman ρ with Fishr-EI − random": r, "p": p, "points (seeds × settings)": len(g)})
    return show(pd.DataFrame(rows), "H3: association between the advantage over the random split and the noise gap or the purity", digits=2, formats={"p": "{:.3f}"})


def h4():
    H = pd.read_csv(NS / "H4_noise_effect.csv")
    t = pd.DataFrame({"dataset": H.dataset.map(DATASET), "advantage at no noise (points)": H.adv_low, "highest noise": H.noise_high,
                      "advantage at highest noise (points)": H.adv_high, "p": H.p})
    return show(t, "H4: advantage of Fishr-EI over the random split, without noise and at the highest noise level (paired Wilcoxon test, 10 seeds)", formats={"p": "{:.4f}", "highest noise": "{:.2f}"})


def secondary_noise():
    S = pd.read_csv(NS / "S_secondary.csv")
    S = S[S.p_holm < 0.05]
    t = pd.DataFrame({"dataset": S.dataset.map(DATASET), "noise": S.noise, "A": S.a.map(NAME), "B": S.b.map(NAME),
                      "A − B (points)": S.mean_diff, "Holm p": S.p_holm})
    return show(t, f"Noise study, secondary comparisons with Holm p < 0.05 ({len(t)} of {len(pd.read_csv(NS / 'S_secondary.csv'))})",
                formats={"Holm p": "{:.4f}", "noise": "{:.2f}"})


def batch_trainer_check(df):
    main = df[(df.dataset == "waterbirds")].groupby("method").worst_group_acc.mean() * 100
    batch = per_seed("waterbirds_noise0.00").mean()
    t = pd.DataFrame({"split": [NAME[m] for m in ("true", "random", "erm_errors", "eiil", "fishr_ei")],
                      "main grid (%)": [main[m] for m in ("true", "random", "erm_errors", "eiil", "fishr_ei")],
                      "batched trainer, noise 0 (%)": [batch[m] for m in ("true", "random", "erm_errors", "eiil", "fishr_ei")]})
    t["difference (points)"] = t.iloc[:, 2] - t.iloc[:, 1]
    return show(t, "Waterbirds, worst-group accuracy: batched trainer of the noise study compared with the main grid")
