"""Dataset samples for the final notebook and the slides.

Two kinds of figures:
  * overview galleries: what each dataset looks like, one row per group;
  * "inside the split" galleries: training examples placed by Fishr-EI's inferred split,
    chosen to check the analysis (minority examples it captured or missed, majority examples
    it pulled into the small group, flipped labels in the small group).

Every gallery is saved to results/samples/ so the notebook shows it without the raw data.
Re-building needs the raw datasets (TAAC_DATA for WILDS/PACS, the MNIST files for Colored MNIST)
and only reads files: no model is trained.
"""
import io
import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "samples"
NS = ROOT / "results" / "noise_study"
RUST, INK, MID = "#BE5634", "#3F3F3F", "#6B6B6B"


def data_root():
    return Path(os.environ["TAAC_DATA"]) if os.environ.get("TAAC_DATA") else ROOT / "data"


# ----------------------------------------------------------------------------- metadata in WILDS order
def wilds_train(name, root=None):
    """Training examples in the order the features were extracted (WILDS get_subset('train')).
    Columns: path (image) or text, y, a (a == y means the shortcut agrees), minority."""
    root = Path(root or data_root())
    if name == "waterbirds":
        m = pd.read_csv(root / "waterbirds_v1.0" / "metadata.csv")
        m = m[m.split == 0].reset_index(drop=True)
        df = pd.DataFrame({"path": [str(root / "waterbirds_v1.0" / f) for f in m.img_filename], "y": m.y, "a": m.place})
        df["y_name"] = np.where(df.y == 1, "waterbird", "landbird"); df["a_name"] = np.where(df.a == 1, "water", "land")
    elif name == "celebA":
        attr = pd.read_csv(root / "celebA_v1.0" / "list_attr_celeba.csv")
        part = pd.read_csv(root / "celebA_v1.0" / "list_eval_partition.csv")
        keep = (part.partition == 0).values
        attr = attr[keep].reset_index(drop=True)
        df = pd.DataFrame({"path": [str(root / "celebA_v1.0" / "img_align_celeba" / f) for f in attr.image_id],
                           "y": (attr.Blond_Hair == 1).astype(int), "a": (attr.Male != 1).astype(int)})
        df["y_name"] = np.where(df.y == 1, "blond", "not blond"); df["a_name"] = np.where(df.a == 1, "woman", "man")
    elif name == "civilcomments":
        cols = ["comment_text", "split", "toxicity", "obscene", "insult", "identity_attack", "severe_toxicity", "threat",
                "male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white"]
        m = pd.read_csv(root / "civilcomments_v1.0" / "all_data_with_identities.csv", usecols=cols)
        m = m[m.split == "train"].reset_index(drop=True)
        ident = m[["male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white"]].fillna(0)
        df = pd.DataFrame({"text": m.comment_text.fillna("").astype(object), "y": (m.toxicity >= 0.5).astype(int), "a": (ident >= 0.5).any(axis=1).astype(int),
                           "offensive": m[["obscene", "insult", "identity_attack", "severe_toxicity", "threat"]].max(axis=1)})
        fa = root / "feats" / "civilcomments" / "train_a.npy"   # WILDS' own identity_any, used by the experiments
        if fa.exists():
            df["a"] = np.load(fa)
        df["y_name"] = np.where(df.y == 1, "toxic", "not toxic"); df["a_name"] = np.where(df.a == 1, "mentions identity", "no identity")
    else:
        raise ValueError(name)
    df["minority"] = (df.y != df.a).astype(int)
    return df


def check_order(name, df, root=None):
    """The labels must match the saved features' labels, example by example."""
    d = Path(root or data_root()) / "feats" / name
    y, a = np.load(d / "train_y.npy"), np.load(d / "train_a.npy")
    return len(y) == len(df) and bool((y == df.y.values).all()) and bool((a == df.a.values).all())


def split_of(job):
    """Fishr-EI's split for one seed, saved by the noise study: q = 1 is the small group."""
    z = np.load(NS / job / "mechanism.npz")
    return z["q"], z["flip"]


IDENTITY_WORDS = r"\b(?:women|woman|black|white|christians?|muslims?|gay|lesbian|jewish|catholics?|female|male)\b"


def readable(df):
    """Short comments with low offensiveness scores and no links or repeated words, readable on a slide."""
    import re
    bad = re.compile(r"_|http|www|(\b\w+\b)(?: \1\b){2,}")
    t = df.text.astype(str)
    return (t.str.len().between(40, 140).values & (df.offensive < 0.1).values & ~np.array([bool(bad.search(x)) for x in t]))


def pick(mask, k, seed=0):
    idx = np.where(mask)[0]
    return np.random.default_rng(seed).choice(idx, min(k, len(idx)), replace=False) if len(idx) else idx


def selections(name, root=None, k=4):
    """Rows of the 'inside the split' galleries, without noise (and with 10% noise for Waterbirds)."""
    df = wilds_train(name, root)
    q, _ = split_of(f"{name}_noise0.00")
    sel = {"in the small group: minority (captured)": pick((q == 1) & (df.minority == 1), k, 1),
           "in the large group: minority (missed)": pick((q == 0) & (df.minority == 1), k, 2),
           "in the small group: majority (pulled in)": pick((q == 1) & (df.minority == 0), k, 3)}
    if name == "waterbirds":
        q10, flip = split_of("waterbirds_noise0.10")
        sel["10% noise, small group: flipped labels"] = pick((q10 == 1) & flip, k, 4)
    if name == "civilcomments":
        ok = readable(df)
        ident = df.text.str.contains(IDENTITY_WORDS, case=False, regex=True).values
        sel = {"small group, against the shortcut (captured)": pick((q == 1) & (df.minority == 1).values & ok & ident, 2, 1),
               "large group, against the shortcut (missed)": pick((q == 0) & (df.minority == 1).values & ok & ident, 2, 2),
               "small group, ordinary comment (included)": pick((q == 1) & (df.minority == 0).values & ok & ~ident, 2, 3)}
    return df, sel


def overview_rows(name, root=None, k=2):
    df = wilds_train(name, root)
    rows = {}
    for y in (0, 1):
        for a in (0, 1):
            g = df[(df.y == y) & (df.a == a)]
            rows[f"{g.y_name.iloc[0]} / {g.a_name.iloc[0]}" + ("  (minority)" if y != a else "")] = pick((df.y == y) & (df.a == a), k, 10 + 2 * y + a)
    return df, rows


def needed_files(root=None):
    """Image files used by the galleries (to copy them from another machine)."""
    files = set()
    for name in ("waterbirds", "celebA"):
        for fn in (selections, overview_rows):
            df, rows = fn(name, root)
            for idx in rows.values():
                files.update(df.path.iloc[idx])
    return sorted(files)


# ----------------------------------------------------------------------------- drawing
def _img(path, size=128):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = min(w, h)
    return np.asarray(im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size)))


def image_gallery(df, rows, title, out, caption=None, label_fn=None):
    n = max(len(v) for v in rows.values())
    fig, axes = plt.subplots(len(rows), n, figsize=(1.75 * n + 2.6, 1.95 * len(rows)), squeeze=False)
    for r, (name, idx) in enumerate(rows.items()):
        for c in range(n):
            ax = axes[r, c]; ax.axis("off")
            if c < len(idx):
                i = idx[c]; ax.imshow(_img(df.path.iloc[i]))
                ax.set_title(label_fn(df, i) if label_fn else df.y_name.iloc[i], fontsize=8.5, color=INK)
        axes[r, 0].text(-0.08, 0.5, textwrap.fill(name, 22), transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=10,
                        color=RUST if "small" in name or "minority" in name else INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, weight="bold")
    if caption: fig.text(0.01, 0.005, caption, fontsize=8.5, color=MID)
    fig.tight_layout(rect=(0.16, 0.03, 1, 0.96)); OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / out, dpi=150, bbox_inches="tight"); plt.close(fig)


def text_table(df, rows):
    out = []
    for name, idx in rows.items():
        for i in idx:
            out.append({"assignment by Fishr-EI": name, "toxic?": "yes" if df.y.iloc[i] else "no",
                        "mentions an identity group?": "yes" if df.a.iloc[i] else "no", "comment": str(df.text.iloc[i]).replace("\n", " ")})
    return pd.DataFrame(out)


def wilds_label(df, i):
    return f"{df.y_name.iloc[i]}, {df.a_name.iloc[i]}"


def build_wilds(root=None):
    for name, nice in (("waterbirds", "Waterbirds"), ("celebA", "CelebA")):
        df, rows = overview_rows(name, root)
        image_gallery(df, rows, f"{nice}: training examples by group (label / spurious attribute)", f"{name}_overview.png", label_fn=wilds_label)
        df, rows = selections(name, root)
        label = wilds_label
        if name == "waterbirds":
            _, flip = split_of("waterbirds_noise0.10")
            label = lambda d, i: (f"label flipped to {'landbird' if d.y.iloc[i] else 'waterbird'}" if flip[i] and i in rows.get(
                "10% noise, small group: flipped labels", []) else wilds_label(d, i))
        image_gallery(df, rows, f"{nice}: examples by group of the split of Fishr-EI (one seed, no injected noise)", f"{name}_inside_split.png",
                      caption="Small group = Fishr-EI's smaller inferred environment. Minority = the spurious attribute disagrees with the label.",
                      label_fn=label)
    df = wilds_train("civilcomments", root)
    ok = readable(df)
    ident = df.text.str.contains(IDENTITY_WORDS, case=False, regex=True).values
    rows = {f"{yn}, {an}": pick((df.y.values == y) & (df.a.values == a) & ok & (ident if a else ~ident), 1, 20 + 2 * y + a)
            for y, yn in ((0, "not toxic"), (1, "toxic")) for a, an in ((0, "no identity group"), (1, "mentions an identity group"))}
    t = text_table(df, rows)
    t[t["toxic?"] == "no"].to_csv(OUT / "civilcomments_overview.csv", index=False)   # toxic comments are not reproduced
    df, rows = selections("civilcomments", root)
    text_table(df, rows).to_csv(OUT / "civilcomments_inside_split.csv", index=False)


def build_pacs(root=None, k=4):
    import pyarrow.parquet as pq
    from PIL import Image
    root = Path(root or data_root())
    t = pq.read_table(root / "domainbed" / "pacs_hf" / "data" / "train-00000-of-00001.parquet").to_pandas()
    domains = json.loads((root / "feats" / "PACS" / "domains.json").read_text())
    y, d = np.load(root / "feats" / "PACS" / "y.npy"), np.load(root / "feats" / "PACS" / "d.npy")
    classes = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]
    fig, axes = plt.subplots(len(domains), k, figsize=(1.75 * k + 1.8, 1.95 * len(domains)), squeeze=False)
    for r, dom in enumerate(domains):
        for c, cls in enumerate([0, 1, 3, 5][:k]):
            i = pick((d == r) & (y == cls), 1, 30 + r * 7 + c)[0]
            im = t.iloc[i]["image"]; im = Image.open(io.BytesIO(im["bytes"] if isinstance(im, dict) else im)).convert("RGB")
            ax = axes[r, c]; ax.imshow(im.resize((128, 128))); ax.axis("off"); ax.set_title(classes[cls], fontsize=8.5)
        axes[r, 0].text(-0.08, 0.5, dom.replace("_", " "), transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=10)
    fig.suptitle("PACS: the same classes in four domains (one domain is held out at test time)", x=0.01, ha="left", fontsize=12, weight="bold")
    fig.tight_layout(rect=(0.14, 0, 1, 0.95)); OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "pacs_overview.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def build_cmnist(mnist_root=None, noise=0.05, k=8):
    """Colored MNIST at label noise 0.05, seed 0: the reference split saved in results/mechanism."""
    sys.path[:0] = [str(ROOT / "cmnist"), str(ROOT)]
    from common import make_data
    data = make_data(noise, 0, mnist_root)
    tr, te = data["train"], data["test"]
    S = np.load(ROOT / "results" / "mechanism" / f"cmnist_mechanism_{noise}.npz")
    assert (tr["y"].numpy() == S["y"]).all() and (tr["color"].numpy() == S["color"]).all(), "order mismatch"

    def rgb(x):  # (2,14,14) red/green channels -> RGB
        x = x.numpy(); return np.stack([x[0], x[1], np.zeros_like(x[0])], -1).clip(0, 1)

    def strip(ax_row, X, idx, labels):
        for c, ax in enumerate(ax_row):
            ax.axis("off")
            if c < len(idx):
                ax.imshow(rgb(X[idx[c]]), interpolation="nearest"); ax.set_title(labels(idx[c]), fontsize=8)

    lab = lambda Y, D: (lambda i: f"label {'<5' if Y[i] else '≥5'}" + ("" if Y[i] == D[i] else " (flipped)"))
    ytr, dtr, col = tr["y"].numpy(), tr["digit_lt5"].numpy(), tr["color"].numpy()
    yte, dte, cte = te["y"].numpy(), te["digit_lt5"].numpy(), te["color"].numpy()
    fig, axes = plt.subplots(2, k, figsize=(1.3 * k + 2.4, 3.2))
    strip(axes[0], tr["x"], pick(np.ones(len(ytr), bool), k, 0), lab(ytr, dtr))
    strip(axes[1], te["x"], pick(np.ones(len(yte), bool), k, 0), lab(yte, dte))
    for ax, t in zip(axes[:, 0], (f"train: colour agrees\nwith the label {100 * (col == ytr).mean():.0f}%",
                                  f"test: colour agrees\nwith the label {100 * (cte == yte).mean():.0f}%")):
        ax.text(-0.1, 0.5, t, transform=ax.transAxes, ha="right", va="center", fontsize=9.5)
    fig.suptitle(f"Colored MNIST (label noise {noise}): red ≈ label 0, green ≈ label 1 in training; reversed at test", x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout(rect=(0.15, 0, 1, 0.93)); OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "cmnist_overview.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    q, flip, grp = S["q"], S["flip"], S["group"]
    minority = grp == 0                  # colour disagrees with the label: what an ideal split isolates
    rows = {"small group: flipped label": pick((q == 1) & flip, k, 1),
            "small group: clean label, colour disagrees": pick((q == 1) & ~flip & minority, k, 2),
            "large group: colour disagrees (missed)": pick((q == 0) & minority, k, 3),
            "small group: clean label, colour agrees (pulled in)": pick((q == 1) & ~flip & ~minority, k, 4)}
    fig, axes = plt.subplots(len(rows), k, figsize=(1.3 * k + 3.2, 1.45 * len(rows)))
    for r, (name, idx) in enumerate(rows.items()):
        strip(axes[r], tr["x"], idx, lab(ytr, dtr))
        axes[r, 0].text(-0.1, 0.5, textwrap.fill(name, 24), transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9.5,
                        color=RUST if "flipped" in name else INK)
    fig.suptitle("Colored MNIST, noise 0.05: examples by group of the split of Fishr-EI", x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout(rect=(0.2, 0, 1, 0.95)); fig.savefig(OUT / "cmnist_inside_split.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # compact version for the slides: fewer digits, larger labels, no title
    short = {"small group: flipped label": "small group:\nflipped label", "small group: clean label, colour disagrees": "small group:\ncolour ≠ label",
             "large group: colour disagrees (missed)": "large group:\ncolour ≠ label\n(missed)", "small group: clean label, colour agrees (pulled in)": "small group:\nordinary digit\n(pulled in)"}
    ks = 6
    fig, axes = plt.subplots(len(rows), ks, figsize=(1.25 * ks + 2.2, 1.4 * len(rows)))
    for r, (name, idx) in enumerate(rows.items()):
        for c, ax in enumerate(axes[r]):
            ax.axis("off"); i = idx[c]
            ax.imshow(rgb(tr["x"][i]), interpolation="nearest")
            ax.set_title(("label <5" if ytr[i] else "label ≥5") + (" ✗" if ytr[i] != dtr[i] else ""), fontsize=11, color=RUST if ytr[i] != dtr[i] else INK)
        axes[r, 0].text(-0.12, 0.5, short[name], transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=12,
                        color=RUST if "flipped" in name else INK)
    fig.tight_layout(rect=(0.2, 0, 1, 1)); fig.savefig(OUT / "cmnist_inside_split_slide.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    small = q == 1
    counts = pd.DataFrame({"group": ["small group", "large group"], "examples": [small.sum(), (~small).sum()],
                           "flipped labels": [flip[small].mean(), flip[~small].mean()],
                           "colour disagrees with label": [minority[small].mean(), minority[~small].mean()]})
    counts.to_csv(OUT / "cmnist_inside_split_counts.csv", index=False)


def build_all(mnist_root=None, root=None):
    build_cmnist(mnist_root)
    build_wilds(root)
    build_pacs(root)


if __name__ == "__main__":
    build_all()
