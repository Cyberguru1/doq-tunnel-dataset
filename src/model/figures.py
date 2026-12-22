"""Draw the report figures from saved result folders (PNG 300 dpi + PDF).

usage: python src/model/figures.py OUT_DIR RESULTS_DIR [RESULTS_DIR ...]

A run is looked up in the RESULTS_DIRs in the order given, so put the newest first.
Every number comes from metrics.json, history.csv or preds_fold*.npz; a figure whose
files are missing is skipped and named on stdout.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"Proposed": "#257de0", "RF": "#f47230", "XGB": "#00b894", "MLP": "#f2a600"}  # fixed per model
MARKS = {"Proposed": "o", "RF": "s", "XGB": "^", "MLP": "D"}
LABEL = {"Proposed": "Proposed", "RF": "Random forest", "XGB": "XGBoost", "MLP": "MLP"}
CLASS = {"benign": "Benign DoH", "nondoh": "Non-DoH", "malicious": "Malicious DoH"}
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})

OUT, ROOTS = "", []


def find(run):
    for r in ROOTS:
        d = os.path.join(r, run)
        # four-class runs without saved probabilities predate the window-builder fix: not for the report
        if os.path.exists(os.path.join(d, "metrics.json")) and (
                not run.startswith("cira_tool_") or glob.glob(os.path.join(d, "preds_fold*.npz"))):
            return d
    return None


def load(run):
    d = find(run)
    return json.load(open(os.path.join(d, "metrics.json"))) if d else None


def save(fig, name, source):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"wrote {name}  <- {source}")


def cname(c):
    return CLASS.get(c, c)


def models(m, metric="f1_macro"):
    """{model: (mean, std)} in percent, window level."""
    out = {"Proposed": m["window_level"]["aggregate"][metric]}
    out.update({k: v[metric] for k, v in m.get("baselines", {}).items()})
    return {k: (v["mean"] * 100, v["std"] * 100) for k, v in out.items()}


def confusion(run, name, title):
    m = load(run)
    if not m:
        return print("skip", name, "- no", run)
    folds = m["window_level"]["per_fold"]
    cm = np.sum([np.array(f["confusion"]) for f in folds], axis=0)
    pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    names = [cname(c) for c in m["class_names"]]
    n = len(names)
    fig, ax = plt.subplots(figsize=(1.05 * n + 1.6, 0.85 * n + 1.3))
    im = ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{pct[i, j]:.2f}%\n{cm[i, j]:,}", ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 50 else INK)
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), names)
    ax.set_xticks(np.arange(-.5, n), minor=True)
    ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(False, which="major")
    ax.grid(True, which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title + (f" ({len(folds)} {'support sets' if 'fewshot' in run else 'test folds'} pooled)" if len(folds) > 1 else ""))
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Share of true class (%)")
    cb.outline.set_visible(False)
    save(fig, name, run)


def per_class(run, name, title):
    m = load(run)
    if not m:
        return print("skip", name, "- no", run)
    folds = m["window_level"]["per_fold"]
    cls = m["class_names"]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 0.38 * len(cls) + 1.2), sharey=True, sharex=True)
    y = np.arange(len(cls))
    lows = []
    for ax, key, lab in zip(axes, ("precision", "recall", "f1"), ("Precision", "Recall", "F1")):
        v = 100 * np.array([[f["per_class"][c][key] for c in cls] for f in folds])
        ax.errorbar(v.mean(0), y, xerr=v.std(0) if len(folds) > 1 else None, fmt="o", ms=6,
                    color=COLORS["Proposed"], elinewidth=1.5)
        for i, x in enumerate(v.mean(0)):
            ax.annotate(f"{x:.2f}", (x, i), (0, 6), textcoords="offset points", ha="center", fontsize=7.5)
        ax.set_title(lab)
        ax.set_xlabel("%")
        ax.grid(axis="y", visible=False)
        lows.append(v.min())
    lo = min(lows)
    axes[0].set_xlim(lo - 0.12 * (100 - lo) - 0.05, 100 + 0.12 * (100 - lo) + 0.05)
    axes[0].set_ylim(len(cls) - 0.4, -0.7)
    axes[0].set_yticks(y, [cname(c) for c in cls])
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, name, run)


def comparison(panels, name):
    panels = [(t, load(r), r) for t, r in panels]
    panels = [p for p in panels if p[1] and p[1].get("baselines")]
    if not panels:
        return print("skip", name)
    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels) + 0.8, 2.3), sharey=True, squeeze=False)
    for ax, (title, m, _) in zip(axes[0], panels):
        vals = models(m)
        for i, (k, lab) in enumerate(LABEL.items()):
            if k not in vals:
                continue
            mu, sd = vals[k]
            ax.errorbar(mu, i, xerr=sd or None, fmt=MARKS[k], ms=7, color=COLORS[k], elinewidth=1.5)
            ax.annotate(f"{mu:.2f}", (mu, i), (0, 7), textcoords="offset points", ha="center", fontsize=8)
        ax.set_yticks(range(len(LABEL)), LABEL.values())
        ax.set_ylim(len(LABEL) - 0.5, -0.7)
        ax.margins(x=0.18)
        ax.set_title(title)
        ax.set_xlabel("Macro-F1 (%)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, name, ", ".join(p[2] for p in panels))


def fewshot(name):
    ks, mfc = [5, 10, 15, 20], [86, 88, 89, 91]
    if not all(find(f"cira_fewshot_T{t}_K{k}") for t in (1, 16) for k in ks):
        return print("skip", name)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True)
    for ax, t, title in zip(axes, (1, 16), ("Single flows (T = 1)", "Session windows (T = 16)")):
        runs = [models(load(f"cira_fewshot_T{t}_K{k}")) for k in ks]
        for j, k in enumerate(LABEL):
            mu, sd = np.array([r[k] for r in runs]).T
            ax.errorbar(np.array(ks) + (j - 1.5) * 0.35, mu, yerr=sd, fmt=MARKS[k] + "-", lw=2, ms=6, elinewidth=1,
                        color=COLORS[k], label=LABEL[k], zorder=5 if k == "Proposed" else 3)
        ax.plot(ks, mfc, "--", color=INK2, lw=1.5, marker="x", ms=5, label="MFC-DoH, as published")
        ax.set_xticks(ks)
        ax.set_xlabel("Labelled samples per tool")
        ax.set_title(title)
    axes[0].set_ylabel("F1 (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07), fontsize=8)
    fig.text(0.01, -0.12, "This work: macro-F1, mean ± SD over 50 support sets. "
             "MFC-DoH: meta-trained, averaging of F1 not confirmed.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, name, "cira_fewshot_T{1,16}_K{5,10,15,20}")


def training(run, name, title):
    d = find(run)
    if not d or not os.path.exists(os.path.join(d, "history.csv")):
        return print("skip", name, "- no history for", run)
    h = pd.read_csv(os.path.join(d, "history.csv"))
    best = int(h.loc[h.val_f1_macro.idxmax(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6))
    for ax, col, lab, f in zip(axes, ("train_loss", "val_f1_macro"),
                               ("Training loss", "Validation macro-F1 (%)"), (1, 100)):
        ax.plot(h.epoch, h[col] * f, color=COLORS["Proposed"], lw=2)
        ax.axvline(best, color=INK2, lw=1.2, ls="--")
        ax.set_title(lab)
        ax.set_xlabel("Epoch")
    b = h[h.epoch == best].iloc[0]
    axes[1].text(0.98, 0.05, f"dashed line: best epoch {best}, {100 * b.val_f1_macro:.2f}%",
                 transform=axes[1].transAxes, ha="right", fontsize=8, bbox=dict(fc="white", ec="none", pad=2))
    fig.suptitle(title + (" (fold 1)" if json.load(open(os.path.join(d, "metrics.json")))["folds"] > 1 else ""),
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, name, run)


def curves(run, name, title):
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    d = find(run)
    files = sorted(glob.glob(os.path.join(d, "preds_fold*.npz"))) if d else []
    if not files:
        return print("skip", name, "- no saved probabilities for", run)
    z = [np.load(f) for f in files]
    y = np.concatenate([a["y_true"] for a in z])
    cls = [str(c) for c in z[0]["class_names"]]
    keys = {"Proposed": "proposed", "RF": "baseline_RF", "XGB": "baseline_XGB", "MLP": "baseline_MLP"}
    P = {k: np.concatenate([a[v] for a in z]) for k, v in keys.items() if v in z[0].files}
    for kind in ("roc", "pr"):
        fig, axes = plt.subplots(1, len(cls), figsize=(2.5 * len(cls) + 0.4, 3.9), sharey=True)
        for c, ax in enumerate(axes):
            t = (y == c).astype(int)
            for k, p in P.items():
                if kind == "roc":
                    a, b, _ = roc_curve(t, p[:, c])
                    s = roc_auc_score(t, p[:, c])
                    a = np.maximum(a, 1e-5)
                else:
                    b, a, _ = precision_recall_curve(t, p[:, c])
                    s = average_precision_score(t, p[:, c])
                ax.plot(a, b, color=COLORS[k], lw=2, label=f"{LABEL[k]} {s:.4f}", zorder=5 if k == "Proposed" else 3)
            if kind == "roc":
                ax.set_xscale("log")
                ax.set_xlim(1e-5, 1)
            ax.set_ylim(0, 1.02)
            ax.set_title(cname(cls[c]))
            ax.set_xlabel("False positive rate (log)" if kind == "roc" else "Recall")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=7.5, handlelength=1.2,
                      title="AUC" if kind == "roc" else "Average precision", title_fontsize=7.5)
        axes[0].set_ylabel("True positive rate" if kind == "roc" else "Precision")
        fig.suptitle(f"{title}: {'ROC' if kind == 'roc' else 'precision-recall'}, one class vs rest",
                     x=0.01, ha="left", fontweight="bold", fontsize=10)
        fig.tight_layout()
        save(fig, f"{name}_{kind}", run)


def ablation(name):
    rows = [("Full model", "cira_tool_T16_ts4_ple"),
            ("No sliding training windows", "cira_tool_T16_ple"),
            ("No sliding windows, no feature tokens", "cira_tool_T16_cosine"),
            ("No residual fusion", "cira_tool_T16_ts4_ple_base")]
    # only runs made with the corrected window builder (they have saved probabilities) may be compared
    got = [(l, load(r), r) for l, r in rows if find(r) and glob.glob(os.path.join(find(r), "preds_fold*.npz"))]
    if len(got) < len(rows):
        return print(f"skip {name} - {len(got)} of {len(rows)} corrected runs available")
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    v = [models(m)["Proposed"][0] for _, m, _ in got]
    ax.axvline(v[0], color=INK2, lw=1.2, ls="--")
    for i, x in enumerate(v):
        ax.plot(x, i, "o", ms=8, color=COLORS["Proposed"] if i == 0 else "#9c9c9c")
        ax.annotate(f"{x:.2f}" + ("" if i == 0 else f" ({x - v[0]:+.2f})"), (x, i), (0, 7),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set_yticks(range(len(got)), [g[0] for g in got])
    ax.set_ylim(len(got) - 0.5, -0.7)
    ax.margins(x=0.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro-F1 (%), four classes, single split")
    ax.set_title("Ablation")
    save(fig, name, ", ".join(g[2] for g in got))


def main():
    global OUT, ROOTS
    OUT, ROOTS = sys.argv[1], sys.argv[2:]
    os.makedirs(OUT, exist_ok=True)
    five16 = "cira_five_T16_ts4_ple_holdout"
    probs = five16 + "_probs"
    confusion("cira_five_T1_holdout", "cm_five_T1", "Five classes, single flows")
    confusion(five16, "cm_five_T16", "Five classes, 16-flow windows")
    confusion("cira_five_T16_ts4_ple_cv5", "cm_five_T16_cv5", "Five classes, 16-flow windows")
    confusion("cira_tool_T16_ts4_ple_cv5", "cm_four_T16_cv5", "Four classes, 16-flow windows")
    confusion("cira_tool_T16_ts4_ple_group", "cm_four_T16_unseen", "Four classes, unseen sessions")
    for k in (5, 20):
        confusion(f"cira_fewshot_T16_K{k}", f"cm_fewshot_T16_K{k}", f"Few-shot, {k} samples per tool")
    per_class("cira_five_T1_holdout", "perclass_five_T1", "Proposed model per class, single flows")
    per_class(five16, "perclass_five_T16", "Proposed model per class, 16-flow windows")
    comparison([("Five classes, T = 1", "cira_five_T1_holdout"), ("Five classes, T = 16", five16)], "comparison_five")
    comparison([("Four classes, 5-fold CV", "cira_tool_T16_ts4_ple_cv5"),
                ("Four classes, unseen sessions", "cira_tool_T16_ts4_ple_group")], "comparison_four")
    fewshot("fewshot_curves")
    training("cira_five_T1_holdout", "training_five_T1", "Training, five classes, single flows")
    training(five16, "training_five_T16", "Training, five classes, 16-flow windows")
    curves(probs, "curves_five_T16", "Five classes, 16-flow windows")
    curves("cira_tool_T16_ts4_ple_cv5", "curves_four_T16", "Four classes, 16-flow windows")
    ablation("ablation")


if __name__ == "__main__":
    main()
