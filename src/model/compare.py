#!/usr/bin/env python3
"""Build the comparison table: our runs (results/*/metrics.json) vs published
results on CIRA-CIC-DoHBrw-2020.

Usage: python src/model/compare.py results/cira_* > results/comparison.md
"""

from __future__ import annotations

import json
import os
import sys

# Published results on CIRA-CIC-DoHBrw-2020 (numbers as reported by the papers; protocols differ,
# see the "protocol" column). Values in percent.
LITERATURE = [
    # task, method, paper, protocol, accuracy, f1_macro, f1_weighted, notes
    # ---- five classes: non-DoH / benign-DoH / dns2tcp / dnscat2 / iodine --------------------------------
    ("five", "PRIMARY BASE PAPER: MTL-DoHTA task 3 (2D-CNN + GradNorm + static attention, multi-task)",
     "Jung & Kwak, Sensors 25(4):993, 2025", "random 8:2 hold-out, single run, per flow, all 1,159,241 flows",
     None, 98.37, None, "F1 averaging not stated; task 1 98.91 / task 2 99.88 / mean of tasks 99.05"),
    ("five", "FF-MR (ResNet on 1,024 header bytes + 29 session stats, multi-head attention)",
     "Wang et al., Applied Sciences 12(24):12644, 2022", "6:2:2 hold-out, re-segmented pcap sessions",
     None, 99.78, None, "macro P 99.72 / R 99.73; uses header bytes"),
    # ---- few-shot ---------------------------------------------------------------------------------------
    # MFC-DoH Table 3 (P / R / F1) and Table 4 (accuracy, K=5 and 10 only). Per flow, 28 DoHLyzer features,
    # 3 "new" tunnel-tool classes with K samples each, after MAML meta-training on 3 OTHER tool classes
    # (6 tools = CIRA dns2tcp/dnscat2/iodine + HKD dnstt/tcp-over-dns/tuns; the paper does not say which
    # three are the test classes, the size of the query set, or how P/R/F1 are averaged). 50 repetitions.
    ("fewshot", "SECONDARY BASE PAPER: MFC-DoH, 5-shot (MAML + frequency-domain CNN + multi-head attention)",
     "Liu et al., ACM Computing Frontiers 2024", "5 samples per tool class, 3 tool classes, mean of 50 runs, meta-trained on 3 other tools",
     88.5, 86.00, None, "P 88 / R 86; their K-shot baselines: RF 41, XGBoost 48, LightGBM 51 F1"),
    ("fewshot", "SECONDARY BASE PAPER: MFC-DoH, 10-shot (MAML + frequency-domain CNN + multi-head attention)",
     "Liu et al., ACM Computing Frontiers 2024", "10 samples per tool class, 3 tool classes, mean of 50 runs, meta-trained on 3 other tools",
     90.2, 88.00, None, "P 90 / R 89; their K-shot baselines: RF 79, XGBoost 78, LightGBM 82 F1"),
    ("fewshot", "SECONDARY BASE PAPER: MFC-DoH, 15-shot (MAML + frequency-domain CNN + multi-head attention)",
     "Liu et al., ACM Computing Frontiers 2024", "15 samples per tool class, 3 tool classes, mean of 50 runs, meta-trained on 3 other tools",
     None, 89.00, None, "P 90 / R 89; their K-shot baselines: RF 81, XGBoost 81, LightGBM 82 F1"),
    ("fewshot", "SECONDARY BASE PAPER: MFC-DoH, 20-shot (MAML + frequency-domain CNN + multi-head attention)",
     "Liu et al., ACM Computing Frontiers 2024", "20 samples per tool class, 3 tool classes, mean of 50 runs, meta-trained on 3 other tools",
     None, 91.00, None, "P 91 / R 91; their K-shot baselines: RF 84, XGBoost 83, LightGBM 85 F1"),
    # ---- four classes: benign-DoH / dns2tcp / dnscat2 / iodine -----------------------------------------
    ("tool", "EnhancedRLGWO + Random Forest (12 selected features)",
     "Sammour et al., Frontiers in Computer Science 7, 2026", "4-class (benign/iodine/dns2tcp/dnscat2), split ratio not stated",
     99.82, None, 99.82, "per-tool P/R/F1 reported as 0.98; abstract says 99.79"),
    ("tool", "Random Forest (all 28 features)",
     "reported in Sammour et al. 2026 (Table 4)", "4-class",
     98.50, None, 98.45, ""),
    ("tool", "CNN-LSTM",
     "reported in Sammour et al. 2026 (Table 4)", "4-class",
     97.90, None, 97.85, ""),
    ("tool", "Contrastive sequence learning",
     "Computers 15(9):617, 2026", "per-tool recall dns2tcp 96.74 / dnscat2 93.89 / iodine 89.12",
     None, None, None, "sequence input"),
    ("tool", "Hierarchical GBDT (tool level)",
     "Mitsuhashi et al., IEEE TNSM, 2023", "6 tools incl. dnstt/tcp-over-dns/tuns on their own captures",
     98.02, None, None, "not the same class set"),
    ("binary", "LSTM (time-series)", "MontazeriShatoori et al., DASC 2020", "layer 2, flow-level", None, None, 99.90, ""),
    ("binary", "Balanced stacked RF", "Zebin et al., 2022", "layer 2", None, None, 99.90, ""),
    ("binary", "Ensemble ML", "Aggarwal et al.", "layer 2", None, None, 99.99, ""),
    ("binary", "MTL-DoHTA task-2", "Jung & Kwak, Sensors 2025", "8:2 split", None, None, 99.88, ""),
    ("binary", "BiLSTM", "Casanova et al.", "layer 2", None, None, 99.90, ""),
    ("l1", "Random Forest", "Singh et al.", "layer 1 (DoH vs non-DoH)", None, None, 100.0, ""),
    ("l1", "MTL-DoHTA task-1", "Jung & Kwak, Sensors 2025", "8:2 split", None, None, 98.91, ""),
]


def fmt(v):
    return "-" if v is None else f"{v:.2f}"


def ours(path):
    m = json.load(open(os.path.join(path, "metrics.json")))
    a = m["args"]
    rows = []
    level = "flow" if "flow_level" in m else "window"
    agg = m["flow_level"]["aggregate"] if "flow_level" in m else m["window_level"]["aggregate"]
    name = f"**Proposed TD-DilConv-BiLSTM ({a['variant']}, T={a['seq_len']})**"
    proto = f"{a['split']} split" + (f", {a['cv']}-fold CV" if a.get("cv") else f", test={a['test_size']}")
    task = a["task"]
    if a.get("shots"):  # few-shot runs get their own section
        proto = f"{a['shots']}-shot ({a['shots']} {'flows' if a['seq_len'] == 1 else 'windows of %d flows' % a['seq_len']} per class, trained from scratch), {a['shot_repeats']} support sets, {a['task']} task"
        task = "fewshot"
    a = dict(a, task=task)
    notes = f"± {agg['f1_macro']['std']*100:.2f} (macro-F1 std)" if (a.get("cv") or a.get("shots")) else ""
    if "tasks_mean_f1_macro" in agg:
        notes += (f"; task 1 {agg['task1_f1_macro']['mean']*100:.2f} / task 2 {agg['task2_f1_macro']['mean']*100:.2f}"
                  f" / mean of tasks {agg['tasks_mean_f1_macro']['mean']*100:.2f}")
    rows.append((a["task"], name, "this work", f"{proto}, {level}-level",
                 agg["accuracy"]["mean"] * 100, agg["f1_macro"]["mean"] * 100, agg["f1_weighted"]["mean"] * 100,
                 notes))
    for b, agg in m.get("baselines", {}).items():
        rows.append((a["task"], f"{b} (same split, T={a['seq_len']})", "this work", proto,
                     agg["accuracy"]["mean"] * 100, agg["f1_macro"]["mean"] * 100, agg["f1_weighted"]["mean"] * 100, ""))
    return rows


def main():
    rows = list(LITERATURE)
    for p in sys.argv[1:]:
        if os.path.exists(os.path.join(p, "metrics.json")):
            rows += ours(p)
    titles = {"five": "five classes (non-DoH / benign / dns2tcp / dnscat2 / iodine) - primary base paper MTL-DoHTA",
              "fewshot": "few-shot tunnel-tool identification - secondary base paper MFC-DoH",
              "tool": "four classes (benign / dns2tcp / dnscat2 / iodine)",
              "binary": "benign-DoH vs malicious-DoH", "l1": "DoH vs non-DoH"}
    for task in ("five", "fewshot", "tool", "binary", "l1"):
        sub = [r for r in rows if r[0] == task]
        if not sub:
            continue
        print(f"\n## Task: {titles[task]}\n")
        print("| Method | Source | Protocol | Accuracy | F1 macro | F1 weighted | Notes |")
        print("|---|---|---|---|---|---|---|")
        for r in sub:
            print(f"| {r[1]} | {r[2]} | {r[3]} | {fmt(r[4])} | {fmt(r[5])} | {fmt(r[6])} | {r[7]} |")


if __name__ == "__main__":
    main()
