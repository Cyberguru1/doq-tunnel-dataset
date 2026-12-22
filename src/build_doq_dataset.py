"""Build the DoQ tunnelling dataset used by the detector (goal 3).

Joins the lab dataset (malicious dnstt-over-DoQ windows + lab / public-trace benign windows, i.e. the
combined.csv written by merge_dataset.py) with benign windows from the IEEE DoQ+QUIC archive
(benign_doq_ieee.csv written by ingest_ieee_doq.py). All rows already share the 28 FEATURE_COLS.

The IEEE part is far larger than the rest, so a fixed number of windows per capture location is drawn
at random (whole sessions are kept together).

    python src/build_doq_dataset.py --lab combined.csv --ieee benign_doq_ieee.csv \
        --ieee-per-location 1000 --out doq_dataset_v2.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from extract_features import FEATURE_COLS

KEEP = FEATURE_COLS + ["flow_id", "window_start_ts", "class", "tool", "source"]


def sample_sessions(df, n_windows, rng):
    """Random whole sessions (flow_id) until about n_windows windows are collected."""
    sizes = df.groupby("flow_id").size()
    order = rng.permutation(len(sizes))
    take = sizes.index[order][np.cumsum(sizes.to_numpy()[order]) <= n_windows]
    return df[df["flow_id"].isin(take)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lab", required=True, help="combined.csv from merge_dataset.py")
    ap.add_argument("--ieee", required=True, help="benign_doq_ieee.csv from ingest_ieee_doq.py")
    ap.add_argument("--ieee-per-location", type=int, default=1000, help="IEEE windows drawn per capture location (0 = all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    lab = pd.read_csv(a.lab)
    ieee = pd.read_csv(a.ieee)
    missing = [c for c in FEATURE_COLS if c not in lab.columns or c not in ieee.columns]
    if missing:
        raise SystemExit(f"feature columns missing: {missing}")

    parts = [lab]
    for loc, g in ieee.groupby("location"):
        parts.append(g if not a.ieee_per_location else sample_sessions(g, a.ieee_per_location, rng))
    out = pd.concat(parts, ignore_index=True)
    out = out[[c for c in KEEP if c in out.columns] + [c for c in ("location", "site", "visit") if c in out.columns]]
    out[FEATURE_COLS] = out[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out.to_csv(a.out, index=False)

    table = out.groupby(["class", "source"], dropna=False).agg(windows=("flow_id", "size"), sessions=("flow_id", "nunique"))
    print(table.to_string())
    print(f"wrote {len(out):,} windows to {a.out}")
    stats = out.groupby("source")[["duration", "num_packets", "len_mean"]].median().round(3)
    print("median per source:\n" + stats.to_string())
    summary = {"lab": os.path.basename(a.lab), "ieee": os.path.basename(a.ieee), "ieee_per_location": a.ieee_per_location,
               "seed": a.seed, "windows": int(len(out)),
               "by_class_source": {f"{c}|{s}": {"windows": int(r.windows), "sessions": int(r.sessions)}
                                   for (c, s), r in table.iterrows()},
               "ieee_windows_available": int(len(ieee)), "ieee_sessions_available": int(ieee["flow_id"].nunique())}
    json.dump(summary, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
