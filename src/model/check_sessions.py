"""Checks on the session key used for windows (CIRA-CIC-DoHBrw-2020).

The session key is "SourceIP>DestinationIP|class". This prints how many (SourceIP, DestinationIP)
pairs carry flows of more than one class, i.e. how much the class part of the key matters, and how
many windows per class the tail rule produces.

    python src/model/check_sessions.py --root TOTAL_CSVS,PER_TOOL_CSVS --task five --seq-len 16
"""
import argparse

import numpy as np

from data import load_cira, make_sequences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="five")
    ap.add_argument("--seq-len", type=int, default=16)
    a = ap.parse_args()

    df = load_cira(a.root, a.task)
    names = df.attrs["class_names"]
    pair = df["group"].astype(str).str.rsplit("|", n=1).str[0]
    per_pair = df.groupby(pair)["label_name"].nunique()
    mixed = per_pair[per_pair > 1].index
    in_mixed = pair.isin(mixed)
    print(f"flows {len(df):,}; sessions (pair+class) {df['group'].nunique():,}; IP pairs {pair.nunique():,}")
    print(f"IP pairs with more than one class: {len(mixed):,}; flows in those pairs: {int(in_mixed.sum()):,} "
          f"({100 * in_mixed.mean():.2f}%)")
    if len(mixed):
        tab = df[in_mixed].groupby([pair[in_mixed], "label_name"]).size().unstack(fill_value=0)
        print("class mix of those pairs (flows), largest 15 pairs, IPs hidden:")
        tab = tab.loc[tab.sum(1).sort_values(ascending=False).index[:15]].reset_index(drop=True)
        print(tab.to_string())
        print("flows in mixed pairs, per class:", df[in_mixed]["label_name"].value_counts().to_dict())

    # label-free sessions: the same windows built from the IP pair alone (what a deployed detector can do)
    T = a.seq_len
    o = df.assign(pair=pair.to_numpy()).sort_values(["pair", "ts"], kind="mergesort")
    lab = o["label"].to_numpy()
    pid = o["pair"].to_numpy()
    start = np.r_[True, pid[1:] != pid[:-1]]
    pos = np.arange(len(o)) - np.maximum.accumulate(np.where(start, np.arange(len(o)), 0))
    win = np.cumsum(start | (pos % T == 0)) - 1
    n_win = int(win.max()) + 1
    lo = np.full(n_win, 10**9); hi = np.full(n_win, -1)
    np.minimum.at(lo, win, lab); np.maximum.at(hi, win, lab)
    mixed_win = lo != hi
    print(f"label-free windows T={T} (IP pair + time order): {n_win:,}; windows holding more than one class: "
          f"{int(mixed_win.sum()):,} ({100 * mixed_win.mean():.3f}%); flows in them: {int(mixed_win[win].sum()):,} "
          f"({100 * mixed_win[win].mean():.3f}%)")
    changes = int(((lab[1:] != lab[:-1]) & ~start[1:]).sum())
    print(f"class changes between consecutive flows of one IP pair: {changes:,} of {len(o) - int(start.sum()):,} transitions")
    ts = o["ts"].to_numpy()
    if np.isfinite(ts).all() and len(mixed):
        spans = o[o["pair"].isin(mixed)].groupby(["pair", "label_name"])["ts"].agg(["min", "max"])
        ov = 0
        for _, grp in spans.groupby(level=0):
            v = grp.sort_values("min").to_numpy()
            ov += int((v[1:, 0] < np.maximum.accumulate(v[:, 1])[:-1]).sum())
        print(f"mixed IP pairs: class time ranges that overlap another class of the same pair: {ov} of {len(spans)}")

    X, M, y, g, idx = make_sequences(df, df.attrs["feature_cols"], a.seq_len, a.seq_len)
    valid = idx[idx >= 0]
    full = M.all(1)
    print(f"windows T={a.seq_len}: {len(X):,}; full {int(full.sum()):,}; padded {int((~full).sum()):,}; "
          f"flows in more than one window {len(valid) - len(np.unique(valid)):,}; flows covered {len(np.unique(valid)):,}")
    for c, n in enumerate(names):
        print(f"  {n:10s} windows {int((y == c).sum()):8,}  padded {int(((y == c) & ~full).sum()):8,}")


if __name__ == "__main__":
    main()
