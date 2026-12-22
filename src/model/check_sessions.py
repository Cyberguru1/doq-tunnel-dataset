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

    X, M, y, g, idx = make_sequences(df, df.attrs["feature_cols"], a.seq_len, a.seq_len)
    valid = idx[idx >= 0]
    full = M.all(1)
    print(f"windows T={a.seq_len}: {len(X):,}; full {int(full.sum()):,}; padded {int((~full).sum()):,}; "
          f"flows in more than one window {len(valid) - len(np.unique(valid)):,}; flows covered {len(np.unique(valid)):,}")
    for c, n in enumerate(names):
        print(f"  {n:10s} windows {int((y == c).sum()):8,}  padded {int(((y == c) & ~full).sum()):8,}")


if __name__ == "__main__":
    main()
