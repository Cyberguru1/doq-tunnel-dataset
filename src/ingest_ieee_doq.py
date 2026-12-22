"""Ingest the IEEE DataPort "DoQ+QUIC web traffic" archive (Csikor et al., doi 10.21227/km5h-g294).

The download is one outer zip holding one nested zip per capture location
(wisc1.zip, utah2.zip, ...). Each nested zip holds one packet-level CSV per page visit:

    <location>/<site>/<visit>_<site>/<visit>_<site>.csv
    columns (semicolon separated): protocol;length;relative_time;direction;src_ip;src_port;dst_ip;dst_port

Two modes:

  inspect   print the layout and the facts the feature extractor depends on
            (separator, protocol codes, ports, time-column semantics, DoQ packets per visit)

      python src/ingest_ieee_doq.py inspect --zip doq_quic_dataset.zip --work /content/ieee

  extract   run every visit through the shared 28-feature extractor (DoQ packets only)
            and write one benign-DoQ feature CSV + a JSON summary

      python src/ingest_ieee_doq.py extract --zip doq_quic_dataset.zip --work /content/ieee \
          --out benign_doq_ieee.csv --max-visits-per-site 3

Nested zips are copied out of the outer zip once (to --work) and their CSV members are read
in place, so nothing else is unpacked to disk.
"""

import argparse
import collections
import io
import json
import os
import random
import time
import zipfile

import numpy as np
import pandas as pd

from extract_features import FEATURE_COLS, extract_features

DOQ_PORT = 853
COLS = ["protocol", "length", "relative_time", "direction", "src_ip", "src_port", "dst_ip", "dst_port"]


def nested_archives(outer_zip, work, only=None):
    """Copy each nested zip out of the outer archive (skipped if already there). Yields paths."""
    os.makedirs(work, exist_ok=True)
    with zipfile.ZipFile(outer_zip) as z:
        for info in z.infolist():
            name = os.path.basename(info.filename)
            if not name.endswith(".zip"):
                continue
            if only and name[:-4] not in only:
                continue
            dst = os.path.join(work, name)
            if not (os.path.exists(dst) and os.path.getsize(dst) == info.file_size):
                with z.open(info) as src, open(dst, "wb") as out:
                    while True:
                        buf = src.read(1 << 24)
                        if not buf:
                            break
                        out.write(buf)
            yield dst


def visit_members(zf):
    """CSV members of one nested zip as (member name, site, visit)."""
    out = []
    for n in zf.namelist():
        if not n.endswith(".csv"):
            continue
        parts = n.split("/")
        site = parts[-3] if len(parts) >= 3 else "?"
        visit = parts[-2] if len(parts) >= 2 else os.path.basename(n)[:-4]
        out.append((n, site, visit))
    return out


def read_visit(zf, member):
    """One visit CSV as a DataFrame with the eight expected columns (separator auto-detected)."""
    raw = zf.read(member)
    head = raw[:400].decode("utf-8", "replace")
    sep = ";" if head.count(";") > head.count(",") else ","
    df = pd.read_csv(io.BytesIO(raw), sep=sep)
    df.columns = [c.strip() for c in df.columns]
    return df


def doq_rows(df):
    """Rows that are DoQ (UDP 853 on either side). The port test does not rely on the protocol code."""
    return df[(df["src_port"] == DOQ_PORT) | (df["dst_port"] == DOQ_PORT)]


def to_events(df, time_is_delta):
    """Packet events for the shared extractor. relative_time is made cumulative when it is a delta."""
    t = df["relative_time"].astype(float).to_numpy()
    ts = np.cumsum(t) if time_is_delta else t
    ev = []
    for i, row in enumerate(df.itertuples(index=False)):
        ev.append({"ts": float(ts[i]), "length": int(row.length), "direction": None,
                   "src_ip": str(row.src_ip), "src_port": int(row.src_port),
                   "dst_ip": str(row.dst_ip), "dst_port": int(row.dst_port)})
    return ev


def time_is_delta(df):
    """True when relative_time is a per-packet gap (not monotonic), False when it is cumulative."""
    t = df["relative_time"].astype(float).to_numpy()
    return bool(len(t) > 2 and np.any(np.diff(t) < 0))


def inspect(args):
    rng = random.Random(args.seed)
    for path in nested_archives(args.zip, args.work, args.only):
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            members = visit_members(zf)
            ext = collections.Counter(os.path.splitext(n)[1] or "(dir)" for n in names)
            sites = collections.Counter(m[1] for m in members)
            print(f"\n=== {os.path.basename(path)}: {len(names)} entries, {len(members)} visit CSVs, "
                  f"{len(sites)} sites, extensions {dict(ext.most_common(5))}")
            if not members:
                print("  first entries:", names[:8])
                continue
            v = np.array(list(sites.values()))
            print(f"  visits per site: min {v.min()} median {int(np.median(v))} max {v.max()}")
            sample = rng.sample(members, min(args.sample, len(members)))
            proto = collections.Counter()
            proto_port = collections.Counter()
            dirs = collections.Counter()
            resolvers = collections.Counter()
            n_delta = 0
            pk_all, pk_doq, dur_doq = [], [], []
            bad = 0
            for i, (m, site, visit) in enumerate(sample):
                try:
                    df = read_visit(zf, m)
                except Exception as e:  # noqa: BLE001
                    bad += 1
                    print("  unreadable:", m, e)
                    continue
                if i == 0:
                    print("  columns:", list(df.columns))
                    print(df.head(4).to_string(index=False))
                if list(df.columns) != COLS:
                    bad += 1
                    continue
                proto.update(df["protocol"].tolist())
                d = doq_rows(df)
                proto_port.update(("doq853", int(p)) for p in d["protocol"].tolist())
                proto_port.update(("other", int(p)) for p in df.drop(d.index)["protocol"].tolist())
                dirs.update(df["direction"].tolist())
                delta = time_is_delta(df)
                n_delta += delta
                pk_all.append(len(df))
                pk_doq.append(len(d))
                if len(d):
                    ts = np.cumsum(df["relative_time"].astype(float).to_numpy()) if delta \
                        else df["relative_time"].astype(float).to_numpy()
                    td = ts[d.index.to_numpy() - df.index[0]]
                    dur_doq.append(float(td.max() - td.min()))
                    out = d[d["dst_port"] == DOQ_PORT]
                    resolvers.update(out["dst_ip"].astype(str).unique().tolist())
            q = lambda a: [round(float(x), 4) for x in np.percentile(a, [0, 25, 50, 75, 100])] if len(a) else []
            print(f"  sampled {len(sample)} visits ({bad} skipped)")
            print("  protocol codes (all packets):", dict(proto))
            print("  protocol code vs port-853 test:", dict(proto_port))
            print("  direction codes:", dict(dirs))
            print(f"  relative_time is a per-packet gap in {n_delta}/{len(sample)} visits")
            print("  packets per visit (min/q1/median/q3/max):", q(pk_all))
            print("  DoQ packets per visit:", q(pk_doq), " visits with no DoQ packet:", int(np.sum(np.array(pk_doq) == 0)))
            print("  DoQ time span per visit, seconds:", q(dur_doq))
            print("  DoQ resolver IPs:", resolvers.most_common(6))


def extract(args):
    rng = random.Random(args.seed)
    frames = []
    summary = {"zip": os.path.basename(args.zip), "window_sec": args.window_sec, "min_packets": args.min_packets,
               "max_visits_per_site": args.max_visits_per_site, "seed": args.seed, "archives": {}}
    t0 = time.time()
    for path in nested_archives(args.zip, args.work, args.only):
        loc = os.path.basename(path)[:-4]
        stat = collections.Counter()
        with zipfile.ZipFile(path) as zf:
            by_site = collections.defaultdict(list)
            for m, site, visit in visit_members(zf):
                by_site[site].append((m, visit))
            stat["sites"] = len(by_site)
            for site in sorted(by_site):
                visits = sorted(by_site[site])
                stat["visits_total"] += len(visits)
                if args.max_visits_per_site and len(visits) > args.max_visits_per_site:
                    visits = rng.sample(visits, args.max_visits_per_site)
                for m, visit in visits:
                    try:
                        df = read_visit(zf, m)
                    except Exception:  # noqa: BLE001
                        stat["unreadable"] += 1
                        continue
                    if list(df.columns) != COLS:
                        stat["bad_columns"] += 1
                        continue
                    stat["visits_read"] += 1
                    delta = time_is_delta(df)
                    if delta:
                        df = df.assign(relative_time=np.cumsum(df["relative_time"].astype(float).to_numpy()))
                    d = doq_rows(df)
                    stat["packets_all"] += len(df)
                    stat["packets_doq"] += len(d)
                    if len(d) < args.min_packets:
                        stat["visits_without_doq"] += 1
                        continue
                    feats = extract_features(to_events(d, time_is_delta=False), window_sec=args.window_sec,
                                             idle_timeout=args.idle_timeout, min_packets=args.min_packets)
                    if feats.empty:
                        stat["visits_without_doq"] += 1
                        continue
                    stat["visits_with_windows"] += 1
                    # one persistent client->resolver session per visit: unique across the whole archive
                    feats["flow_id"] = f"ieee/{loc}/{visit}/" + feats["flow_id"].astype(str)
                    feats["site"] = site
                    feats["visit"] = visit
                    feats["location"] = loc
                    frames.append(feats)
                    stat["windows"] += len(feats)
        summary["archives"][loc] = dict(stat)
        print(f"[{loc}] {dict(stat)}  ({time.time() - t0:.0f}s)", flush=True)

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FEATURE_COLS)
    out["class"] = "benign_doq"
    out["tool"] = None
    out["source"] = "ieee_doqquic"
    cols = FEATURE_COLS + ["flow_id", "window_start_ts", "class", "tool", "source", "location", "site", "visit"]
    out = out[[c for c in cols if c in out.columns]]
    out.to_csv(args.out, index=False)
    summary["windows_total"] = int(len(out))
    summary["sessions_total"] = int(out["flow_id"].nunique()) if len(out) else 0
    summary["seconds"] = round(time.time() - t0, 1)
    with open(os.path.splitext(args.out)[0] + "_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {len(out)} windows from {summary['sessions_total']} sessions to {args.out}")
    if len(out):
        print(out[["num_packets", "num_bytes", "duration", "len_mean"]].describe().round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("inspect", "extract"):
        p = sub.add_parser(name)
        p.add_argument("--zip", required=True, help="the outer IEEE DataPort zip")
        p.add_argument("--work", default="ieee_work", help="where the nested zips are copied")
        p.add_argument("--only", nargs="*", help="nested archive names to use, e.g. mass4 wisc1 (default: all)")
        p.add_argument("--seed", type=int, default=0)
    sub.choices["inspect"].add_argument("--sample", type=int, default=300, help="visits sampled per archive")
    e = sub.choices["extract"]
    e.add_argument("--out", required=True)
    e.add_argument("--max-visits-per-site", type=int, default=0, help="0 = every visit")
    e.add_argument("--window-sec", type=float, default=10.0)
    e.add_argument("--idle-timeout", type=float, default=120.0)
    e.add_argument("--min-packets", type=int, default=2)
    args = ap.parse_args()
    (inspect if args.mode == "inspect" else extract)(args)


if __name__ == "__main__":
    main()
