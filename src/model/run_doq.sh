#!/usr/bin/env bash
# First DoQ experiments (goal 3): binary benign-DoQ vs malicious-DoQ, one 10 s window per sample (T=1).
#
#   bash src/model/run_doq.sh DOQ_DATASET.csv [RESULTS_DIR]
#
# D1  random stratified split (70/10/20)
# D2  unseen sessions (group split on flow_id)
# D3  unseen benign source: the IEEE DoQ+QUIC windows are test-only
# D4  unseen benign source: the lab and public-trace benign windows are test-only
# D5  D3 without duration / volume / timing features (packet-length shape, bursts and ratios only)
set -u
CSV="$1"
OUT="${2:-results}"
COMMON="--dataset doq --csv $CSV --task binary --seq-len 1 --epochs 60 --patience 12 --feat-embed ple --sched cosine --baselines"
TIMEVOL="duration,num_packets,num_bytes,packets_per_sec,bytes_per_sec,pkts_out,pkts_in,bytes_out,bytes_in,iat_mean,iat_std,iat_max,iat_min,iat_out_mean,iat_in_mean"

run() {  # name, extra options
    name="$1"; shift
    echo "=== $name"
    python src/model/train.py $COMMON "$@" --out "$OUT/$name" 2>&1 | grep -v '^epoch'
}

run doq_bin_T1
run doq_bin_T1_group --split group
run doq_bin_T1_unseen_ieee --test-source ieee_doqquic
run doq_bin_T1_unseen_lab --test-source lab_dnsproxy,doq_traces
run doq_bin_T1_unseen_ieee_shape --test-source ieee_doqquic --drop-features "$TIMEVOL"
echo "=== all DoQ runs finished"
