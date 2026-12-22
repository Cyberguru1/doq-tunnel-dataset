#!/bin/bash
# Finish the CIRA runs one at a time. Safe to restart on a new VM: runs already complete on Drive are skipped.
# usage: bash src/model/run_cira_rest.sh DATASET_DIR     (e.g. /content/drive/MyDrive/doq-dataset)
# Each finished run (models, probabilities, metrics, report, console output) is copied to Drive and its report printed.
DS=$1
TOOL=$DS/cira-dohbrw-2020-bytool
FIVE=$DS/cira-dohbrw-2020,$TOOL
OLD=$DS/results/cira        # earlier runs: only read, never written
RES=$DS/results/cira_v2     # new runs; an existing run folder is never overwritten
mkdir -p results "$RES"
exec > >(tee -a "$RES/run_cira_rest.log") 2>&1
echo "=== runner started $(date -u) on $(git log --oneline -1)"

wait_idle() { while pgrep -f "^[^ ]*python[0-9.]* src/model/train.py" > /dev/null; do sleep 20; done; }

run() {  # run NAME train.py-options...
  local name=$1 out=results/$1; shift
  wait_idle
  # preds_fold0.npz exists only for runs made with the current code, and is copied only when a run completes
  if [ -f "$RES/$name/preds_fold0.npz" ]; then echo "SKIP $name (already done)"; return; fi
  echo "START $name $(date -u +%H:%M:%S)"
  mkdir -p $out
  if python src/model/train.py --dataset cira "$@" --out $out > $out/console.txt 2>&1
  then
    [ -e "$RES/$name" ] && mv "$RES/$name" "$RES/$name.incomplete_$(date -u +%m%d_%H%M%S)"  # interrupted copy: keep it aside
    mkdir -p "$RES/$name" && cp -n $out/[!p]* "$RES/$name"/ && cp -n $out/preds_fold[!0]*.npz "$RES/$name"/ 2> /dev/null
    cp -n $out/preds_fold0.npz "$RES/$name"/ && echo "OK $name $(date -u +%H:%M:%S), saved to Drive"
    grep -E "fold [0-9]+\]|baseline" $out/console.txt; cat $out/report.md
  else echo "FAIL $name"; tail -n 15 $out/console.txt; mkdir -p "$RES/failed" && cp $out/console.txt "$RES/failed/${name}_$(date -u +%m%d_%H%M%S).txt"; fi
}

PLE="--feat-embed ple --sched cosine"
E="--epochs 80 --patience 15"
T16="--root $TOOL --task tool --seq-len 16"

run cira_tool_T16_ts4_ple        $T16 --train-stride 4 $E $PLE --baselines
run cira_tool_T16_ple            $T16 $E $PLE
run cira_tool_T16_cosine         $T16 $E --sched cosine
run cira_tool_T16                $T16 $E
run cira_tool_T16_ts4_ple_base   $T16 --train-stride 4 --variant base $E $PLE
run cira_tool_T16_ts4_ple_group  $T16 --train-stride 4 --split group $E $PLE --baselines
run cira_tool_T16_ts4_ple_cv5    $T16 --train-stride 4 --cv 5 $E $PLE --baselines
run cira_tool_T32_ts8_ple_cv5    --root $TOOL --task tool --seq-len 32 --train-stride 8 --cv 5 $E $PLE --baselines
run cira_five_T16_ts4_ple_cv5    --root $FIVE --task five --seq-len 16 --train-stride 4 --cv 5 $E $PLE --baselines
# same command as run 7b, repeated because 7b ran before class probabilities were saved (needed for ROC / PR curves)
run cira_five_T16_ts4_ple_holdout_probs --root $FIVE --task five --seq-len 16 --train-stride 4 --test-size 0.2 --val-size 0.1 $E $PLE --baselines

wait_idle
python src/model/compare.py "$OLD"/cira_five_T1_holdout "$OLD"/cira_five_T16_ts4_ple_holdout "$OLD"/cira_fewshot_* "$RES"/cira_* | tee "$RES"/comparison.md
{ git log --oneline -1; date -u; python --version; nvidia-smi -L
  pip list 2>/dev/null | grep -iE "^(torch|numpy|pandas|scikit-learn|xgboost) "; } > "$RES"/MANIFEST.txt
echo "ALL DONE $(date -u +%H:%M:%S)"
