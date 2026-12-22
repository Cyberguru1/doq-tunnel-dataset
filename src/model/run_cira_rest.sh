#!/bin/bash
# Finish the CIRA runs from a terminal, one at a time, independent of the notebook connection.
# usage: bash src/model/run_cira_rest.sh DATASET_DIR     (e.g. /content/drive/MyDrive/doq-dataset)
# Waits for any training already running, skips runs finished since the first start, copies each run to Drive.
DS=$1
TOOL=$DS/cira-dohbrw-2020-bytool
FIVE=$DS/cira-dohbrw-2020,$TOOL
RES=$DS/results/cira
STAMP=results/.rest_started
mkdir -p results "$RES"
[ -f $STAMP ] || touch $STAMP

wait_idle() { while pgrep -f "src/model/train.py" > /dev/null; do sleep 20; done; }

run() {  # run NAME train.py-options...
  local name=$1 out=results/$1; shift
  wait_idle; sleep 45; wait_idle
  if [ $out/metrics.json -nt $STAMP ]; then echo "SKIP $name (already done)"; return; fi
  echo "START $name $(date -u +%H:%M:%S)"
  mkdir -p $out
  if python src/model/train.py --dataset cira "$@" --out $out > $out/console.txt 2>&1
  then echo "OK $name $(date -u +%H:%M:%S)"; else echo "FAIL $name"; tail -n 5 $out/console.txt; fi
  cp -r $out "$RES"/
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
# same command as run 7b, repeated because 7b ran before class probabilities were saved (needed for ROC / PR curves)
run cira_five_T16_ts4_ple_holdout_probs --root $FIVE --task five --seq-len 16 --train-stride 4 --test-size 0.2 --val-size 0.1 $E $PLE --baselines

wait_idle
for d in results/cira_*; do cp -r $d "$RES"/; done
python src/model/compare.py results/cira_* > "$RES"/comparison.md
{ git log --oneline -1; date -u; python --version; nvidia-smi -L
  pip list 2>/dev/null | grep -iE "^(torch|numpy|pandas|scikit-learn|xgboost) "; } > "$RES"/MANIFEST.txt
echo "ALL DONE $(date -u +%H:%M:%S)"
