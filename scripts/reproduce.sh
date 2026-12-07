#!/usr/bin/env bash
# Reproduces every number of the paper. Each step is resumable: finished checkpoints and result files are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${DATA:-data}
CACHE=$DATA/SLP_cache
R=results/sivp
F=results/fast
TRAIN="--folds 3 --epochs 12 --input 320x256 --cache $CACHE --workers 6"
B1="uni_mode=heads,beta=1"
B1F="$B1,cons_agg=frame"

suite() { python sivp_suite.py --root "$DATA" --cache "$CACHE" "$@"; }
variant() {  # $1 = tag, $2 = test-time attributes of the trained jf (empty = jf itself), rest = suite arguments
  local tag=$1 set=$2; shift 2
  if [ -n "$set" ]; then suite --models $R --configs jf --set "$set" "$@" --tag "$tag"
  else suite --models $R --configs jf "$@" --tag "$tag"; fi
}
declare -A V=(
  [_b1]="$B1" [_b1f]="$B1F"
  [_med]="uni_mode=heads,beta=0,fuse_out=median" [_hard]="$B1F,cons_hard=5" [_peak]="$B1,rel_mode=peak"
  [_b1mean]="$B1,cons_agg=mean" [_b1trim]="$B1,cons_agg=trimmed" [_b1max]="$B1,cons_agg=max"
)
MIS="clean,rgb_stale,depth_stale,thermal_stale,rgb_other,depth_other,thermal_other"
MIS="$MIS,rgb+depth_stale,rgb+thermal_stale,depth+thermal_stale"
INDEP="rgb+depth_indep,rgb+thermal_indep,depth+thermal_indep"
SIM="rgb_similar,depth_similar,thermal_similar"
attrs() { if [ -n "$1" ]; then echo "${V[$1]}"; fi; }

# training: 9 reference configurations, then the configurations of this study
python train_eval.py --root "$DATA" --out $F --fast --cache "$CACHE" --workers 6
python train_eval.py --root "$DATA" --out $F --configs gated_no_drop $TRAIN
python train_eval.py --root "$DATA" --out $R --configs jf,quality_only,attn_mask_drop,jf_shared $TRAIN

suite --models $R --configs jf --folds 0,1,2 --conditions clean --all-frames --tag _all
for c in jf quality_only attn_mask_drop; do
  suite --models $R --configs $c --folds 0,1,2
  suite --models $R --configs $c --folds 0,1,2 --extra
done
suite --models $R --configs jf_shared --folds 0,1,2
for c in gated gated_no_q gated_no_drop learned_attn early_concat late_average depth thermal rgb; do
  suite --models $F --configs $c --folds 0,1,2
done
suite --models $F --configs gated --folds 0,1,2 --extra

for t in _b1 _b1f _med _hard _peak _b1mean _b1trim _b1max; do
  variant ${t}_all "${V[$t]}" --folds 0,1,2 --conditions clean --all-frames
done
for t in _b1 _b1f _med _hard _peak; do
  variant $t "${V[$t]}" --folds 0,1,2
  variant $t "${V[$t]}" --folds 0,1,2 --extra
done
for t in _med _hard _peak _b1mean _b1trim _b1max; do
  variant ${t}_core "${V[$t]}" --folds 0,1,2 --conditions "$MIS,$INDEP"
done
variant _indep "" --folds 0,1,2 --conditions "$INDEP"
variant _b1_indep "$B1" --folds 0,1,2 --conditions "$INDEP"
variant _b1f_indep "$B1F" --folds 0,1,2 --conditions "$INDEP"
suite --models $R --configs quality_only --folds 0,1,2 --conditions "$INDEP" --tag _indep
suite --models $F --configs gated --folds 0,1,2 --conditions "$INDEP" --tag _indep

for t in "" _b1 _b1f _med _hard; do variant ${t}_similar "$(attrs "$t")" --folds 0,1,2 --conditions "$SIM"; done
suite --models $R --configs quality_only --folds 0,1,2 --conditions "$SIM" --tag _similar
suite --models $F --configs gated --folds 0,1,2 --conditions "$SIM" --tag _similar
for t in "" _b1 _b1f _med _hard _peak; do
  variant ${t}_sim "$(attrs "$t")" --folds 0,1,2 --setting simLab --conditions clean
done

python sivp_timing.py --models $R --out $R

# two more training seeds on fold 0
for sd in 20260917 20260918; do
  O=results/seeds/s$sd
  python train_eval.py --root "$DATA" --out $O --configs jf,quality_only,gated --only-folds 0 --seed $sd $TRAIN
  S="--models $O --out $O --folds 0"
  suite $S --configs jf --conditions clean --all-frames --tag _all
  suite $S --configs jf --conditions clean --all-frames --set "$B1F" --tag _b1f_all
  for x in "" --extra; do
    suite $S --configs jf $x
    suite $S --configs jf --set "$B1F" --tag _b1f $x
    suite $S --configs quality_only,gated $x
  done
done

# analysis: fold 0 exploratory, folds 1-2 confirmatory, all folds; seed spread
for s in explore confirm all; do python sivp_analyze.py --set $s; done
python sivp_seeds.py
