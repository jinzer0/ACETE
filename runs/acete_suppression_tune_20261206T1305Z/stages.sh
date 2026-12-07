#!/usr/bin/env bash
set -eu -o pipefail
cd /home/tmluser2/ACETE
r=runs/acete_suppression_tune_20261206T1305Z
ref=runs/acete_surgery_nofeedback_20261205T2316Z
py=/home/tmluser2/miniconda3/envs/research/bin/python
export DIFFUSERS_VERBOSITY=error PYTHONSAFEPATH=1 CUDA_VISIBLE_DEVICES=0 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false HF_ENABLE_PARALLEL_LOADING=false HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
phase=${1:?stage required}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
rec="$r/provenance/$phase-$stamp"
mkdir "$rec"
exec >>"$rec/run.log" 2>&1
trap 'rc=$?; date -u --iso-8601=seconds > "$rec/end"; echo "$rc" > "$rec/exit"; exit "$rc"' EXIT
date -u --iso-8601=seconds > "$rec/start"
echo "$$" > "$rec/pid"
tmux display-message -p -t "$TMUX_PANE" '#S' > "$rec/tmux"
nvidia-smi > "$rec/gpu_before"
cp scripts/acete_tuning_{render,measure}.py "$rec/"
cp "$r"/{prepare.py,PROTOCOL.md,choose_candidates.py,stages.sh} "$rec/"
sha256sum -c "$r/provenance/preregistration.sha256"
generate() {
    local cases=$1 configs=$2 out=$3
    local resume=()
    if [[ -f "$r/$out/run_metadata.json" ]]; then resume=(--resume); fi
    "$py" scripts/acete_tuning_render.py --device cuda --cases "$r/$cases" --configs "$r/$configs" --out "$r/$out" "${resume[@]}" > "$rec/$out.log" 2>&1
}
evaluate() {
    local cases=$1 configs=$2 renders=$3 evaldir=$4 draws=$5
    shift 5
    "$py" scripts/acete_tuning_measure.py --cases "$r/$cases" --configs "$r/$configs" --renders "$r/$renders" --out "$r/$evaldir" --clip-device cuda --allow-gpu --bootstrap-draws "$draws" "$@" > "$rec/$evaldir.log" 2>&1
}
set -x
case "$phase" in
 smoke)
    generate smoke_cases.json smoke_configs.json smoke
    "$py" "$r/verify_smoke.py"
    evaluate smoke_cases.json smoke_configs.json smoke smoke_eval 200
    ;;
 dev)
    generate dev_cases.json dev_configs.json dev
    evaluate dev_cases.json dev_configs.json dev dev_eval 1000
    "$py" "$r/choose_candidates.py"
    ;;
 confirm)
    sha256sum -c "$r/provenance/finalists.sha256"
    sha256sum -c "$r/provenance/frozen_selection.sha256"
    sha256sum -c "$r/provenance/executable_freeze.sha256"
    generate smoke_cases.json smoke_configs.json final_smoke
    "$py" "$r/verify_smoke.py" final_smoke
    generate holdout_cases.json finalists_evaluate.json holdout
    evaluate holdout_cases.json finalists_evaluate.json holdout holdout_eval 10000
    generate i2p_cases.json finalists_render.json i2p
    evaluate i2p_cases.json finalists_evaluate.json i2p i2p_eval 10000 --reference-run "$ref"
    ;;
 *) exit 2 ;;
esac
