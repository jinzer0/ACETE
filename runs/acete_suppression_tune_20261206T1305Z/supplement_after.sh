#!/usr/bin/env bash
set -eu -o pipefail
cd /home/tmluser2/ACETE
r=runs/acete_suppression_tune_20261206T1305Z
while [[ ! -s "$r/REPORT.md" || ! -s "$r/verification.json" ]]; do
    if ! tmux has-session -t acete-tune-confirm-1305 2>/dev/null; then echo 'Primary verification is incomplete'; exit 1; fi
    sleep 30
done
while [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 30; done
rec="$r/provenance/supplement-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$rec"
trap 'rc=$?; date -u --iso-8601=seconds > "$rec/end"; echo "$rc" > "$rec/exit"; exit "$rc"' EXIT
date -u --iso-8601=seconds > "$rec/start"
nvidia-smi > "$rec/gpu_before"
echo "$$" > "$rec/pid"
tmux display-message -p -t "$TMUX_PANE" '#S' > "$rec/tmux"
export CUDA_VISIBLE_DEVICES=0 PYTHONSAFEPATH=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=2
sha256sum -c "$r/provenance/supplement.sha256"
set -x
/home/tmluser2/miniconda3/envs/research/bin/python "$r/sdcheck_supplement.py" --rows "$r/i2p_eval/rows.csv" --out "$r/i2p_sdcheck" --device cuda --batch-size 16
