#!/usr/bin/env bash
set -eu -o pipefail
cd /home/tmluser2/ACETE
r=runs/acete_suppression_tune_20261206T1305Z
d="$r/provenance/dev-20261206T131110Z"
while [[ ! -f "$d/exit" ]]; do
    if ! tmux has-session -t acete-tune-dev-1305 2>/dev/null; then echo 'Development stopped before writing its exit receipt'; exit 1; fi
    sleep 30
done
[[ "$(cat "$d/exit")" == 0 && -f "$r/selection.json" ]]
sha256sum "$r"/{selection.json,finalists_render.json,finalists_evaluate.json,standalone_config.json,combined_config.json,holdout_cases.json,i2p_cases.json,choose_candidates.py} > "$r/provenance/finalists.sha256"
while [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 30; done
bash "$r/stages.sh" confirm
/home/tmluser2/miniconda3/envs/research/bin/python "$r/final_report.py"
