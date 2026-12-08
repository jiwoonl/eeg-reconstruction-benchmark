#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"


export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="src:scripts${PYTHONPATH:+:${PYTHONPATH}}"

OUTPUT="outputs/pnp_tnsre_fixed_session_masks_v1"
mkdir -p "${OUTPUT}/logs"

for model in ddpm_hdc mcfm_hdc saits; do
    for seed in 20260512 20260522 20260601; do
        label="${model}_seed_${seed}"
        printf '[%s] start %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${label}"
        python scripts/fixed_masks.py \
            --stage run \
            --model "${model}" \
            --seed "${seed}" \
            --device "${DEVICE:-cuda:0}" \
            >"${OUTPUT}/logs/${label}.log" 2>&1
        printf '[%s] complete %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${label}"
    done
done

python scripts/fixed_masks.py \
    --stage stats \
    >"${OUTPUT}/logs/statistics.log" 2>&1
