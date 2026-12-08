#!/usr/bin/env bash
# Source this file to load the study's training budget.

PNP_PHASE1A_BUDGET="${PNP_PHASE1A_BUDGET:-locked}"
case "$PNP_PHASE1A_BUDGET" in
  locked|lock) export PNP_PHASE1A_BUDGET ;;
  *)
    echo "Use PNP_PHASE1A_BUDGET=locked for the published runs." >&2
    return 2 2>/dev/null || exit 2
    ;;
esac

_pnp_set_default() {
  local name="$1"
  local value="$2"
  if [[ -z "${!name+x}" ]]; then
    export "$name=$value"
  fi
}

_pnp_set_default PNP_DDPM_EPOCHS 60
# Empty means "use all batches per epoch" in the Python adapter.
_pnp_set_default PNP_DDPM_MAX_BATCHES_PER_EPOCH ""
_pnp_set_default PNP_DDPM_STEPS 50
_pnp_set_default PNP_DDPM_CHANNELS 64
_pnp_set_default PNP_DDPM_BATCH_SIZE 8

_pnp_set_default PNP_MCFM_EPOCHS 60
# Empty means "use all batches per epoch" in the Python adapter.
_pnp_set_default PNP_MCFM_MAX_BATCHES_PER_EPOCH ""
_pnp_set_default PNP_MCFM_HIDDEN_DIM 64
_pnp_set_default PNP_MCFM_SAMPLING_STEPS 50
_pnp_set_default PNP_MCFM_BATCH_SIZE 8

_pnp_set_default PNP_SAITS_EPOCHS 60
_pnp_set_default PNP_SAITS_MAX_BATCHES_PER_EPOCH ""
_pnp_set_default PNP_SAITS_D_MODEL 64
_pnp_set_default PNP_SAITS_D_INNER 128
_pnp_set_default PNP_SAITS_N_HEADS 4
_pnp_set_default PNP_SAITS_N_GROUPS 2
_pnp_set_default PNP_SAITS_BATCH_SIZE 8
