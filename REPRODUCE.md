# Rerun the EEG experiments

Run these commands from the repository root. Training and ZUNA inference require a CUDA GPU.

## Set up and prepare the data

Obtain the BCI IV 2a recordings and evaluation labels under the [competition terms](https://www.bbci.de/competition/iv/#download). PhysioNet EEGMMI comes from [version 1.0.0](https://doi.org/10.13026/C28G6P).

```sh
conda env create -f environment.yml
conda activate pnp-eeg-training
export PYTHONPATH=src:scripts
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
./scripts/fetch_third_party.sh --include-optional
python -m pnp.cli download-data --dataset bci_iv_2a physionet_eegmmi
python -m pnp.cli preprocess-data --dataset bci_iv_2a
python -m pnp.cli preprocess-data --dataset physionet_eegmmi --resample-hz 128

for dataset in bci physionet; do
  python scripts/benchmark.py --stage "prepare-$dataset"
  python scripts/benchmark.py --stage "baseline-$dataset"
done
```

[BCI trial roles and artifact flags](protocol/trials.csv) preserve the original split. The benchmark fixes channel masks, holds out BCI participants as specified by the analysis, and uses a fixed 30-participant PhysioNet test set. BCI masks hide 3 or 6 channels and PhysioNet masks hide 8 or 16. Selection criteria are evaluated on the held-out participant.

## Train the reconstruction models

```sh
export PNP_PHASE1A_BUDGET=locked
source scripts/budget_env.sh
export CUDA_VISIBLE_DEVICES=0

for model in ddpm_hdc mcfm_hdc saits; do
  for seed in 20260512 20260522 20260601; do
    for mask in point_mask channel_mask; do
      python scripts/benchmark.py --stage run-bci-full \
        --model "$model" --seed "$seed" --training-contract "$mask"
    done
    for subject in {1..9}; do
      python scripts/benchmark.py --stage run-bci-loso \
        --model "$model" --seed "$seed" --heldout-subject "$subject"
    done
    python scripts/benchmark.py --stage run-physionet --model "$model" --seed "$seed"
  done
done
```

The [checkpoint release](https://github.com/jiwoonl/eeg-reconstruction-benchmark/releases/tag/v1.0.0) contains the 108 trained weights, fit histories, and provenance. Download `checkpoints.zip` and `checkpoints.sha256`, then verify with `sha256sum -c checkpoints.sha256` before extraction. Within the archive, `model_runs/<dataset>/<scope>/<run>/checkpoint.pt` corresponds to `outputs/pnp_channel_benchmark/runs/<dataset>/<scope>/<run>/checkpoint.pt`. The fixed-mask and selection drivers load weights from this layout. Preserve benchmark files generated locally when reusing archived weights. The benchmark's training commands generate restored trial arrays, metrics, and completion markers used by subsequent stages.

## Run ZUNA and score the results

Install the pinned ZUNA checkout in its own environment. The fetch script applies the observed-only adaptation, which masks hidden samples before filtering and estimates their scale from observed channels. The upstream model download is pinned and verified using the [recorded inference provenance](data/zuna_runs.json).

```sh
python -m venv external/ZUNA/.venv
external/ZUNA/.venv/bin/python -m pip install -e external/ZUNA
python scripts/check_zuna_observed.py --gpu 0

while read -r dataset seed mode; do
  for stage in prepare run collect; do
    python scripts/zuna.py --stage "$stage" --dataset "$dataset" --seed "$seed" \
      --position-mode "$mode" --gpu-device 0 \
      --prepared-dir "outputs/zuna/$dataset/$mode/prepared" \
      --work-dir "outputs/zuna/$dataset/$mode/seed_$seed"
  done
done <<'RUNS'
bci 333 released
bci 444 released
bci 555 released
bci 333 isotropic_fit
physionet 333 released
RUNS

python scripts/benchmark.py --stage stats --zuna-seeds 333,444,555
python scripts/zuna_stats.py
python scripts/decode.py --mode full

for stage in audit run-all statistics; do
  python scripts/select_bci.py --stage "$stage"
done
for stage in audit clean run-all statistics; do
  python scripts/select_physionet.py --stage "$stage"
done

python scripts/selection_diagnostics.py --output outputs/selection_diagnostics

python scripts/fixed_masks.py --stage prepare
python scripts/fixed_masks.py --stage baseline
./scripts/run_fixed_masks.sh
python scripts/fbcsp.py
python scripts/build_data.py
```

Experiment outputs are written under `outputs/`. The frozen results are in `data/source_data/`.
