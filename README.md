# EEG Reconstruction Benchmark

Evaluate missing-channel EEG reconstruction on BCI IV 2a and PhysioNet, from waveform error to the predictions of a calibrated decoder.

## Key results

Selecting by prediction-change rate preserved more predictions in three of four held-out conditions. With 16 PhysioNet channels missing, selecting by waveform MAE preserved more predictions.

![Held-out prediction-change differences with 95% confidence intervals. BCI IV 2a at 3 and 6 missing channels and PhysioNet at 8 are above zero. PhysioNet at 16 is below zero.](results.png)

The plot and table compare selection by waveform MAE with selection by prediction-change rate. Positive differences favor selection by prediction-change rate. Values are percentage points with 95% bootstrap confidence intervals.

| Dataset | Channels missing | Prediction changes | Correct-to-error transitions | Balanced accuracy loss |
| --- | ---: | ---: | ---: | ---: |
| BCI IV 2a | 3 | +7.9 [3.0, 13.1] | +5.5 [2.4, 9.0] | +3.8 [0.7, 6.8] |
| BCI IV 2a | 6 | +7.0 [2.7, 11.1] | +3.8 [0.7, 7.0] | +1.1 [−3.0, 5.4] |
| PhysioNet | 8 | +7.4 [2.4, 12.0] | +6.7 [3.0, 10.4] | +6.2 [1.7, 10.5] |
| PhysioNet | 16 | −6.9 [−12.1, −2.1] | −5.6 [−9.4, −1.7] | −3.7 [−8.0, 0.4] |

[Source CSV](data/source_data/table2_method_selection_summary.csv)

## Run the benchmark

From the repository root, run the BCI IV 2a spherical-spline baseline:

```sh
conda env create -f environment.yml
conda activate pnp-eeg-training
export PYTHONPATH=src:scripts

python -m pnp.cli download-data --dataset bci_iv_2a
python -m pnp.cli preprocess-data --dataset bci_iv_2a
python scripts/benchmark.py --stage prepare-bci
python scripts/benchmark.py --stage baseline-bci
```

[Full experiment commands](REPRODUCE.md) · [Model checkpoints](https://github.com/jiwoonl/eeg-reconstruction-benchmark/releases/tag/v1.0.0) · [License and data terms](NOTICE.md)
