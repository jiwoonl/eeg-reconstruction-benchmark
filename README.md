# EEG Reconstruction Benchmark

## Key results

Held-out prediction-change rate for selection by waveform MAE minus selection by prediction-change rate. Values are in percentage points.

| Dataset | Missing channels | Difference (95% CI) |
| --- | ---: | ---: |
| BCI IV 2a | 3 | +7.9 [3.0, 13.1] |
| BCI IV 2a | 6 | +7.0 [2.7, 11.1] |
| PhysioNet | 8 | +7.4 [2.4, 12.0] |
| PhysioNet | 16 | −6.9 [−12.1, −2.1] |

[Source CSV](data/source_data/table2_method_selection_summary.csv)

## Run the benchmark

[Experiment commands](REPRODUCE.md) · [Checkpoints](https://github.com/jiwoonl/eeg-reconstruction-benchmark/releases/tag/v1.0.0) · [License and data terms](NOTICE.md)
