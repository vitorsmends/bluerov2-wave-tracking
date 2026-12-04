# BlueROV2 wave-disturbance experiments

## Inputs

- `model/` contains the frozen PPO checkpoint and its matching observation
  normalizer. The simulator source and vehicle configurations are included.
- `inputs/benchmark.yaml` defines the 36 paired controller runs over W1–W3.
  `inputs/wave-seeds.yaml` defines the 60 frozen-PPO episodes in W2.
- `inputs/scale_*.yaml` define the exploratory W1 runs at 1×, 2× and 4×.
  Files ending in `-baselines.yaml` run NMPC, PID and SMC. The other scale
  files run the frozen PPO.
- `inputs/training.yaml` specifies the original curriculum.
  `inputs/wave-model.json` records the inputs used for the wave illustrations.

Clone the repository with Git LFS installed.

```sh
git lfs install
git clone https://github.com/vitorsmends/bluerov2-wave-tracking.git
cd bluerov2-wave-tracking
git lfs pull
```

Run these commands from the repository directory. Install dependencies first with
`python -m pip install '.[control]'`, or use `uv sync --locked --extra control`
and prefix the commands with `uv run`.

```sh
python -m bluerov2_gym.workflows.cli evaluate --config inputs/benchmark.yaml --output reruns/benchmark
python -m bluerov2_gym.workflows.cli evaluate --config inputs/wave-seeds.yaml --output reruns/wave-seeds
```

To rerun any exploratory case, select its input YAML and use a new output
directory. To retrain, use `python -m bluerov2_gym.workflows.cli train --config
inputs/training.yaml --output reruns/training`. Evaluation uses the supplied
checkpoint directly. Training and process CPU timings can vary with the
software environment and hardware.

## Outputs

- `outputs/benchmark/records/` contains the 36 original time series, one
  file per controller, wave case and path, with 4,000 samples per run.
- `outputs/wave-seeds/records/` contains one file per path, with the 20 W2
  episodes distinguished by `seed` and `repetition_id`.
- `outputs/scale-study/` contains the 36 exploratory W1 time series and their
  aggregate metrics. The other `outputs/*/tables/` directories contain the
  derived article tables, training diagnostics and wave time series or
  components. `outputs/wave-model/spatial_field.npz` holds the wave-field grid.
- New evaluations write CSV time series under `reruns/<run>/data/`. Retraining
  writes checkpoints and diagnostics under `reruns/training/`.

Each converted CSV is stored as a compressed NumPy NPZ with one array per
column. Load with `allow_pickle=False`. Numeric columns use int64 or float64.
Text and mixed columns use Unicode. Tables with repeated CSV headings use
numbered column keys and retain the original headings in `__csv_header__`.

```python
import numpy as np

with np.load("outputs/benchmark/records/walker_w1/ppo_circle.npz",
             allow_pickle=False) as run:
    time_s = run["time"]
    position_error_m = run["tracking_error_m"]
```

`provenance.json` records the source data and output hashes. The packaged
simulator is a source snapshot. The archived experiment records are the
reference for the published values.
