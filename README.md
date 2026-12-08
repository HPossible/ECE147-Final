# Reproducing the ECE 147 final project

Andy Peng · UCLA ECE C147A/C247A · Fall 2026

This package contains the course starter, the added recurrent encoders,
the 27 training configurations from the report, and the weights used for
the four held-out evaluations. The starter code is from
[Calvin-Pang/emg2qwerty](https://github.com/Calvin-Pang/emg2qwerty), derived
from Meta's [emg2qwerty](https://github.com/facebookresearch/emg2qwerty).
See the included LICENSE.

## Data and environment

Clone this repository and open a shell at its root. Use Linux or WSL and Python 3.10.
Place the 18 subject 89335547 HDF5 files from the
[course handout download](https://ucla.box.com/s/3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg)
directly in a `data/` directory beside this README. The supplied
`config/user/single_user.yaml` defines the official split. If the files
already live elsewhere, pass `--data-dir /path/to/sessions` before the
runner's subcommand. All 18 files must be available because the data module
opens all splits during setup.

The reported environment used Python 3.10, PyTorch 2.7.1 with CUDA 12.8,
and one NVIDIA GPU. Use a compatible NVIDIA driver. The commands below
use pip 24.0 with the older Lightning release. Building the KenLM dependency
from source requires a C++ compiler, available on Ubuntu with
`sudo apt-get install build-essential`. The commands use CMake 3.31.10
for compatibility with the older KenLM source.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install "pip==24.0" "setuptools==69.5.1" wheel
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install "cmake==3.31.10"
python -m pip install --no-build-isolation "kenlm==0.2.0"
python -m pip install -r requirements-reproduce.txt
```

The experiments use greedy CTC. The starter decoder module imports KenLM
even for greedy decoding. For a CPU-only evaluation, use the PyTorch
`/whl/cpu` index in the install command and pass `--accelerator cpu`
before the runner subcommand.

## Rerun the held-out evaluation

```bash
python scripts/reproduce_paper.py list
python scripts/reproduce_paper.py evaluate
```

The evaluator uses the bundled weights and each model's original preprocessing.
Identifiers E1.1, E3.3, E3.6, and E5.7 are the four models evaluated on the
same held-out session. Individual IDs can be supplied to evaluate a subset.

| ID | Model | Validation CER | Test CER |
| --- | --- | ---: | ---: |
| E1.1 | TDS | 21.91% | 23.95% |
| E3.3 | bidirectional LSTM | 70.82% | 69.48% |
| E3.6 | bidirectional tanh RNN | 77.43% | 79.71% |
| E5.7 | CNN–BiGRU | 28.42% | 29.59% |

The evaluation checkpoints retain the original tensors and Lightning loader
metadata. Optimizer state was removed for the archive. The manifest records
checksums for both the original and packaged checkpoints. Each new evaluation
writes metrics and a console log to `reruns/evaluate/<ID>/`.

## Retrain a configuration

```bash
python scripts/reproduce_paper.py train E1.1 E3.3 E3.6 E5.7
python scripts/reproduce_paper.py evaluate --retrained
```

Run any experiment by its table ID, or use `train all` for all 27 reported
training runs. Each run uses the original saved Hydra overrides, including
the exact subset membership for E6.1 and E6.2. Training selects the checkpoint
with the lowest validation CER. The test loop is disabled during training.
Outputs go to `reruns/train/<ID>/`, and `evaluate --retrained` uses those
newly selected checkpoints. The full sweep takes substantially longer than
checkpoint evaluation, and retrained CER may differ across hardware.
Completed training runs are reused from that output directory. Use
`--output-dir /path/to/new/outputs` before the subcommand for a fresh rerun.

The report is in [paper/ece147_emg_writeup.pdf](paper/ece147_emg_writeup.pdf).
The `reference/` directory contains the run-to-paper mapping, saved metrics,
training subsets, and original package versions. The original sweep scripts
are included for inspection. Use `scripts/reproduce_paper.py` as the entry
point for the packaged layout.
