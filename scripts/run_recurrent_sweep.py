"""Train and select the recurrent models using only the course validation split."""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
CELLS = ("gru", "lstm", "rnn")
FIELDNAMES = (
    "round", "cell", "layers", "direction", "hidden_per_direction",
    "convolution_kernel_frames", "spectrogram_hop",
    "peak_learning_rate", "max_epochs", "seed", "specaugment",
    "trainable_parameters", "validation_cer_percent", "empty_prediction_fraction",
    "selected_for_cell", "checkpoint", "run_dir",
)


@dataclass(frozen=True)
class Trial:
    cell: str
    layers: int
    hop: int = 64
    learning_rate: float = 1e-3
    round: str = "cell_and_depth"
    hidden_size: int = 64
    bidirectional: bool = True
    temporal_kernel_size: int | None = None

    @property
    def direction(self) -> str:
        return "bidirectional" if self.bidirectional else "forward"

    @property
    def name(self) -> str:
        base = f"{self.cell}-l{self.layers}-hop{self.hop}-lr{self.learning_rate:.0e}"
        if self.bidirectional and self.hidden_size == 64 and self.temporal_kernel_size is None:
            return base
        return f"{base}-{self.direction}-h{self.hidden_size}-conv{self.temporal_kernel_size or 0}"


def run_training(run_dir: Path, overrides: list[str]) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file = run_dir / "results.json"
    if not result_file.exists():
        print(f"Starting {run_dir.name}", flush=True)
        command = [
            sys.executable, "-m", "emg2qwerty.train",
            *overrides,
            f"hydra.run.dir='{run_dir.as_posix()}'", "hydra.job.chdir=true",
        ]
        # Lightning 1.8 reloads its own locally generated checkpoints.
        env = {**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "PYTHONUNBUFFERED": "1"}
        with (run_dir / "console.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                check=True,
            )

    return json.loads(result_file.read_text(encoding="utf-8"))


def run_trial(trial: Trial, root: Path) -> dict:
    run_dir = root / trial.name
    result = run_training(
        run_dir,
        [
            "user=single_user", "model=recurrent_ctc",
            f"module.cell_type={trial.cell}", f"module.num_layers={trial.layers}",
            f"module.hidden_size={trial.hidden_size}",
            f"module.bidirectional={str(trial.bidirectional).lower()}",
            f"module.temporal_kernel_size={trial.temporal_kernel_size or 'null'}",
            f"logspec.hop_length={trial.hop}",
            f"optimizer.lr={trial.learning_rate}", "seed=1501",
            "specaug.n_time_masks=0", "specaug.n_freq_masks=0",
            "trainer.accelerator=gpu", "trainer.devices=1", "trainer.max_epochs=40",
            "+trainer.limit_test_batches=0", "+trainer.enable_progress_bar=false",
        ],
    )
    metrics = result["val_metrics"][0]
    cer = metrics["val/CER"]
    empty = metrics["val/empty_prediction_fraction"]
    checkpoint = run_dir / "checkpoints" / Path(result["best_checkpoint"]).name
    if (
        result["test_metrics"] or not checkpoint.is_file()
        or not math.isfinite(cer) or not 0 <= empty <= 1
    ):
        raise ValueError(f"Invalid validation result in {result_file}")
    return {
        "round": trial.round,
        "cell": trial.cell,
        "layers": trial.layers,
        "direction": trial.direction,
        "hidden_per_direction": trial.hidden_size,
        "convolution_kernel_frames": trial.temporal_kernel_size or 0,
        "spectrogram_hop": trial.hop,
        "peak_learning_rate": trial.learning_rate,
        "max_epochs": 40,
        "seed": 1501,
        "specaugment": "off",
        "trainable_parameters": result["trainable_parameters"],
        "validation_cer_percent": cer,
        "empty_prediction_fraction": empty,
        "checkpoint": checkpoint.relative_to(REPO).as_posix(),
        "run_dir": run_dir.relative_to(REPO).as_posix(),
    }


def record_results(root: Path, results: dict[Trial, dict], selected: set[Trial]) -> None:
    path = root / "results.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDNAMES)
        writer.writeheader()
        for trial, row in results.items():
            writer.writerow({**row, "selected_for_cell": trial in selected})
    temporary.replace(path)


def run_round(
    trials: list[Trial], root: Path, results: dict[Trial, dict], jobs: int
) -> None:
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        pending = {executor.submit(run_trial, trial, root): trial for trial in trials}
        for future in as_completed(pending):
            trial = pending[future]
            row = future.result()
            results[trial] = row
            record_results(root, results, set())
            print(
                f"Recorded {trial.name}: CER {row['validation_cer_percent']:.4f}%, "
                f"empty predictions {row['empty_prediction_fraction']:.2%}",
                flush=True,
            )


def best_by_cell(results: dict[Trial, dict]) -> list[Trial]:
    return [
        min(
            (trial for trial in results if trial.cell == cell),
            key=lambda trial: (
                results[trial]["validation_cer_percent"], trial.layers, -trial.hop,
                -trial.learning_rate,
            ),
        )
        for cell in CELLS
    ]


def run_gru_factorial(jobs: int) -> None:
    root = REPO / "logs" / "gru-factorial"
    root.mkdir(parents=True, exist_ok=True)
    control = Trial("gru", 2, round="gru_factorial")
    source = REPO / "logs" / "recurrent-sweep"
    if not (source / control.name / "results.json").is_file():
        raise FileNotFoundError(f"Missing the completed control run in {source / control.name}")
    control_row = run_trial(control, source)
    results = {control: {**control_row, "round": "reused_control"}}
    if not (root / "results.csv").exists():
        record_results(root, results, set())

    trials = [
        replace(
            control, bidirectional=bidirectional, hidden_size=width,
            temporal_kernel_size=kernel,
        )
        for bidirectional, width, kernel in product(
            (True, False), (64, 128), (None, 5)
        )
    ]
    trials.remove(control)
    run_round(trials, root, results, jobs)
    best = min(
        results,
        key=lambda trial: (
            results[trial]["validation_cer_percent"],
            results[trial]["trainable_parameters"],
        ),
    )
    record_results(root, results, {best})
    print(f"Selected {best.name}: {results[best]['validation_cer_percent']:.4f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--gru-factorial", action="store_true",
                        help="Run the direction, width and convolution GRU comparison.")
    args = parser.parse_args()
    if args.gru_factorial:
        run_gru_factorial(args.jobs)
        return
    root = REPO / "logs" / "recurrent-sweep"
    root.mkdir(parents=True, exist_ok=True)
    results: dict[Trial, dict] = {}
    run_round(
        [Trial(cell, layers) for layers in (1, 2) for cell in CELLS],
        root, results, args.jobs,
    )
    run_round(
        [replace(trial, hop=32, round="hop") for trial in best_by_cell(results)],
        root, results, args.jobs,
    )
    run_round(
        [replace(trial, learning_rate=5e-4, round="learning_rate")
         for trial in best_by_cell(results)],
        root, results, args.jobs,
    )
    selected = best_by_cell(results)
    record_results(root, results, set(selected))
    for trial in selected:
        print(f"Selected {trial.name}: {results[trial]['validation_cer_percent']:.4f}%")


if __name__ == "__main__":
    main()
