"""Evaluate the four validation-selected models on the prescribed test session."""

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess

from omegaconf import OmegaConf

from run_data_efficiency import saved_overrides, saved_result
from run_recurrent_sweep import REPO, run_training


@dataclass(frozen=True)
class Selection:
    name: str
    label: str
    run: str
    checkpoint: str


SELECTIONS = (
    Selection(
        "tds", "TDS", "logs/tds-baseline-40", "epoch=39-step=4800.ckpt"
    ),
    Selection(
        "cnn-bigru",
        "CNN-BiGRU",
        "logs/gru-factorial/gru-l2-hop64-lr1e-03-bidirectional-h128-conv5",
        "epoch=38-step=4680.ckpt",
    ),
    Selection(
        "bilstm",
        "Bidirectional LSTM",
        "logs/recurrent-sweep/lstm-l1-hop64-lr1e-03",
        "epoch=39-step=4800.ckpt",
    ),
    Selection(
        "birnn",
        "Bidirectional tanh RNN",
        "logs/recurrent-sweep/rnn-l2-hop64-lr1e-03",
        "epoch=39-step=4800.ckpt",
    ),
)


def record_results(path: Path, rows: list[dict]) -> None:
    temporary_path = path.with_suffix(".csv.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def main() -> None:
    root = REPO / "logs/final-evaluation"
    root.mkdir(parents=True, exist_ok=True)
    split = OmegaConf.load(REPO / "config/user/single_user.yaml").dataset
    test_session, = [session.session for session in split.test]
    frozen = []
    for selection in SELECTIONS:
        run = REPO / selection.run
        config = OmegaConf.load(run / "hydra_configs/config.yaml")
        result = saved_result(run)
        checkpoint = run / "checkpoints" / selection.checkpoint
        if (
            result["test_metrics"]
            or Path(result["best_checkpoint"]).name != checkpoint.name
            or any(config.dataset[key] != split[key] for key in ("train", "val", "test"))
        ):
            raise ValueError(f"Invalid validation selection in {run}")
        frozen.append(
            {
                "run_name": selection.name,
                "model": selection.label,
                "training_run": selection.run,
                "hop_samples": config.logspec.hop_length,
                "validation_cer_percent": result["val_metrics"][0]["val/CER"],
                "checkpoint": checkpoint.relative_to(REPO).as_posix(),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "test_session": test_session,
            }
        )

    manifest_path = root / "frozen_selections.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != frozen:
        raise ValueError("The selected checkpoints differ from the saved evaluation manifest")
    manifest_path.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")

    rows = []
    failures = []
    for record in frozen:
        checkpoint = REPO / record["checkpoint"]
        overrides = [
            arg for arg in saved_overrides(REPO / record["training_run"])
            if not arg.startswith(("+trainer.limit_test_batches=", "decoder="))
        ]
        overrides.extend(["train=False", "decoder=ctc_greedy", "+trainer.limit_test_batches=1.0"])
        run_name = record["run_name"]
        run_dir = root / run_name
        try:
            result = run_training(run_dir, [*overrides, f'checkpoint="{checkpoint.as_posix()}"'])
        except subprocess.CalledProcessError:
            failures.append(run_name)
            print(f"{run_name} failed. See {run_dir / 'console.log'}", flush=True)
            continue

        val = result["val_metrics"][0]["val/CER"]
        metrics, = result["test_metrics"]
        cer = metrics["test/CER"]
        if not math.isclose(val, record["validation_cer_percent"], abs_tol=1e-4) or not math.isfinite(cer):
            raise ValueError(f"Unexpected validation or test result in {run_dir}")

        relative_run_dir = run_dir.relative_to(REPO).as_posix()
        command = shlex.join([
            "env", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1", "python", "-m", "emg2qwerty.train",
            *overrides, f'checkpoint="{record["checkpoint"]}"',
            f"hydra.run.dir={relative_run_dir}", "hydra.job.chdir=false",
        ])
        rows.append({
            **record,
            "test_cer_percent": cer,
            "trainable_parameters": result["trainable_parameters"],
            "run_dir": relative_run_dir,
            "evaluation_command": command,
        })
        record_results(root / "results.csv", rows)
        print(f"{record['model']}: validation CER {val:.4f}%, test CER {cer:.4f}%", flush=True)

    if failures:
        raise SystemExit(f"Incomplete evaluations: {', '.join(failures)}")


if __name__ == "__main__":
    main()
