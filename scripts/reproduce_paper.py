"""Train a paper experiment or evaluate one of its selected checkpoints."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"


def run(experiment, args, output_root):
    identifier = experiment["id"]
    overrides = [
        item for item in experiment["overrides"]
        if not item.startswith(("trainer.accelerator=", "+trainer.limit_test_batches="))
    ]
    log_name = args.command
    if args.command == "evaluate":
        if args.retrained:
            log_name = "evaluate-retrained"
            training_dir = output_root / "train" / identifier
            finished = json.loads((training_dir / "results.json").read_text(encoding="utf-8"))
            checkpoint = training_dir / "checkpoints" / Path(finished["best_checkpoint"]).name
        else:
            checkpoint = ROOT / experiment["evaluation_checkpoint"]
            if sha256(checkpoint.read_bytes()).hexdigest() != experiment["evaluation_sha256"]:
                raise ValueError(f"Checkpoint integrity check failed for {checkpoint}")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        overrides += ["train=False", f"checkpoint={json.dumps(checkpoint.as_posix())}"]

    run_dir = output_root / log_name / identifier
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.json"
    if args.command == "train" and results_path.is_file():
        print(f"{identifier} already completed in {run_dir}.", flush=True)
        return

    test_batches = "1.0" if args.command == "evaluate" else "0"
    command = [
        sys.executable, "-m", "emg2qwerty.train", *overrides,
        f"trainer.accelerator={args.accelerator}",
        f"+trainer.limit_test_batches={test_batches}",
        f"dataset.root={json.dumps(args.data_dir.resolve().as_posix())}",
        f"hydra.run.dir={json.dumps(run_dir.as_posix())}",
        "hydra.job.chdir=true",
    ]
    # Lightning 1.8 checkpoints include OmegaConf metadata and are full pickles.
    env = {**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "PYTHONUNBUFFERED": "1"}
    console_path = run_dir / "console.log"
    print(f"{args.command.capitalize()} {identifier}. Log: {console_path}", flush=True)
    with console_path.open("a", encoding="utf-8") as console:
        subprocess.run(command, cwd=ROOT, env=env, stdout=console, stderr=subprocess.STDOUT,
                       check=True)
    result = json.loads(results_path.read_text(encoding="utf-8"))
    val, = result["val_metrics"]
    message = f"{identifier} validation CER {val['val/CER']:.4f}%"
    if args.command == "evaluate":
        test, = result["test_metrics"]
        message += f", test CER {test['test/CER']:.4f}%"
    print(message, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reruns")
    parser.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("list", help="Show experiment IDs and reference CER.")
    training = actions.add_parser("train", help="Train paper configurations from scratch.")
    training.add_argument("ids", nargs="+", help="Experiment IDs or all.")
    evaluation = actions.add_parser("evaluate", help="Evaluate the four paper test models.")
    evaluation.add_argument("ids", nargs="*", help="Omit IDs to evaluate all four.")
    evaluation.add_argument("--retrained", action="store_true",
                            help="Use new validation-selected checkpoints from train.")
    args = parser.parse_args()

    manifest = json.loads((REFERENCE / "experiments.json").read_text(encoding="utf-8"))
    experiments = {row["id"]: row for row in manifest["experiments"]}
    selected = {key for key, row in experiments.items() if "evaluation_checkpoint" in row}
    if args.command == "list":
        for identifier, row in experiments.items():
            test = f" | test {row['test_cer_percent']:.2f}%" if identifier in selected else ""
            print(f"{identifier} | {row['label']} | val {row['validation_cer_percent']:.2f}%{test}")
        return

    ids = args.ids
    if args.command == "train" and ids == ["all"]:
        ids = list(experiments)
    if args.command == "evaluate" and not ids:
        ids = [key for key in experiments if key in selected]
    allowed = selected if args.command == "evaluate" else experiments.keys()
    if unknown := set(ids) - allowed:
        parser.error(f"Unsupported experiment ID(s): {', '.join(sorted(unknown))}")
    missing = [name for name in manifest["data_files"] if not (args.data_dir / name).is_file()]
    if missing:
        parser.error(f"{len(missing)} HDF5 files missing from {args.data_dir}. "
                     f"First missing file: {missing[0]}. See README.md for the course download.")

    for identifier in dict.fromkeys(ids):
        try:
            run(experiments[identifier], args, args.output_dir.resolve())
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"{identifier}: {error}\n")


if __name__ == "__main__":
    main()
