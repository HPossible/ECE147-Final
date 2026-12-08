"""Run the nested training-session comparison and repeat TDS training."""

import argparse
from ast import literal_eval
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from random import Random
import re

import h5py
from omegaconf import OmegaConf

from run_recurrent_sweep import REPO, run_training


GRU_FULL = REPO / "logs/gru-factorial/gru-l2-hop64-lr1e-03-bidirectional-h128-conv5"
TDS_ORIGINAL = REPO / "logs/tds-baseline-40"
SUBSET_SEED = 1501
SAMPLING_RATE = 2000


def training_subset_override(sessions: list[dict]) -> str:
    values = [
        f"{{user:{row['user']},session:{json.dumps(row['session'])}}}"
        for row in sessions
    ]
    return "dataset.train=[" + ",".join(values) + "]"


def saved_overrides(run: Path) -> list[str]:
    return list(OmegaConf.load(run / "hydra_configs/overrides.yaml"))


def saved_result(run: Path) -> dict:
    metrics = run / "results.json"
    if metrics.is_file():
        return json.loads(metrics.read_text(encoding="utf-8"))
    console = (run / "console.log").read_text(encoding="utf-8")
    return literal_eval("{'val_metrics':" + console.rsplit("'val_metrics':", 1)[1])


def summarize(
    run: Path, model: str, seed: int, sessions: list[dict], assigned, result: dict
) -> dict:
    saved_config = OmegaConf.load(run / "hydra_configs/config.yaml")
    assert saved_config.seed == seed and saved_config.trainer.max_epochs == 40
    assert saved_config.dataset.train == OmegaConf.create(sessions)
    assert all(saved_config.dataset[key] == assigned[key] for key in ("val", "test"))
    assert saved_config.trainer.limit_test_batches == 0 and result["test_metrics"] == []

    samples = 0
    for session in sessions:
        path = REPO / "data" / (session["session"] + ".hdf5")
        with h5py.File(path) as handle:
            samples += len(handle["emg2qwerty/timeseries"])

    console = (run / "console.log").read_text(encoding="utf-8")
    final_steps = re.findall(r"^Epoch 39, global step (\d+)", console, re.M)
    checkpoint = run / "checkpoints" / Path(result["best_checkpoint"]).name
    assert final_steps and checkpoint.is_file()
    return {
        "model": model,
        "training_sessions": len(sessions),
        "recorded_training_minutes": samples / (60 * SAMPLING_RATE),
        "training_seed": seed,
        "optimizer_steps": int(final_steps[-1]),
        "best_validation_cer_percent": result["val_metrics"][0]["val/CER"],
        "checkpoint": checkpoint.relative_to(REPO).as_posix(),
        "run_dir": run.relative_to(REPO).as_posix(),
    }


def record_results(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(
            rows,
            key=lambda row: (row["model"], row["training_sessions"], row["training_seed"]),
        ))
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    root = REPO / "logs/data-efficiency-and-tds"
    root.mkdir(parents=True, exist_ok=True)

    assigned = OmegaConf.load(REPO / "config/user/single_user.yaml").dataset
    full = OmegaConf.to_container(assigned.train, resolve=True)
    order = list(range(len(full)))
    Random(SUBSET_SEED).shuffle(order)
    subsets = {
        count: [full[index] for index in sorted(order[:count])]
        for count in (4, 8)
    }
    (root / "training_subsets.json").write_text(
        json.dumps({"subset_seed": SUBSET_SEED, "subsets": {**subsets, 16: full}}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    rows = [
        summarize(GRU_FULL, "CNN-BiGRU", 1501, full, assigned, saved_result(GRU_FULL)),
        summarize(TDS_ORIGINAL, "TDS", 1501, full, assigned, saved_result(TDS_ORIGINAL)),
    ]
    record_results(root / "results.csv", rows)

    gru_overrides = saved_overrides(GRU_FULL)
    tds_overrides = [
        override for override in saved_overrides(TDS_ORIGINAL)
        if not override.startswith("seed=")
    ]
    specs = [
        (root / f"gru-{count}-sessions", "CNN-BiGRU", 1501, sessions,
         [*gru_overrides, training_subset_override(sessions)])
        for count, sessions in subsets.items()
    ]
    specs.append((root / "tds-16-sessions-seed1502", "TDS", 1502, full,
                  [*tds_overrides, "seed=1502"]))

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        pending = {
            executor.submit(run_training, run, overrides): (run, model, seed, sessions)
            for run, model, seed, sessions, overrides in specs
        }
        for future in as_completed(pending):
            run, model, seed, sessions = pending[future]
            row = summarize(run, model, seed, sessions, assigned, future.result())
            rows.append(row)
            record_results(root / "results.csv", rows)
            print(f"{run.name}: {row['best_validation_cer_percent']:.4f}% validation CER",
                  flush=True)


if __name__ == "__main__":
    main()
