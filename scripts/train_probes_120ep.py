#!/usr/bin/env python3
"""Train downstream 3-head probes for 120 epochs:
1. Compare-Base-131K-future (Real 131,072 clips Leonardo model: ddp_base_future_150_20261104)
2. Compare-Base-10K-spaced (9,900 spaced clips Leonardo model: ddp_spaced_iou020_base_future_250_20261110)
3. E0-Rand (Random Control)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "CMA_original")]

from emma_gpm import three_head_study, three_head_training
from emma_gpm.cloud_probe import state_digest
from emma_gpm.rdt.storage import atomic_json
from emma_gpm.three_head_model import ThreeHeadProbe, make_encoder

PROBES_DIR = ROOT / "results" / "local_probe_loki" / "three_head_probes"
DATASET_DIR = ROOT / "results" / "local_probe_loki" / "three_head_dataset"

SOURCE_131K = ROOT / "results" / "leonardo_checkpoints" / "ddp_base_future_150_20261104" / "training"
SOURCE_10K = ROOT / "results" / "leonardo_checkpoints" / "ddp_spaced_iou020_base_future_250_20261110" / "training"
SOURCE_RAND = ROOT / "results" / "local_probe_loki" / "videomae_small_7ch_source" / "encoder"

SEED = 20261109
NUM_EPOCHS = 120


def setup_environment():
    torch.set_num_threads(6)
    os.environ["OMP_NUM_THREADS"] = "6"
    os.environ["MKL_NUM_THREADS"] = "6"

    # Monkeypatch for CPU execution
    three_head_training._forward = (
        lambda model, inputs, cached: model(features=[f.float() for f in inputs.unbind(1)])
        if cached
        else model(inputs)
    )
    orig_loader = three_head_training._loader
    three_head_training._loader = lambda ds, bs, **kw: orig_loader(
        ds, bs, **{**kw, "workers": 0}
    )


def archive_previous_run(run_name: str, prev_tag: str):
    run_dir = PROBES_DIR / run_name
    archive_dir = PROBES_DIR / f"{run_name}-{prev_tag}"
    if run_dir.exists():
        if not archive_dir.exists():
            print(f"Archiving previous run {run_name} -> {archive_dir.name}...", flush=True)
            shutil.copytree(run_dir, archive_dir)
        print(f"Clearing {run_name} to start fresh {NUM_EPOCHS}-epoch run...", flush=True)
        shutil.rmtree(run_dir)


def train_experiment(exp_cfg: dict) -> dict:
    name = exp_cfg["name"]
    print(f"\n{'='*70}", flush=True)
    print(f"STARTING {NUM_EPOCHS}-EPOCH PROBING: {name}", flush=True)
    print(f"Encoder kind: {exp_cfg['kind']}, source: {exp_cfg['source']}", flush=True)
    print(f"{'='*70}", flush=True)

    t0 = time.monotonic()
    res = three_head_training.run_probe(exp_cfg, DATASET_DIR, PROBES_DIR)
    dt = time.monotonic() - t0

    cma_iou = res.get("test", {}).get("metrics", {}).get("cma", {}).get("iou", [None, None])[1]
    active_csi = res.get("test", {}).get("metrics", {}).get("rdt", {}).get("active_convection", {}).get("csi", [None, None])[1]

    print(f"\nCOMPLETED {name} in {dt:.1f}s ({dt/60:.1f} min)!", flush=True)
    print(f"  Best Validation Epoch: {res['best_epoch']}/{NUM_EPOCHS}", flush=True)
    print(f"  Test CMA Cloud IoU:    {cma_iou:.4f}" if cma_iou is not None else "  Test CMA Cloud IoU: N/A", flush=True)
    print(f"  Test Active Conv CSI:  {active_csi:.4f}" if active_csi is not None else "  Test Active Conv CSI: N/A", flush=True)

    return res


def update_plan_and_metrics(configs: list[dict]):
    plan_path = PROBES_DIR / "experiment_plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {"experiments": []}
    for cfg in configs:
        names = [e["name"] for e in plan["experiments"]]
        if cfg["name"] in names:
            idx = names.index(cfg["name"])
            plan["experiments"][idx] = cfg
        else:
            plan["experiments"].append(cfg)
    atomic_json(plan_path, plan)
    print(f"\nUpdated experiment_plan.json with {len(configs)} configs.", flush=True)

    print("\nUpdating suite metrics in test_class_metrics.csv...", flush=True)
    suite = three_head_study.load_suite(PROBES_DIR)
    df = three_head_study.metric_frame(suite)
    df.to_csv(PROBES_DIR / "test_class_metrics.csv", index=False)
    print(f"Saved test_class_metrics.csv ({len(df)} rows).", flush=True)


def update_and_execute_notebook():
    print("\nUpdating notebook study_seviri_cloud_mask_probe.ipynb with new model names...", flush=True)
    import nbformat
    from nbclient import NotebookClient

    nb_path = ROOT / "notebooks" / "study_seviri_cloud_mask_probe.ipynb"
    nb = nbformat.read(nb_path, as_version=4)

    # Ensure Cell 20 FROZEN_NAMES includes both Leonardo models
    cell_20_code = """FROZEN_NAMES = ["E0-Rand", "E0-RGB", "E1-Single-cma", "E1-Single-ct", "E1-Single-rdt", "E1-Joint3", "Compare-Base-131K-future", "Compare-Base-10K-spaced"]
show_three(three.learning_figure(THREE_SUITE, names=FROZEN_NAMES), "frozen_validation_losses.png")
show_three(three.comparison_figure(THREE_SUITE, FROZEN_NAMES, "Frozen-encoder class agreement"), "frozen_class_iou.png")
show_three(three.comparison_figure(THREE_SUITE, FROZEN_NAMES, "Frozen-encoder class F1", metric="f1"), "frozen_class_f1.png")
show_three(three.active_convection_figure(THREE_SUITE, FROZEN_NAMES), "frozen_active_convection_csi.png")
show_three(three.brier_figure(THREE_SUITE, FROZEN_NAMES), "frozen_rdt_brier.png")
current_result_summary = three.result_summary_text(THREE_SUITE)
if current_result_summary:
    display(Markdown(current_result_summary))"""

    nb.cells[20].source = cell_20_code

    print("Executing notebook...", flush=True)
    client = NotebookClient(nb, timeout=1200, kernel_name="python3")
    t0 = time.monotonic()
    client.execute()
    nbformat.write(nb, nb_path)
    print(f"Notebook executed and saved successfully in {time.monotonic() - t0:.1f}s!", flush=True)


def main():
    setup_environment()

    # 1. Config: Real 131k clip Leonardo model
    cfg_131k = {
        "name": "Compare-Base-131K-future",
        "source": str(SOURCE_131K),
        "heads": ["cma", "ct", "rdt"],
        "epochs": NUM_EPOCHS,
        "batch_size": 6,
        "encoder_mode": "frozen",
        "kind": "pretrained",
        "head_lr": 0.003,
        "encoder_lr": 1e-5,
        "device": "cpu",
        "precision": "fp32",
        "seed": SEED,
        "workers": 0,
        "nesting_weight": 0.1,
        "ablations": False,
    }

    # 2. Config: 10k spaced clip Leonardo model
    cfg_10k = {
        "name": "Compare-Base-10K-spaced",
        "source": str(SOURCE_10K),
        "heads": ["cma", "ct", "rdt"],
        "epochs": NUM_EPOCHS,
        "batch_size": 6,
        "encoder_mode": "frozen",
        "kind": "pretrained",
        "head_lr": 0.003,
        "encoder_lr": 1e-5,
        "device": "cpu",
        "precision": "fp32",
        "seed": SEED,
        "workers": 0,
        "nesting_weight": 0.1,
        "ablations": False,
    }

    # 3. Config: Random control
    cfg_rand = {
        "name": "E0-Rand",
        "source": str(SOURCE_RAND),
        "heads": ["cma", "ct", "rdt"],
        "epochs": NUM_EPOCHS,
        "batch_size": 6,
        "encoder_mode": "frozen",
        "kind": "random",
        "head_lr": 0.003,
        "encoder_lr": 1e-5,
        "device": "cpu",
        "precision": "fp32",
        "seed": SEED,
        "workers": 0,
        "nesting_weight": 0.1,
        "ablations": False,
    }

    # Archive previous 60-epoch runs
    archive_previous_run("Compare-Base-131K-future", "60ep")
    archive_previous_run("Compare-Base-10K-spaced", "60ep")
    archive_previous_run("E0-Rand", "60ep")

    # Train sequentially
    train_experiment(cfg_131k)
    train_experiment(cfg_10k)
    train_experiment(cfg_rand)

    # Update metadata, metrics, and notebook
    update_plan_and_metrics([cfg_131k, cfg_10k, cfg_rand])
    update_and_execute_notebook()

    print(f"\nALL {NUM_EPOCHS}-EPOCH PROBE TRAININGS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
