#!/usr/bin/env python3
"""Run downstream 3-head probing with the downloaded Leonardo VideoMAE-Base checkpoint."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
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
LEONARDO_DIR = ROOT / "results" / "leonardo_checkpoints" / "ddp_spaced_iou020_base_future_250_20261110" / "training"
SEED = 20261109


def precompute_cache(source: str, kind: str, dataset: Path, manifest: dict, output_root: Path) -> str:
    encoder, _ = make_encoder(source, kind)
    model = ThreeHeadProbe(encoder, ("cma", "ct", "rdt"), encoder_mode="frozen")
    digest = state_digest(model.encoder)
    identity = {
        "encoder_sha256": digest,
        "statistics": manifest["statistics"],
        "manifest_sha256": hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest(),
        "frames": 16,
        "levels": [3, 6, 9, 12],
        "dtype": "float16",
        "precision": "fp32",
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    folder = output_root / "feature_cache" / key
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        print(f"      Feature cache already exists: {key}", flush=True)
        return key

    shape = (len(manifest["samples"]), 4, model.encoder.config.hidden_size, 8, 14, 14)
    print(f"      Extracting 3-head features ({kind}, hidden={model.encoder.config.hidden_size}) in fp32 CPU -> {key}...", flush=True)
    arr = np.empty(shape, dtype=np.float16)
    model.eval()
    t_start = time.monotonic()
    sample_count = 0
    for split in ("train", "validation", "test"):
        ds = three_head_training.ProbeDataset(dataset, manifest, split)
        loader = DataLoader(ds, batch_size=2, num_workers=0)
        for clips, _, indices in loader:
            with torch.no_grad():
                feats = torch.stack(model.encode(clips), 1).to(torch.float16).numpy()
            arr[indices.numpy()] = feats
            sample_count += len(indices)
            elapsed = time.monotonic() - t_start
            print(f"        Processed {sample_count}/{len(manifest['samples'])} clips ({elapsed:.1f}s)...", flush=True)

    with (folder / "features.npy").open("wb") as stream:
        np.save(stream, arr, allow_pickle=False)
    atomic_json(
        folder / "complete.json",
        {"identity": identity, "shape": list(shape), "encoder_unchanged": True},
    )
    print(f"      Completed feature extraction in {time.monotonic() - t_start:.1f}s -> {folder / 'features.npy'}", flush=True)
    return key


def main():
    torch.set_num_threads(6)
    print("[1/4] Preparing Leonardo VideoMAE-Base Probing...", flush=True)

    manifest_path = DATASET_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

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

    # 1. Precompute cache for Leonardo model
    print("[2/4] Pre-caching Leonardo backbone features...", flush=True)
    torch.manual_seed(SEED)
    cache_key = precompute_cache(str(LEONARDO_DIR), "pretrained", DATASET_DIR, manifest, PROBES_DIR)

    # 2. Configure probe experiment
    exp_cfg = {
        "name": "Compare-Base-131K-future",
        "source": str(LEONARDO_DIR),
        "heads": ["cma", "ct", "rdt"],
        "epochs": 8,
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

    print(f"[3/4] Training 3-Head Probe for {exp_cfg['name']} (8 epochs, backbone frozen)...", flush=True)
    t0 = time.monotonic()
    res = three_head_training.run_probe(exp_cfg, DATASET_DIR, PROBES_DIR)
    dt = time.monotonic() - t0

    cma_iou = res["test"]["metrics"]["cma"]["iou"][1] if "cma" in res["test"]["metrics"] else None
    active_csi = res["test"]["metrics"]["rdt"]["active_convection"]["csi"][1] if "rdt" in res["test"]["metrics"] else None
    print(f"      Completed {exp_cfg['name']} in {dt:.1f}s (best_ep={res['best_epoch']}, CMA_IoU={cma_iou:.3f}, Active_CSI={active_csi})", flush=True)

    # 3. Update experiment_plan.json
    print("[4/4] Updating suite experiment plan and metrics...", flush=True)
    plan_path = PROBES_DIR / "experiment_plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {"experiments": []}
    
    # Check if experiment already in plan, update or append
    names = [e["name"] for e in plan["experiments"]]
    if exp_cfg["name"] in names:
        idx = names.index(exp_cfg["name"])
        plan["experiments"][idx] = exp_cfg
    else:
        plan["experiments"].append(exp_cfg)
    atomic_json(plan_path, plan)

    # Update test_class_metrics.csv
    suite = three_head_study.load_suite(PROBES_DIR)
    df = three_head_study.metric_frame(suite)
    df.to_csv(PROBES_DIR / "test_class_metrics.csv", index=False)
    print(f"      Updated test_class_metrics.csv ({len(df)} rows across {df['experiment'].nunique()} experiments)", flush=True)

    print("\nLEONARDO PROBE TRAINING COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
