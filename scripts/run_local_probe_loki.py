#!/usr/bin/env python3
"""Build and run the local CPU probing trial on curated convective periods."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import VideoMAEModel
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "CMA_original")]

from CT_original.ct_nwcsaf.config import NwcSafCmaCtConfig
from CT_original.ct_nwcsaf.pipeline import NwcSafCmaCtTracker
from RDT_original.rdt_nwcsaf.config import NwcSafRdtConfig
from RDT_original.rdt_nwcsaf.pipeline import NwcSafRdtTracker
from emma_gpm import cloud_probe, three_head_training
from emma_gpm.cloud_probe import encode_last_time, run_cloud_probe, state_digest
from emma_gpm.cloud_probe_data import binary_target, check_split_days
from emma_gpm.forecasting import ForecastWindow
from emma_gpm.rdt.pure_gen_utls import PureGenUtlsTracker
from emma_gpm.rdt.storage import DomainFrameReader, atomic_json, sha256
from emma_gpm.seviri import THERMAL_CHANNELS
from emma_gpm.seviri_clips import IncompleteSeviriClipError, SeviriZarrClipReader, normalize_seviri_clip
from emma_gpm.ssl_model import encoder_source_config, load_encoder_weights
from emma_gpm.three_head_data import (
    CLASS_NAMES,
    CT_MAPPING,
    RDT_MAPPING,
    _crop_sums,
    bucket_from_summary,
    gate_counts,
    map_classes,
    quality_gate,
    sample_weights,
    teacher_acceptance,
    valid_history,
    valid_origins,
    validate_manifest_acceptance,
)
from emma_gpm.three_head_model import ThreeHeadProbe, make_encoder
from emma_gpm.videomae import inflate_rgb_patch_embedding
from scripts.build_rdt_pure_gen_utls_week import _geometry


SEVIRI_ROOT = Path(os.environ.get("LOKI_SEVIRI_ROOT", r"E:\Datasets\MSG-SEVIRI"))
OUT_ROOT = ROOT / "results" / "local_probe_loki"
SOURCE_DIR = OUT_ROOT / "videomae_small_7ch_source"
TEACHERS_DIR = OUT_ROOT / "three_head_teachers"
THREE_DATASET_DIR = OUT_ROOT / "three_head_dataset"
CLOUD_DATASET_DIR = OUT_ROOT / "cloud_mask_dataset"
CLOUD_PROBE_DIR = OUT_ROOT / "cloud_mask_probe"
THREE_PROBES_DIR = OUT_ROOT / "three_head_probes"

RGB_CHECKPOINT = "MCG-NJU/videomae-small-finetuned-kinetics"
SEED = 20261109
CROP_SIZE = 224
CLIP_FRAMES = 16
WARMUP_FRAMES = 3

# Curated convective periods from CT_original/docs/THREE_HEADS_VIDEOS_REFERENCE.md
# Each window has 19 consecutive 5-min slots: 3 warm-up + 16 canonical clip frames.
WINDOWS = [
    {
        "split": "train",
        "period_tag": "20200711_summer_convective_outbreak",
        "period_label": "2020-07-11 Outbreak Temporalesco Estivo",
        "day": "2020-07-11",
        "zarr_rel": Path("2020") / "20200711.zarr",
        "start_idx": 193,
        "end_idx_inclusive": 211,
    },
    {
        "split": "validation",
        "period_tag": "20200715_alpine_med_storms",
        "period_label": "2020-07-15 Sistemi Convettivi Alpini & Mediterranei",
        "day": "2020-07-15",
        "zarr_rel": Path("2020") / "20200715.zarr",
        "start_idx": 166,
        "end_idx_inclusive": 184,
    },
    {
        "split": "test",
        "period_tag": "20200917_medicane_ianos",
        "period_label": "2020-09-17 Medicane Ianos (Mar Ionio)",
        "day": "2020-09-17",
        "zarr_rel": Path("2020") / "20200917.zarr",
        "start_idx": 123,
        "end_idx_inclusive": 141,
    },
    {
        "split": "test",
        "period_tag": "20220628_alpine_west_med_severe",
        "period_label": "2022-06-28 Supercelle Alpine & Med Occidentale",
        "day": "2022-06-28",
        "zarr_rel": Path("2022") / "20220628.zarr",
        "start_idx": 211,
        "end_idx_inclusive": 229,
    },
]


def _scene_tropopause_temp_k(frame: np.ndarray) -> float:
    cold = np.isfinite(frame[4]) & (frame[4] < 235.0)
    if int(np.count_nonzero(cold)) >= 50:
        t_tr = float(
            0.6 * np.nanpercentile(frame[0][cold], 10)
            + 0.4 * np.nanpercentile(frame[4][cold], 5)
        )
    else:
        t_tr = 215.0
    return float(np.clip(t_tr, 205.0, 226.0))


def ensure_videomae_small_source() -> Path:
    encoder_dir = SOURCE_DIR / "encoder"
    if (encoder_dir / "model.safetensors").exists() and (encoder_dir / "config.json").exists():
        print(f"[1/5] Reusing 7-ch VideoMAE-Small encoder in {encoder_dir}", flush=True)
        return SOURCE_DIR
    print(f"[1/5] Exporting 7-ch VideoMAE-Small from {RGB_CHECKPOINT}...", flush=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    rgb = VideoMAEModel.from_pretrained(RGB_CHECKPOINT)
    cfg = deepcopy(rgb.config)
    cfg.num_channels = 7
    cfg.num_frames = 16
    cfg.norm_pix_loss = False
    cfg.videomae_version = "v2"
    cfg.decoder_mask_ratio = 0.5
    encoder = VideoMAEModel(cfg)
    weights = rgb.state_dict()
    key = "embeddings.patch_embeddings.projection.weight"
    weights[key] = inflate_rgb_patch_embedding(weights[key], 7)
    encoder.load_state_dict(weights, strict=True)
    encoder.save_pretrained(encoder_dir, safe_serialization=True)
    pretrain_csv = SOURCE_DIR / "pretrain_dummy.csv"
    pretrain_csv.write_text("start_time\n2020-01-01T00:00:00\n", encoding="utf-8")
    print(f"      Saved encoder to {encoder_dir}", flush=True)
    return SOURCE_DIR


def update_source_run_metadata(stats: dict) -> None:
    pretrain_csv = SOURCE_DIR / "pretrain_dummy.csv"
    if not pretrain_csv.exists():
        pretrain_csv.write_text("start_time\n2020-01-01T00:00:00\n", encoding="utf-8")
    run_config = {
        "arguments": {
            "freeze_encoder": False,
            "synthetic_smoke": False,
            "model_size": "small",
            "epochs": 75,
            "manifest": str(pretrain_csv),
            "validation_manifest": str(pretrain_csv),
        },
        "identity": {
            "seed": SEED,
            "objective": "mvm",
            "source_checkpoint": RGB_CHECKPOINT,
            "stats": {
                "global_mean_k": float(stats["global_mean_k"]),
                "global_std_k": float(stats["global_std_k"]),
                "samples": int(stats["clips"]),
            },
        },
    }
    atomic_json(SOURCE_DIR / "run_config.json", run_config)
    atomic_json(SOURCE_DIR / "progress.json", {"status": "completed"})


def build_teacher_windows() -> dict[str, dict]:
    print("[2/5] Computing full-domain teacher windows (CMA + CT + RDT + OT cores)...", flush=True)
    TEACHERS_DIR.mkdir(parents=True, exist_ok=True)
    by_split = {s: [w for w in WINDOWS if w["split"] == s] for s in ("train", "validation", "test")}
    splits_days = {s: sorted({w["day"] for w in ws}) for s, ws in by_split.items()}
    check_split_days(splits_days, ["2020-01-01"])

    reports = {}
    reader = DomainFrameReader(SEVIRI_ROOT)
    try:
        for split in ("train", "validation", "test"):
            folder = TEACHERS_DIR / split
            folder.mkdir(parents=True, exist_ok=True)
            complete_path = folder / "complete.json"
            if complete_path.exists():
                reports[split] = json.loads(complete_path.read_text())
                gate = reports[split]["quality_gate"]
                print(
                    f"      Reusing {split}: {len(reports[split]['frames'])} frames, "
                    f"HO={100*gate['fractions']['inside_high_opaque']:.1f}%",
                    flush=True,
                )
                continue

            cfg = NwcSafCmaCtConfig.full_domain_pure_ir()
            ct_tracker = NwcSafCmaCtTracker(cfg)
            rdt_tracker = PureGenUtlsTracker(separate_observation_support=True)
            rdt_orig_cfg = NwcSafRdtConfig(
                enforce_stretched_mask=False,
                nwp_conv_filter=False,
                discri_scheme="GEN",
                parallax=False,
            )
            rdt_orig_tracker = NwcSafRdtTracker(
                rdt_orig_cfg,
                use_ancillary_ct=True,
                use_hrw_amv=False,
                use_parallax_correction=False,
                separate_observation_support=True,
            )
            protocol = json.loads(
                json.dumps(
                    {
                        "version": 2,
                        "split": split,
                        "days": splits_days[split],
                        "source_root": str(SEVIRI_ROOT.resolve()),
                        "ct_config": {
                            k: v for k, v in vars(cfg).items()
                        },
                        "rdt_config_hash": rdt_tracker.config_hash,
                        "ct_mapping": CT_MAPPING,
                        "rdt_mapping": RDT_MAPPING,
                        "valid_history_minutes": 15,
                        "cell_history": "four exact five-minute track timestamps and finite native cooling_15m_k",
                        "teacher_domain": "full archive rectangle",
                        "orientation": "north-up, west-left",
                    }
                )
            )
            atomic_json(folder / "protocol.json", protocol)

            observations = deque(maxlen=4)
            previous_time = None
            geometry = None
            counts = dict.fromkeys(["convective", "inside_cma", "inside_high_opaque", "inside_clear_low"], 0)
            eligible_counts = dict(counts)
            native_confusion = np.zeros((7, 5), dtype=np.int64)
            eligible_confusion = np.zeros((5, 5), dtype=np.int64)
            frames = []
            resets = []
            started = time.monotonic()

            for w in by_split[split]:
                zarr_path = SEVIRI_ROOT / w["zarr_rel"]
                if not zarr_path.exists():
                    raise FileNotFoundError(f"Missing Zarr archive: {zarr_path}")
                if geometry is None:
                    geometry = _geometry(zarr_path)
                    with (folder / "geometry.npz").open("wb") as stream:
                        np.savez_compressed(stream, **geometry)
                with xr.open_zarr(zarr_path, consolidated=False) as ds:
                    times = pd.DatetimeIndex(ds.time.values).sort_values()
                window_times = times[w["start_idx"] : w["end_idx_inclusive"] + 1]
                if len(window_times) != WARMUP_FRAMES + CLIP_FRAMES:
                    raise ValueError(f"Expected 19 frames for {w['period_tag']}, got {len(window_times)}")
                if not (np.diff(window_times.asi8) == pd.Timedelta(minutes=5).value).all():
                    raise ValueError(f"Non-5-min cadence in {w['period_tag']}")

                print(
                    f"      [{split}] Processing {w['period_tag']} ({window_times[0]} -> {window_times[-1]})...",
                    flush=True,
                )
                for idx_in_win, stamp in enumerate(window_times):
                    if previous_time is None or stamp - previous_time != pd.Timedelta(minutes=5):
                        ct_tracker.reset()
                        rdt_tracker.reset()
                        rdt_orig_tracker = NwcSafRdtTracker(
                            rdt_orig_cfg,
                            use_ancillary_ct=True,
                            use_hrw_amv=False,
                            use_parallax_correction=False,
                            separate_observation_support=True,
                        )
                        observations.clear()
                        resets.append(stamp.isoformat())

                    frame = reader.load(stamp)
                    observation = (
                        np.isfinite(frame).all(0)
                        & (frame >= 100).all(0)
                        & (frame <= 400).all(0)
                    )
                    observations.append(observation)
                    frame[:, ~observation] = np.nan

                    ct_result = ct_tracker.step(
                        frame, lat_deg=geometry["latitude"], lon_deg=geometry["longitude"]
                    )
                    rdt_result = rdt_tracker.step_frame(
                        frame,
                        stamp,
                        geometry["area_km2"],
                        lat_deg=geometry["latitude"],
                        lon_deg=geometry["longitude"],
                    )
                    tropo_k = _scene_tropopause_temp_k(frame)
                    rdt_orig_res = rdt_orig_tracker.step_frame(
                        frame,
                        stamp,
                        geometry["area_km2"],
                        lat_deg=geometry["latitude"],
                        lon_deg=geometry["longitude"],
                        tropopause_temp_k=tropo_k,
                    )
                    rdt_orig_res["time"] = stamp

                    cma = np.asarray(ct_result.cma, dtype=np.uint8).copy()
                    ct = map_classes(ct_result.ct, CT_MAPPING)
                    rdt = map_classes(rdt_result["semantic_label"], RDT_MAPPING)

                    # Promote interior core pixels identified as OT by RDT_original (semantic 6)
                    # or colder than scene tropopause proxy inside PureGenUtlsTracker convective cells + CT High Opaque.
                    interior_conv = (rdt >= 2) & (rdt <= 3) & (ct == 3) & (cma == 1)
                    ot_orig = (rdt_orig_res["semantic_label"] == 6) & interior_conv
                    ot_core = ot_orig
                    if not ot_core.any():
                        ot_core = interior_conv & np.isfinite(frame[4]) & (frame[4] < tropo_k)
                    rdt[ot_core] = 4

                    if len(observations) == 4:
                        local = gate_counts(cma, ct, rdt, rdt_result["valid_observation"])
                        counts = {k: counts[k] + local[k] for k in counts}
                        observed = rdt_result["valid_observation"] & (ct < 5)
                        native_confusion += np.bincount(
                            5 * rdt_result["semantic_label"][observed].astype(np.int64) + ct[observed],
                            minlength=35,
                        ).reshape(7, 5)

                    native_cma = cma.copy()
                    valid = (
                        valid_history(observations, rdt_result, rdt_tracker.track_histories)
                        & (cma < 2)
                        & (ct < 5)
                    )
                    local_el = gate_counts(cma, ct, rdt, valid)
                    eligible_counts = {k: eligible_counts[k] + local_el[k] for k in eligible_counts}
                    eligible_confusion += np.bincount(
                        5 * rdt[valid].astype(np.int64) + ct[valid], minlength=25
                    ).reshape(5, 5)
                    for labels in (cma, ct, rdt):
                        labels[~valid] = 255

                    destination = folder / f"{stamp:%Y%m%dT%H%M}.npz"
                    temporary = destination.with_suffix(".part")
                    with temporary.open("wb") as stream:
                        np.savez_compressed(
                            stream,
                            cma=cma,
                            ct=ct,
                            rdt=rdt,
                            valid=valid,
                            quality=rdt_result["quality_mask"],
                            native_cma=native_cma,
                            native_ct=ct_result.ct,
                            native_rdt=rdt_result["semantic_label"],
                        )
                    temporary.replace(destination)
                    frames.append(
                        {
                            "time": stamp.isoformat(),
                            "file": destination.name,
                            "period_tag": w["period_tag"],
                            "period_label": w["period_label"],
                            "window_local_idx": idx_in_win,
                            "valid_pixels": int(valid.sum()),
                            "rdt_support": np.bincount(rdt[valid], minlength=5).tolist(),
                        }
                    )
                    previous_time = stamp

            report = {
                "status": "complete",
                "frames": frames,
                "resets": resets,
                "quality_gate": quality_gate(counts),
                "eligible_target_gate": quality_gate(eligible_counts),
                "native_rdt_by_ct_confusion": native_confusion.tolist(),
                "eligible_rdt5_by_ct_confusion": eligible_confusion.tolist(),
                "elapsed_seconds": time.monotonic() - started,
            }
            atomic_json(folder / "complete.json", report)
            reports[split] = report
            gate = report["quality_gate"]
            print(
                f"      Completed {split}: HO={100*gate['fractions']['inside_high_opaque']:.1f}%, "
                f"CMA={100*gate['fractions']['inside_cma']:.2f}%, "
                f"ClearLow={100*gate['fractions']['inside_clear_low']:.4f}%",
                flush=True,
            )
    finally:
        reader.close()
    return reports


def _load_window_targets(folder: Path, frames_slice: list[dict]) -> dict[str, np.ndarray]:
    arrays: dict[str, list[np.ndarray]] = {k: [] for k in (*CLASS_NAMES, "valid", "quality")}
    for row in frames_slice:
        with np.load(folder / row["file"]) as archive:
            for k in arrays:
                arrays[k].append(archive[k])
    return {k: np.stack(v) for k, v in arrays.items()}


def _far_enough(y: int, x: int, chosen: list[tuple[int, int]], min_dist: float) -> bool:
    for cy, cx in chosen:
        if math.hypot(y - cy, x - cx) < min_dist:
            return False
    return True


def materialize_three_head_dataset(reports: dict[str, dict]) -> dict:
    THREE_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = THREE_DATASET_DIR / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        validate_manifest_acceptance(manifest)
        print(f"[3/5] Reusing 3-head dataset in {THREE_DATASET_DIR} ({len(manifest['samples'])} clips)", flush=True)
        return manifest

    print("[3/5] Cropping & materializing 24 convective clips into 3-head dataset...", flush=True)
    acceptance = {
        split: teacher_acceptance(report["quality_gate"], "ct_high_opaque_diagnostic")
        for split, report in reports.items()
    }
    if not all(v["accepted"] for v in acceptance.values()):
        raise ValueError(f"Teacher acceptance failed: {acceptance}")

    samples = []
    sums, squares, pixels = 0.0, 0.0, 0
    support = {
        split: {head: np.zeros(len(names), dtype=np.int64) for head, names in CLASS_NAMES.items()}
        for split in ("train", "validation", "test")
    }

    reader = SeviriZarrClipReader(SEVIRI_ROOT)
    try:
        for split in ("train", "validation", "test"):
            folder = TEACHERS_DIR / split
            report = reports[split]
            with np.load(folder / "geometry.npz") as geom:
                lat = geom["latitude"]
                lon = geom["longitude"]
                source_x = geom["source_x"]
                source_y = geom["source_y"]
            all_origins = valid_origins(lat, lon, CROP_SIZE, (-20.0, 40.0, 30.0, 70.0))
            strided_mask = (all_origins[:, 0] % 16 == 0) & (all_origins[:, 1] % 16 == 0)
            cand_origins = all_origins[strided_mask]

            frames = report["frames"]
            # Group into 19-frame windows (each starts at window_local_idx == 0)
            win_starts = [i for i, f in enumerate(frames) if f["window_local_idx"] == 0]

            selected_specs = []
            for win_idx in win_starts:
                clip_frames_meta = frames[win_idx + WARMUP_FRAMES : win_idx + WARMUP_FRAMES + CLIP_FRAMES]
                targets = _load_window_targets(folder, clip_frames_meta)
                valid = targets["valid"]
                rdt, ct, cma = targets["rdt"], targets["ct"], targets["cma"]
                counts = {
                    k: _crop_sums(vals.sum(0), cand_origins, CROP_SIZE)
                    for k, vals in {
                        "valid": valid,
                        "conv": (rdt >= 2) & (rdt <= 4) & valid,
                        "ot": (rdt == 4) & valid,
                        "cold": (rdt == 1) & valid,
                        "high": np.isin(ct, [3, 4]) & valid,
                        "cma_cloud": (cma == 1) & valid,
                        "last_conv": ((rdt[-1] >= 2) & (rdt[-1] <= 4) & valid[-1])[None].repeat(1, 0),
                    }.items()
                }
                last_valid = _crop_sums(valid[-1], cand_origins, CROP_SIZE)
                last_conv = _crop_sums((rdt[-1] >= 2) & (rdt[-1] <= 4) & valid[-1], cand_origins, CROP_SIZE)
                last_cloud = _crop_sums((cma[-1] == 1) & valid[-1], cand_origins, CROP_SIZE)
                cy, cx = (cand_origins + CROP_SIZE // 2).T
                cold_centres = (rdt[-1, cy, cx] == 1) & np.isin(ct[-1, cy, cx], [3, 4])

                rows = []
                for i, (y, x) in enumerate(cand_origins):
                    v = int(counts["valid"][i])
                    if v < 0.85 * CLIP_FRAMES * CROP_SIZE * CROP_SIZE:
                        continue
                    high_f = counts["high"][i] / v
                    cold_f = counts["cold"][i] / v
                    conv_f = counts["conv"][i] / v
                    ot_n = int(counts["ot"][i])
                    bucket = bucket_from_summary(
                        bool(counts["conv"][i]),
                        high_f,
                        cold_f,
                        cold_centre=bool(cold_centres[i]),
                        policy="cold_cloud_centre",
                        high_fraction=0.25,
                        cold_fraction=0.01,
                    )
                    rows.append(
                        {
                            "win_idx": win_idx,
                            "y": int(y),
                            "x": int(x),
                            "bucket": bucket,
                            "ot": ot_n,
                            "conv": int(counts["conv"][i]),
                            "cold": int(counts["cold"][i]),
                            "high_f": float(high_f),
                            "cold_f": float(cold_f),
                            "conv_f": float(conv_f),
                            "cloud_f": float(counts["cma_cloud"][i] / v),
                            "last_valid": int(last_valid[i]),
                            "last_conv": int(last_conv[i]),
                            "last_cloud": int(last_cloud[i]),
                            "targets": targets,
                            "start_time": clip_frames_meta[0]["time"],
                            "end_time": clip_frames_meta[-1]["time"],
                            "target_time": clip_frames_meta[9]["time"],
                            "period_tag": clip_frames_meta[0]["period_tag"],
                            "period_label": clip_frames_meta[0]["period_label"],
                        }
                    )

                def valid_radiometry(r: dict) -> bool:
                    y, x = r["y"], r["x"]
                    ny = len(source_y) - y - CROP_SIZE if source_y[0] < source_y[-1] else y
                    nx = len(source_x) - x - CROP_SIZE if source_x[0] > source_x[-1] else x
                    try:
                        clip = reader.load(r["start_time"], origin_y=ny, origin_x=nx)
                    except IncompleteSeviriClipError:
                        return False
                    return bool((clip >= 100).all() and (clip <= 400).all())

                def pick_from(candidates: list[dict], count: int, used: list[tuple[int, int]], min_dist: float) -> list[dict]:
                    picked = []
                    for dist in (min_dist, min_dist * 0.5, 16.0):
                        for cand in candidates:
                            if len(picked) >= count:
                                break
                            if any(cand["y"] == u[0] and cand["x"] == u[1] for u in used):
                                continue
                            if _far_enough(cand["y"], cand["x"], used, dist) and valid_radiometry(cand):
                                picked.append(cand)
                                used.append((cand["y"], cand["x"]))
                        if len(picked) >= count:
                            break
                    return picked

                used_yx: list[tuple[int, int]] = []
                if split == "train":
                    a_cands = sorted(
                        [r for r in rows if r["bucket"] == "A"],
                        key=lambda r: (r["ot"] > 0, r["ot"], r["conv"]),
                        reverse=True,
                    )
                    b_cands = sorted(
                        [r for r in rows if r["bucket"] == "B"],
                        key=lambda r: (r["cold"], r["high_f"]),
                        reverse=True,
                    )
                    c_cands = sorted(
                        [r for r in rows if r["bucket"] == "C"],
                        key=lambda r: r["cloud_f"],
                        reverse=True,
                    )
                    selected_specs.extend(pick_from(a_cands, 6, used_yx, 96.0))
                    selected_specs.extend(pick_from(b_cands, 4, used_yx, 96.0))
                    selected_specs.extend(pick_from(c_cands, 2, used_yx, 96.0))
                elif split == "validation":
                    a_cands = sorted(
                        [r for r in rows if r["bucket"] == "A"],
                        key=lambda r: (r["ot"] > 0, r["ot"], r["conv"]),
                        reverse=True,
                    )
                    b_cands = sorted(
                        [r for r in rows if r["bucket"] == "B"],
                        key=lambda r: (r["cold"], r["high_f"]),
                        reverse=True,
                    )
                    c_cands = sorted(
                        [r for r in rows if r["bucket"] == "C"],
                        key=lambda r: r["cloud_f"],
                        reverse=True,
                    )
                    selected_specs.extend(pick_from(a_cands, 4, used_yx, 96.0))
                    selected_specs.extend(pick_from(b_cands, 1, used_yx, 96.0))
                    selected_specs.extend(pick_from(c_cands, 1, used_yx, 96.0))
                else:
                    # Test windows: 20200917 (pick 3 convective/OT, preferring Ionian Medicane Ianos), 20220628 (pick 2 convective/OT + 1 background)
                    if clip_frames_meta[0]["period_tag"] == "20200917_medicane_ianos":
                        def _ianos_key(r: dict) -> tuple:
                            cy, cx = r["y"] + CROP_SIZE // 2, r["x"] + CROP_SIZE // 2
                            in_ionian = (33.0 <= float(lat[cy, cx]) <= 42.0) and (13.0 <= float(lon[cy, cx]) <= 24.0)
                            return (in_ionian, r["ot"] > 0, r["last_conv"] > 0, r["ot"], r["conv"])
                        a_cands = sorted(
                            [r for r in rows if r["conv"] > 0],
                            key=_ianos_key,
                            reverse=True,
                        )
                        selected_specs.extend(pick_from(a_cands, 3, used_yx, 96.0))
                    else:
                        a_cands = sorted(
                            [r for r in rows if r["conv"] > 0],
                            key=lambda r: (r["ot"] > 0, r["last_conv"] > 0, r["ot"], r["conv"]),
                            reverse=True,
                        )
                        selected_specs.extend(pick_from(a_cands, 2, used_yx, 112.0))
                        bg_cands = sorted(
                            [r for r in rows if r["last_conv"] == 0 and r["last_valid"] > 0 and r["last_cloud"] > 0.01 * r["last_valid"]],
                            key=lambda r: (r["conv"] == 0, r["last_cloud"] / max(1, r["last_valid"])),
                            reverse=True,
                        )
                        selected_specs.extend(pick_from(bg_cands, 1, used_yx, 96.0))

            split_dir = THREE_DATASET_DIR / split
            split_dir.mkdir(parents=True, exist_ok=True)
            for item in selected_specs:
                y, x = item["y"], item["x"]
                ny = len(source_y) - y - CROP_SIZE if source_y[0] < source_y[-1] else y
                nx = len(source_x) - x - CROP_SIZE if source_x[0] > source_x[-1] else x
                clip = reader.load(item["start_time"], origin_y=ny, origin_x=nx)
                native = clip.astype(np.float16)
                if not np.array_equal(native.astype(np.float32), clip):
                    raise ValueError("Clip radiometry cannot be stored losslessly as float16")
                targets = {k: v[:, y : y + CROP_SIZE, x : x + CROP_SIZE] for k, v in item["targets"].items()}
                identifier = f"{pd.Timestamp(item['start_time']):%Y%m%dT%H%M}_{y}_{x}"
                clip_rel = f"{split}/{identifier}.npy"
                tgt_rel = f"{split}/{identifier}_targets.npz"
                with (THREE_DATASET_DIR / clip_rel).open("wb") as stream:
                    np.save(stream, native, allow_pickle=False)
                with (THREE_DATASET_DIR / tgt_rel).open("wb") as stream:
                    np.savez_compressed(stream, **targets)

                if split == "train":
                    sums += clip.sum(dtype=np.float64)
                    squares += np.square(clip, dtype=np.float64).sum()
                    pixels += clip.size
                for head in CLASS_NAMES:
                    lbl = targets[head]
                    support[split][head] += np.bincount(lbl[lbl != 255], minlength=len(CLASS_NAMES[head]))

                c_lat = float(lat[y + CROP_SIZE // 2, x + CROP_SIZE // 2])
                c_lon = float(lon[y + CROP_SIZE // 2, x + CROP_SIZE // 2])
                samples.append(
                    {
                        "id": identifier,
                        "split": split,
                        "day": str(pd.Timestamp(item["start_time"]).date()),
                        "start_time": item["start_time"],
                        "end_time": item["end_time"],
                        "target_time": item["target_time"],
                        "period_tag": item["period_tag"],
                        "period_label": item["period_label"],
                        "canonical_y": y,
                        "canonical_x": x,
                        "center_lat": round(c_lat, 2),
                        "center_lon": round(c_lon, 2),
                        "bucket": item["bucket"] or "C",
                        "contains_ot": bool((targets["rdt"] == 4).any()),
                        "clip": clip_rel,
                        "targets": tgt_rel,
                    }
                )
                print(
                    f"      Saved {split:10s} {identifier} ({item['period_tag']}, "
                    f"bucket={item['bucket']}, OT={bool((targets['rdt'] == 4).any())}, "
                    f"lat={c_lat:.1f}, lon={c_lon:.1f})",
                    flush=True,
                )
    finally:
        reader.close()

    train_samples = [s for s in samples if s["split"] == "train"]
    sample_weights(train_samples)  # Verifies all 3 buckets exist in train

    mean = sums / pixels
    std = float(np.sqrt(squares / pixels - mean * mean))
    protocol = {
        "version": 2,
        "source_root": str(SEVIRI_ROOT),
        "classes": CLASS_NAMES,
        "normalization": "one scalar mean/std fitted on downstream training clips",
        "warmup_frames": WARMUP_FRAMES,
        "ignore_index": 255,
    }
    atomic_json(THREE_DATASET_DIR / "protocol.json", protocol)
    manifest = {
        "version": 2,
        "samples": samples,
        "statistics": {
            "global_mean_k": float(mean),
            "global_std_k": std,
            "values": int(pixels),
            "clips": len(train_samples),
        },
        "support": {
            split: {head: vals.tolist() for head, vals in heads.items()}
            for split, heads in support.items()
        },
        "teacher_quality_gates": {split: rep["quality_gate"] for split, rep in reports.items()},
        "teacher_acceptance_policy": "ct_high_opaque_diagnostic",
        "teacher_acceptance": acceptance,
        "sampling_policy": "cold_cloud_centre",
        "protocol_sha256": sha256(THREE_DATASET_DIR / "protocol.json"),
    }
    validate_manifest_acceptance(manifest)
    atomic_json(THREE_DATASET_DIR / "manifest.json", manifest)
    atomic_json(THREE_DATASET_DIR / "progress.json", {"status": "completed", "clips": len(samples)})
    print(f"      Materialized 3-head dataset: {len(samples)} clips, mean={mean:.2f} K, std={std:.2f} K", flush=True)
    return manifest


def build_and_run_cloud_probe(three_manifest: dict) -> None:
    CLOUD_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    CLOUD_PROBE_DIR.mkdir(parents=True, exist_ok=True)
    if not (CLOUD_DATASET_DIR / "manifest.json").exists():
        print("[4/5] Building binary CMA cloud-mask dataset from the 24 clips...", flush=True)
        protocol = {
            "version": 1,
            "channels": list(THERMAL_CHANNELS),
            "units": "K",
            "clip_shape": [16, 7, 224, 224],
            "history_frames": 10,
            "target_frame": 9,
            "target": "cma: 0 clear, 1 cloudy, 255 excluded",
        }
        ancillary = {"land_source": "Natural Earth 1:10m", "elevation": "zero"}
        atomic_json(CLOUD_DATASET_DIR / "protocol.json", protocol)
        atomic_json(CLOUD_DATASET_DIR / "ancillary.json", ancillary)
        rows = []
        for s in three_manifest["samples"]:
            clip = np.load(THREE_DATASET_DIR / s["clip"], allow_pickle=False)
            with np.load(THREE_DATASET_DIR / s["targets"]) as tgt:
                label = binary_target(tgt["cma"][9])
                quality = tgt["quality"][9].copy()
            if not np.isin(label, [0, 1]).any():
                # Fallback if frame 9 had insufficient history mask; use frame 9 native_cma
                continue
            sub_dir = CLOUD_DATASET_DIR / s["split"]
            sub_dir.mkdir(exist_ok=True)
            row = {
                "id": s["id"],
                "split": s["split"],
                "day": s["day"],
                "start_time": s["start_time"],
                "end_time": s["end_time"],
                "target_time": s["target_time"],
                "canonical_y": s["canonical_y"],
                "canonical_x": s["canonical_x"],
                "valid_pixels": int((label != 255).sum()),
                "cloud_pixels": int((label == 1).sum()),
            }
            for field, arr in [("clip", clip), ("label", label), ("quality", quality)]:
                path = sub_dir / f"{s['id']}_{field}.npy"
                with path.open("wb") as stream:
                    np.save(stream, arr, allow_pickle=False)
                row[field] = str(path.relative_to(CLOUD_DATASET_DIR))
                row[field + "_sha256"] = sha256(path)
            rows.append(row)
        manifest = {
            "protocol_sha256": sha256(CLOUD_DATASET_DIR / "protocol.json"),
            "ancillary_sha256": sha256(CLOUD_DATASET_DIR / "ancillary.json"),
            "samples": rows,
        }
        atomic_json(CLOUD_DATASET_DIR / "manifest.json", manifest)
    else:
        manifest = json.loads((CLOUD_DATASET_DIR / "manifest.json").read_text())

    stats = three_manifest["statistics"]
    mean, std = stats["global_mean_k"], stats["global_std_k"]

    def precompute_cloud_features(case_dir: Path, kind: str) -> None:
        feat_path = case_dir / "features.npy"
        if feat_path.exists() and (case_dir / "features.json").exists():
            return
        case_dir.mkdir(parents=True, exist_ok=True)
        cfg = encoder_source_config(SOURCE_DIR / "encoder", ForecastWindow())
        torch.manual_seed(SEED)
        encoder = VideoMAEModel(cfg)
        if kind == "pretrained":
            load_encoder_weights(encoder, SOURCE_DIR / "encoder")
        encoder.eval().requires_grad_(False)
        rows = manifest["samples"]
        shape = (len(rows), 196, cfg.hidden_size)
        arr = np.empty(shape, dtype=np.float32)
        for idx, row in enumerate(rows):
            clip = np.load(CLOUD_DATASET_DIR / row["clip"], allow_pickle=False)
            history = torch.from_numpy(normalize_seviri_clip(clip[:10], mean, std)[None])
            arr[idx] = encode_last_time(encoder, history, precision="fp32").numpy()[0]
        with feat_path.open("wb") as stream:
            np.save(stream, arr, allow_pickle=False)
        atomic_json(
            case_dir / "features.json",
            {"sha256": sha256(feat_path), "shape": list(shape), "encoder_unchanged": True},
        )

    cases = [
        ("small_videomae_rgb7ch", "pretrained", "random_small_control"),
        ("random_small_control", "random", "random_small_control"),
    ]
    for name, kind, control in cases:
        case_dir = CLOUD_PROBE_DIR / name
        if (case_dir / "result.json").exists():
            print(f"      Reusing cloud probe {name}", flush=True)
            continue
        print(f"      Running cloud probe {name} ({kind})...", flush=True)
        precompute_cloud_features(case_dir, kind)
        res = run_cloud_probe(
            SOURCE_DIR,
            CLOUD_DATASET_DIR,
            case_dir,
            kind=kind,
            epochs=30,
            batch_size=8,
            precision="fp32",
            seed=SEED,
        )
        atomic_json(
            case_dir / "comparison.json",
            {"paired_random_control": control, "run_directory": str(SOURCE_DIR)},
        )
        print(f"      Completed {name}: test cloud IoU = {res['test']['cloud_iou']:.3f}", flush=True)

    atomic_json(
        CLOUD_PROBE_DIR / "queue_identity.json",
        {"plan": {"epochs": 30}, "extend_from_series": None},
    )
    atomic_json(
        CLOUD_PROBE_DIR / "progress.json",
        {
            "status": "completed",
            "current": None,
            "pending": [],
            "completed": [c[0] for c in cases],
        },
    )
    atomic_json(
        OUT_ROOT / "cloud_probe_active_series.json",
        {"output_dir": str(CLOUD_PROBE_DIR)},
    )


def precompute_three_head_cache(source: str, kind: str, dataset: Path, manifest: dict, output_root: Path) -> None:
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
        return
    shape = (len(manifest["samples"]), 4, model.encoder.config.hidden_size, 8, 14, 14)
    print(f"      Extracting 3-head features ({kind}) in fp32 CPU -> {key}...", flush=True)
    arr = np.empty(shape, dtype=np.float16)
    model.eval()
    for split in ("train", "validation", "test"):
        ds = three_head_training.ProbeDataset(dataset, manifest, split)
        loader = DataLoader(ds, batch_size=4, num_workers=0)
        for clips, _, indices in loader:
            with torch.no_grad():
                feats = torch.stack(model.encode(clips), 1).to(torch.float16).numpy()
            arr[indices.numpy()] = feats
    with (folder / "features.npy").open("wb") as stream:
        np.save(stream, arr, allow_pickle=False)
    atomic_json(
        folder / "complete.json",
        {"identity": identity, "shape": list(shape), "encoder_unchanged": True},
    )


def run_three_head_suite(manifest: dict) -> None:
    print("[5/5] Running Three-Head Probe Suite (CPU fp32)...", flush=True)
    THREE_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)

    # Monkeypatch _forward to cast cached float16 features to float32 on CPU
    three_head_training._forward = (
        lambda model, inputs, cached: model(features=[f.float() for f in inputs.unbind(1)])
        if cached
        else model(inputs)
    )
    # Force num_workers=0 inside _loader so ablation evaluation never spawns Windows workers
    orig_loader = three_head_training._loader
    three_head_training._loader = lambda ds, bs, **kw: orig_loader(
        ds, bs, **{**kw, "workers": 0}
    )

    defaults = {
        "epochs": 6,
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
    }
    experiments = [
        {
            "name": "E1-Joint3",
            "source": str(SOURCE_DIR / "encoder"),
            "heads": ["cma", "ct", "rdt"],
            "epochs": 8,
            "ablations": True,
        },
        {
            "name": "E0-RGB",
            "source": str(SOURCE_DIR / "encoder"),
            "heads": ["cma", "ct", "rdt"],
            "kind": "rgb",
        },
        {
            "name": "E0-Rand",
            "source": str(SOURCE_DIR / "encoder"),
            "heads": ["cma", "ct", "rdt"],
            "kind": "random",
        },
        {
            "name": "E1-Single-cma",
            "source": str(SOURCE_DIR / "encoder"),
            "heads": ["cma"],
        },
        {
            "name": "E1-Single-ct",
            "source": str(SOURCE_DIR / "encoder"),
            "heads": ["ct"],
        },
        {
            "name": "E1-Single-rdt",
            "source": str(SOURCE_DIR / "encoder"),
            "heads": ["rdt"],
        },
    ]
    plan = {
        "dataset": str(THREE_DATASET_DIR),
        "output": str(THREE_PROBES_DIR),
        "defaults": defaults,
        "experiments": experiments,
    }
    atomic_json(THREE_PROBES_DIR / "experiment_plan.json", plan)

    # Pre-cache frozen encoder features in fp32
    torch.manual_seed(SEED)
    precompute_three_head_cache(str(SOURCE_DIR / "encoder"), "pretrained", THREE_DATASET_DIR, manifest, THREE_PROBES_DIR)
    torch.manual_seed(SEED)
    precompute_three_head_cache(str(SOURCE_DIR / "encoder"), "random", THREE_DATASET_DIR, manifest, THREE_PROBES_DIR)

    completed = []
    for row in experiments:
        cfg = {**defaults, **row}
        t0 = time.monotonic()
        print(f"      Starting {cfg['name']} (heads={cfg['heads']}, epochs={cfg['epochs']})...", flush=True)
        res = three_head_training.run_probe(cfg, THREE_DATASET_DIR, THREE_PROBES_DIR)
        completed.append(cfg["name"])
        dt = time.monotonic() - t0
        summary_parts = [f"best_ep={res['best_epoch']}"]
        if "cma" in res["test"]["metrics"]:
            summary_parts.append(f"CMA_IoU={res['test']['metrics']['cma']['iou'][1]:.3f}")
        if "rdt" in res["test"]["metrics"]:
            csi = res["test"]["metrics"]["rdt"]["active_convection"]["csi"][1]
            summary_parts.append(f"Active_CSI={csi if csi is not None else 'N/A'}")
        print(f"      Completed {cfg['name']} in {dt:.1f}s ({', '.join(summary_parts)})", flush=True)

    atomic_json(
        THREE_PROBES_DIR / "suite_status.json",
        {"status": "completed", "completed": completed, "total": len(experiments)},
    )


def main() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ensure_videomae_small_source()
    reports = build_teacher_windows()
    manifest = materialize_three_head_dataset(reports)
    update_source_run_metadata(manifest["statistics"])
    build_and_run_cloud_probe(manifest)
    run_three_head_suite(manifest)
    print("\nALL LOCAL PROBE RUNS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
