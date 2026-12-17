#!/usr/bin/env python3
"""Diagnostic No-Backbone / Raw-Pixel-Patch controls (ZERO VideoMAE encoder!).

Tests how much of the 3-head segmentation (CMA, CT, RDT) can be solved by the
decoder alone when VideoMAE is completely removed and replaced with raw normalized
SEVIRI radiances reshaped into the exact (D, 8, 14, 14) tensor geometry:

1. NoBackbone-RawAvg7-FPN:
   AvgPool3d(2, 16, 16) -> (7, 8, 14, 14) fed directly into LightweightFPN3D(dim=7).
   Tests what the legacy FPN achieves purely from the 7 patch-averaged temperatures.

2. NoBackbone-RawSub4x4-SubPatch:
   AvgPool3d(1, 4, 4) -> (7, 16, 56, 56) -> deterministic channel-pack (2x4x4) ->
   (224, 8, 14, 14) fed directly into SubPatchFPN3D(dim=224).
   Tests what the Sub-Patch 3D decoder achieves directly from raw 4-px SEVIRI pixels
   with ZERO Transformer backbone.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "CMA_original")]

from emma_gpm.rdt.storage import atomic_json
from emma_gpm.seviri_clips import normalize_seviri_clip
from emma_gpm.subpatch_probe import SubPatchFPN3D, pixel_shuffle_3d, _icnr_init_conv3d
from emma_gpm.three_head_data import CLASS_NAMES
from emma_gpm.three_head_model import LightweightFPN3D, SegmentationMetrics, class_weights, probe_loss
from emma_gpm.three_head_training import ProbeDataset, _loader

OUT_ROOT = ROOT / "results" / "local_probe_loki"
DATASET_DIR = OUT_ROOT / "three_head_dataset"
LEGACY_PROBES_DIR = OUT_ROOT / "three_head_probes"
SUBPATCH_DIR = OUT_ROOT / "three_head_probes_subpatch"
NOBACKBONE_DIR = OUT_ROOT / "three_head_probes_nobackbone"
GALLERY_DIR = LEGACY_PROBES_DIR / "extended_video_gallery"
VIDEOS_DIR = NOBACKBONE_DIR / "videos"

SEED = 20261109


def atomic_torch(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".pt.part")
    torch.save(payload, tmp)
    tmp.replace(path)


def extract_raw_avg7(clips_b_t_c_h_w: torch.Tensor) -> torch.Tensor:
    """(B, 16, 7, 224, 224) -> (B, 7, 8, 14, 14) via exact tubelet average pooling."""
    x = clips_b_t_c_h_w.permute(0, 2, 1, 3, 4).contiguous()  # (B, 7, 16, 224, 224)
    return F.avg_pool3d(x, kernel_size=(2, 16, 16), stride=(2, 16, 16))


def extract_raw_sub4x4(clips_b_t_c_h_w: torch.Tensor) -> torch.Tensor:
    """(B, 16, 7, 224, 224) -> (B, 224, 8, 14, 14) via 4x4 spatial avg + exact (2,4,4) pack."""
    x = clips_b_t_c_h_w.permute(0, 2, 1, 3, 4).contiguous()  # (B, 7, 16, 224, 224)
    x = F.avg_pool3d(x, kernel_size=(1, 4, 4), stride=(1, 4, 4))  # (B, 7, 16, 56, 56)
    b, c, t, h, w = x.shape  # c=7, t=16, h=56, w=56
    # Pack (rt=2, rh=4, rw=4) into channels -> 7 * 2 * 4 * 4 = 224 channels on (8, 14, 14)
    return (
        x.view(b, c, t // 2, 2, h // 4, 4, w // 4, 4)
        .permute(0, 1, 3, 5, 7, 2, 4, 6)
        .contiguous()
        .view(b, c * 2 * 4 * 4, t // 2, h // 4, w // 4)
    )


class NoBackboneLegacyFPN(nn.Module):
    """Exact LightweightFPN3D + hierarchical 3-head decoder with ZERO backbone."""

    def __init__(self, in_dim: int, width: int = 128):
        super().__init__()
        self.head_names = ("cma", "ct", "rdt")
        self.fpn = LightweightFPN3D(in_dim, width=width)
        self.heads = nn.ModuleDict()
        for name in self.head_names:
            cond = int(name in ("ct", "rdt")) + 5 * int(name == "rdt")
            self.heads[name] = nn.Conv3d(width + cond, 1 if name == "cma" else 5, 1)

    def forward(self, raw_grid: torch.Tensor) -> dict[str, torch.Tensor]:
        shared = self.fpn([raw_grid, raw_grid, raw_grid, raw_grid])
        size = (16, 224, 224)
        output: dict[str, torch.Tensor] = {}
        for head in self.head_names:
            layer = self.heads[head]
            ch = shared.shape[1]
            proj = F.conv3d(shared, layer.weight[:, :ch], layer.bias)
            output[head] = F.interpolate(proj, size=size, mode="trilinear", align_corners=False)
            parts = []
            if head in ("ct", "rdt"):
                parts.append(output["cma"].sigmoid())
            if head == "rdt":
                parts.append(output["ct"].softmax(1))
            if parts:
                output[head] = output[head] + F.conv3d(torch.cat(parts, dim=1), layer.weight[:, ch:])
        return output


class NoBackboneSubPatch(nn.Module):
    """Exact SubPatchFPN3D + sub-pixel hierarchical 3-head decoder with ZERO backbone."""

    def __init__(self, in_dim: int, out_channels: int = 48):
        super().__init__()
        self.head_names = ("cma", "ct", "rdt")
        self.fpn = SubPatchFPN3D(in_dim, out_channels=out_channels)
        self.heads = nn.ModuleDict()
        self.cond_heads = nn.ModuleDict()
        for name in self.head_names:
            n_out = 1 if name == "cma" else 5
            proj = nn.Conv3d(out_channels, n_out * 4, kernel_size=1)
            _icnr_init_conv3d(proj, factor=4)
            self.heads[name] = proj
            cond_ch = int(name in ("ct", "rdt")) + 5 * int(name == "rdt")
            if cond_ch > 0:
                cl = nn.Conv3d(cond_ch, n_out, kernel_size=1, bias=False)
                nn.init.zeros_(cl.weight)
                self.cond_heads[name] = cl

    def forward(self, raw_grid: torch.Tensor) -> dict[str, torch.Tensor]:
        shared = self.fpn([raw_grid, raw_grid, raw_grid, raw_grid])
        output: dict[str, torch.Tensor] = {}
        for head in self.head_names:
            logits = pixel_shuffle_3d(self.heads[head](shared), 1, 2, 2)
            parts = []
            if head in ("ct", "rdt"):
                parts.append(output["cma"].sigmoid())
            if head == "rdt":
                parts.append(output["ct"].softmax(1))
            if parts and head in self.cond_heads:
                logits = logits + self.cond_heads[head](torch.cat(parts, dim=1))
            output[head] = logits
        return output


def precompute_raw_features(manifest: dict, mode: str) -> np.ndarray:
    """Compute raw non-neural SEVIRI features for all 24 dataset clips (0.1s)."""
    mean_k = float(manifest["statistics"]["global_mean_k"])
    std_k = float(manifest["statistics"]["global_std_k"])
    out_list = []
    for s in manifest["samples"]:
        raw = np.load(DATASET_DIR / s["clip"])
        norm = normalize_seviri_clip(raw, mean_k, std_k).astype(np.float32, copy=False)
        t = torch.from_numpy(norm).unsqueeze(0)
        feat = extract_raw_avg7(t) if mode == "avg7" else extract_raw_sub4x4(t)
        out_list.append(feat[0].numpy())
    return np.stack(out_list, axis=0)  # (24, D, 8, 14, 14)


def evaluate_nobackbone(model, loader, weights, collect_examples: bool = False):
    model.eval()
    totals: dict[str, float] = {}
    samples = 0
    metrics = {head: SegmentationMetrics(2 if head == "cma" else 5) for head in model.head_names}
    examples = {}
    with torch.no_grad():
        for inputs, labels, indices in loader:
            outputs = model(inputs.float())
            loss, terms = probe_loss(outputs, labels, rdt_class_weights=weights, nesting_weight=0.1)
            samples += len(inputs)
            for k, v in {"total": loss, **terms}.items():
                totals[k] = totals.get(k, 0.0) + float(v) * len(inputs)
            for head, logits in outputs.items():
                metrics[head].update(logits, labels[head], convective=(head == "rdt"))
            if collect_examples:
                for i, idx in enumerate(indices):
                    examples[int(idx)] = {
                        **{f"target_{k}": labels[k][i].cpu().numpy() for k in labels},
                        **{
                            f"prediction_{k}": (
                                (v[i, 0] >= 0).to(torch.uint8).cpu().numpy()
                                if k == "cma"
                                else v[i].argmax(0).to(torch.uint8).cpu().numpy()
                            )
                            for k, v in outputs.items()
                        },
                    }
    return (
        {
            "samples": samples,
            "losses": {k: v / samples for k, v in totals.items()},
            "metrics": {head: acc.result(convective=head == "rdt") for head, acc in metrics.items()},
        },
        examples,
    )


def train_nobackbone(name: str, mode: str, decoder_kind: str, manifest: dict, epochs: int) -> dict:
    run_dir = NOBACKBONE_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing.get("epochs") == epochs:
            print(f"Reusing completed {name} ({epochs} epochs)", flush=True)
            return existing

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    raw_feats = precompute_raw_features(manifest, mode)
    in_dim = int(raw_feats.shape[1])
    model = NoBackboneLegacyFPN(in_dim) if decoder_kind == "legacy" else NoBackboneSubPatch(in_dim)
    n_params = sum(p.numel() for p in model.parameters())

    print(f"\n{'='*72}", flush=True)
    print(f"NO-BACKBONE CONTROL: {name} (mode={mode}, in_dim={in_dim}, decoder={decoder_kind}, params={n_params:,})", flush=True)
    print(f"{'='*72}", flush=True)

    datasets = {
        split: ProbeDataset(DATASET_DIR, manifest, split, features=raw_feats)
        for split in ("train", "validation", "test")
    }
    loaders = {
        split: _loader(ds, batch_size=6, training=(split == "train"), seed=SEED, workers=0)
        for split, ds in datasets.items()
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(e, epochs) / epochs))
    )
    weights = class_weights(manifest["support"]["train"]["rdt"])

    history = []
    best_loss = float("inf")
    best_epoch = 0
    t_all = time.monotonic()

    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()
        model.train()
        totals: dict[str, float] = {}
        samples = 0
        for inputs, labels, _ in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs.float())
            loss, terms = probe_loss(outputs, labels, rdt_class_weights=weights, nesting_weight=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            samples += len(inputs)
            for k, v in {"total": loss, **terms}.items():
                totals[k] = totals.get(k, 0.0) + float(v.detach()) * len(inputs)

        val_report, _ = evaluate_nobackbone(model, loaders["validation"], weights)
        score = val_report["losses"]["total"]
        if score < best_loss:
            best_loss = score
            best_epoch = epoch
            atomic_torch(run_dir / "model_best.pt", {"epoch": epoch, "val_loss": score, "state_dict": model.state_dict()})

        history.append({"epoch": epoch, "train": {k: v / samples for k, v in totals.items()}, "validation": val_report})
        scheduler.step()

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"  Ep {epoch:03d}/{epochs} | train={totals['total']/samples:.4f} | "
                f"val={score:.4f} (CMA={val_report['losses']['cma']:.3f}, CT={val_report['losses']['ct']:.3f}, RDT={val_report['losses']['rdt']:.3f}) | "
                f"best={best_loss:.4f}@ep{best_epoch} | {time.monotonic() - t0:.1f}s",
                flush=True,
            )

    best_ckpt = torch.load(run_dir / "model_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"], strict=True)
    test_report, examples = evaluate_nobackbone(model, loaders["test"], weights, collect_examples=True)
    for idx, payload in examples.items():
        np.savez_compressed(run_dir / f"example_{idx:05d}.npz", **payload)

    atomic_json(run_dir / "history.json", history)
    result = {
        "name": name,
        "mode": mode,
        "decoder_kind": decoder_kind,
        "in_dim": in_dim,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "parameters": n_params,
        "elapsed_seconds": time.monotonic() - t_all,
        "test": test_report,
    }
    atomic_json(result_path, result)
    print(
        f"COMPLETED {name} in {(time.monotonic()-t_all)/60:.1f} min | best_ep={best_epoch} | "
        f"6-clip CMA={test_report['metrics']['cma']['iou'][1]:.3f} | "
        f"Cirrus={test_report['metrics']['ct']['iou'][4]:.3f} | "
        f"ActCSI={test_report['metrics']['rdt']['active_convection']['csi'][1]:.3f} | "
        f"OT={test_report['metrics']['rdt']['iou'][4]:.3f}",
        flush=True,
    )
    return result


def infer_extra(specs: list[tuple[str, str, str]], stats: dict) -> None:
    gallery = json.loads((GALLERY_DIR / "gallery_manifest.json").read_text())["clips"]
    extra = [c for c in gallery if c["source_kind"] == "extra_test"]
    mean_k, std_k = float(stats["global_mean_k"]), float(stats["global_std_k"])

    for name, mode, decoder_kind in specs:
        out_dir = NOBACKBONE_DIR / name / "extra_predictions"
        out_dir.mkdir(parents=True, exist_ok=True)
        in_dim = 7 if mode == "avg7" else 224
        model = NoBackboneLegacyFPN(in_dim) if decoder_kind == "legacy" else NoBackboneSubPatch(in_dim)
        ckpt = torch.load(NOBACKBONE_DIR / name / "model_best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        with torch.no_grad():
            for c in extra:
                raw = np.load(c["clip_abs"])
                norm = normalize_seviri_clip(raw, mean_k, std_k).astype(np.float32, copy=False)
                t = torch.from_numpy(norm).unsqueeze(0)
                feat = extract_raw_avg7(t) if mode == "avg7" else extract_raw_sub4x4(t)
                outputs = model(feat)
                preds = {
                    f"prediction_{k}": (
                        (v[0, 0] >= 0).to(torch.uint8).cpu().numpy()
                        if k == "cma"
                        else v[0].argmax(0).to(torch.uint8).cpu().numpy()
                    )
                    for k, v in outputs.items()
                }
                with np.load(c["targets_abs"]) as tgt:
                    payload = {
                        "target_cma": tgt["target_cma"],
                        "target_ct": tgt["target_ct"],
                        "target_rdt": tgt["target_rdt"],
                        **preds,
                    }
                np.savez_compressed(out_dir / f"{c['id']}.npz", **payload)
    print("Completed extra 9-clip inference for all No-Backbone controls.", flush=True)


def _load_any(clip_meta: dict, root_kind: str, model_name: str) -> dict[str, np.ndarray]:
    if root_kind == "legacy":
        p = LEGACY_PROBES_DIR / model_name / f"example_{clip_meta['orig_index']:05d}.npz" if clip_meta["source_kind"] == "core_test" else GALLERY_DIR / "predictions" / model_name / f"{clip_meta['id']}.npz"
    elif root_kind == "subpatch":
        p = SUBPATCH_DIR / model_name / f"example_{clip_meta['orig_index']:05d}.npz" if clip_meta["source_kind"] == "core_test" else SUBPATCH_DIR / model_name / "extra_predictions" / f"{clip_meta['id']}.npz"
    else:
        p = NOBACKBONE_DIR / model_name / f"example_{clip_meta['orig_index']:05d}.npz" if clip_meta["source_kind"] == "core_test" else NOBACKBONE_DIR / model_name / "extra_predictions" / f"{clip_meta['id']}.npz"
    with np.load(p) as arc:
        return {k: arc[k] for k in arc.files}


def evaluate_15_clip_comparison():
    gallery = json.loads((GALLERY_DIR / "gallery_manifest.json").read_text())["clips"]
    rows = [
        ("Leonardo 10K   · Legacy FPN", "legacy", "Compare-Base-10K-spaced"),
        ("Leonardo 131K  · Legacy FPN", "legacy", "Compare-Base-131K-future"),
        ("Random Small   · Legacy FPN", "legacy", "E0-Rand"),
        ("NO-BACKBONE    · RawAvg7 + FPN", "nobackbone", "NoBackbone-RawAvg7-FPN"),
        ("Leonardo 10K   · SubPatch 3D", "subpatch", "SubPatch-Base-10K-spaced"),
        ("Random Small   · SubPatch 3D", "subpatch", "SubPatch-Rand"),
        ("NO-BACKBONE    · RawSub4x4 + SP", "nobackbone", "NoBackbone-RawSub4x4-SubPatch"),
    ]
    summary = {}
    print("\n=== 15-CLIP HELD-OUT COMPARISON: WITH VIDEOMAE vs ZERO BACKBONE (RAW SEVIRI PIXELS) ===")
    for label, rkind, mname in rows:
        tp = {k: 0 for k in ("cma", "low", "mid", "high", "cir", "act", "ot")}
        fp, fn = dict(tp), dict(tp)
        for c in gallery:
            arc = _load_any(c, rkind, mname)
            v = arc["target_cma"] != 255
            tc, pc = arc["target_cma"][v], arc["prediction_cma"][v]
            tp["cma"] += int(((tc == 1) & (pc == 1)).sum()); fp["cma"] += int(((tc != 1) & (pc == 1)).sum()); fn["cma"] += int(((tc == 1) & (pc != 1)).sum())
            v = arc["target_ct"] != 255
            tt, pt = arc["target_ct"][v], arc["prediction_ct"][v]
            for key, cid in (("low", 1), ("mid", 2), ("high", 3), ("cir", 4)):
                tp[key] += int(((tt == cid) & (pt == cid)).sum()); fp[key] += int(((tt != cid) & (pt == cid)).sum()); fn[key] += int(((tt == cid) & (pt != cid)).sum())
            v = arc["target_rdt"] != 255
            tr, pr = arc["target_rdt"][v], arc["prediction_rdt"][v]
            ta, pa = (tr >= 2) & (tr <= 4), (pr >= 2) & (pr <= 4)
            tp["act"] += int((ta & pa).sum()); fp["act"] += int(((~ta) & pa).sum()); fn["act"] += int((ta & (~pa)).sum())
            tp["ot"] += int(((tr == 4) & (pr == 4)).sum()); fp["ot"] += int(((tr != 4) & (pr == 4)).sum()); fn["ot"] += int(((tr == 4) & (pr != 4)).sum())
        sc = {k: (tp[k] / (tp[k] + fp[k] + fn[k]) if (tp[k] + fp[k] + fn[k]) else 0.0) for k in tp}
        summary[label] = sc
        print(
            f"  {label:32s} | CMA={sc['cma']:.3f} | Low={sc['low']:.3f} | Mid={sc['mid']:.3f} | "
            f"High={sc['high']:.3f} | Cirrus={sc['cir']:.3f} | ActCSI={sc['act']:.3f} | OT={sc['ot']:.3f}",
            flush=True,
        )
    atomic_json(NOBACKBONE_DIR / "comparison_nobackbone_15clips.json", summary)


def render_nobackbone_videos():
    from scripts.build_extended_test_videos import render_comparison_video

    gallery = json.loads((GALLERY_DIR / "gallery_manifest.json").read_text())["clips"]
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nRendering No-Backbone vs VideoMAE comparison MP4 videos ({len(gallery)} clips)...", flush=True)

    html = [
        '<!DOCTYPE html><html lang="it"><head><meta charset="utf-8"><title>Controllo Zero-Backbone vs VideoMAE</title>'
        '<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1240px;margin:24px auto;padding:0 16px;color:#0f172a;}</style></head><body>'
        '<h1>Controllo Zero-Backbone (Pixel Grezzi SEVIRI) vs VideoMAE Leonardo (15 Clip Held-Out)</h1>'
        '<p>Confronto diretto: <b>Leonardo 10K (VideoMAE congelato)</b> vs <b>No-Backbone RawAvg7 (solo FPN)</b> vs <b>No-Backbone RawSub4x4 (solo Sub-Patch 3D, zero Transformer)</b>.</p>'
    ]
    for idx, meta in enumerate(gallery, 1):
        clip_raw = np.load(meta["clip_abs"], mmap_mode="r")
        p_leo = _load_any(meta, "subpatch", "SubPatch-Base-10K-spaced")
        p_avg7 = _load_any(meta, "nobackbone", "NoBackbone-RawAvg7-FPN")
        p_sub4 = _load_any(meta, "nobackbone", "NoBackbone-RawSub4x4-SubPatch")
        out_mp4 = VIDEOS_DIR / f"vid_nobackbone_{meta['id']}.mp4"
        render_comparison_video(
            clip_raw, meta,
            [
                ("Leonardo 10K (VideoMAE+SP)", p_leo, "#047857"),
                ("NO-BACKBONE RawAvg7 (FPN)", p_avg7, "#d97706"),
                ("NO-BACKBONE RawSub4x4 (SP)", p_sub4, "#dc2626"),
            ],
            out_mp4,
            subtitle_tag="Ablazione Zero-Backbone: VideoMAE Leonardo vs Soli Pixel Grezzi SEVIRI",
        )
        loc = f"lat {meta['center_lat']:.1f}°, lon {meta['center_lon']:.1f}°"
        html.append(
            f"<div style='margin:20px 0 6px 0;padding:8px 12px;background:#f8fafc;border-left:4px solid #dc2626;'>"
            f"<strong>Clip {idx:02d}/{len(gallery)} · {meta['id']}</strong> — {meta['period_label']} ({loc}) · <b>{meta.get('regime_note', '')}</b></div>"
            f"<video controls loop muted playsinline preload='metadata' style='width:100%;max-width:1180px;border:1px solid #cbd5e1;border-radius:6px;'>"
            f"<source src='{out_mp4.name}' type='video/mp4'></video>"
        )
        print(f"  [{idx:02d}/{len(gallery)}] Rendered {out_mp4.name}", flush=True)

    html.append("</body></html>")
    (VIDEOS_DIR / "gallery_nobackbone.html").write_text("\n".join(html), encoding="utf-8")
    print(f"Saved gallery: {VIDEOS_DIR / 'gallery_nobackbone.html'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    torch.set_num_threads(6)
    os.environ["OMP_NUM_THREADS"] = "6"
    os.environ["MKL_NUM_THREADS"] = "6"

    manifest = json.loads((DATASET_DIR / "manifest.json").read_text())
    specs = [
        ("NoBackbone-RawAvg7-FPN", "avg7", "legacy"),
        ("NoBackbone-RawSub4x4-SubPatch", "sub4x4", "subpatch"),
    ]
    for name, mode, dkind in specs:
        train_nobackbone(name, mode, dkind, manifest, epochs=args.epochs)

    infer_extra(specs, manifest["statistics"])
    evaluate_15_clip_comparison()
    render_nobackbone_videos()
    print("\nNO-BACKBONE DIAGNOSTIC EXPERIMENT COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
