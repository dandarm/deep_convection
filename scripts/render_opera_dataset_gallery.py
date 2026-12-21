"""Render interactive Before/After + Dataset v1 gallery (zero external JS deps)."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
import xarray as xr

from emma_gpm.opera_dataset import (
    OPERA_CELL_M,
    OPERA_LAEA_PROJ4,
    STATUS_ANOMALOUS_MASKED,
    STATUS_BORDER_UNDETECT_MASKED,
    STATUS_CLUTTER_MASKED,
    STATUS_DETECTED_VALID,
    STATUS_LOW_QI_MASKED,
    STATUS_NODATA,
    STATUS_UNDETECT_VALID,
    intensity_smoothstep,
    precompute_crop_opera_subgrid,
    read_opera_h5,
)
from emma_gpm.seviri_clips import SeviriZarrClipReader


DEFAULT_DATASET_DIR = Path(
    r"E:\Datasets\Deep_convection\processed\opera_seviri_dataset_v1_20261220"
)
DEFAULT_SEVIRI_ROOT = Path(r"E:\Datasets\MSG-SEVIRI")

STATUS_COLORS = ListedColormap(
    [
        "#334155",  # 0 nodata
        "#e2e8f0",  # 1 undetect_valid
        "#059669",  # 2 detected_valid
        "#f59e0b",  # 3 low_qi_masked
        "#dc2626",  # 4 clutter_masked
        "#a855f7",  # 5 anomalous_masked
        "#64748b",  # 6 border_undetect_masked
    ]
)
STATUS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], 7)

DBZH_COLORS = ListedColormap(
    [
        "#64d2ff", "#00a6fb", "#00d26a", "#22b14c", "#b5e61d",
        "#fff200", "#ff9f1c", "#ff5400", "#d90429", "#b5179e", "#e0aaff",
    ]
)
DBZH_BOUNDS = [0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 95]
DBZH_NORM = BoundaryNorm(DBZH_BOUNDS, len(DBZH_BOUNDS) - 1, clip=True)

# Full realistic WV 6.2 - IR 10.8 BTD scale mapped to vmin=-25 K, vmax=+3 K (span 28 K):
# -25 K (0.00): clear sky / low clouds (deep slate/navy)
# -15 K (0.36): lower/mid cloud decks (steel blue)
#  -8 K (0.61): upper cloud shields (cyan / light gray)
#  -3 K (0.79): deep cold anvil edge (white)
#  +3 K (1.00): overshooting tops / WV warmer than IR (orange -> red)
BTD_VMIN = -25.0
BTD_VMAX = 3.0
BTD_CMAP = LinearSegmentedColormap.from_list(
    "btd_full",
    [
        (0.00, "#0f172a"),
        (0.36, "#3b6ea5"),
        (0.61, "#94c5d8"),
        (0.79, "#f8fafc"),
        (0.89, "#fb923c"),
        (1.00, "#b91c1c"),
    ],
)
SOFT_CMAP = LinearSegmentedColormap.from_list(
    "soft_conv",
    [(0.0, "#facc15"), (0.5, "#f97316"), (1.0, "#dc2626")],
)


def _make_soft_cmap():
    cdict = {
        "red":   [(0.0, 0.98, 0.98), (0.5, 0.98, 0.98), (1.0, 0.86, 0.86)],
        "green": [(0.0, 0.85, 0.85), (0.5, 0.45, 0.45), (1.0, 0.12, 0.12)],
        "blue":  [(0.0, 0.10, 0.10), (0.5, 0.08, 0.08), (1.0, 0.12, 0.12)],
        "alpha": [(0.0, 0.00, 0.00), (0.05, 0.45, 0.45), (0.5, 0.72, 0.72), (1.0, 0.92, 0.92)],
    }
    return LinearSegmentedColormap("soft_alpha", cdict)


SOFT_ALPHA_CMAP = _make_soft_cmap()


def render_clutter_overview(dataset_dir: Path, out_png: Path) -> None:
    with np.load(dataset_dir / "clutter_map_train_only.npz") as d:
        cm = np.asarray(d["clutter_mask"], dtype=bool)
        r45 = np.asarray(d["rate_ge45"], dtype=np.float32)
        rst = np.asarray(d["rate_stuck40"], dtype=np.float32)
        nobs = np.asarray(d["n_obs"], dtype=np.int32)

    active = nobs >= 20
    # Alps zoom box in native OPERA LAEA pixel coordinates
    tr = Transformer.from_crs("EPSG:4326", CRS.from_proj4(OPERA_LAEA_PROJ4), always_xy=True)
    xs, ys = tr.transform([5.5, 12.0, 5.5, 12.0], [44.5, 44.5, 48.5, 48.5])
    ar0 = max(0, int(np.floor(-max(ys) / OPERA_CELL_M)))
    ar1 = min(cm.shape[0], int(np.ceil(-min(ys) / OPERA_CELL_M)))
    ac0 = max(0, int(np.floor(min(xs) / OPERA_CELL_M)))
    ac1 = min(cm.shape[1], int(np.ceil(max(xs) / OPERA_CELL_M)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), facecolor="#f8fafc")
    specs = [
        (r45 * 100.0, "Frequenza DBZH ≥ 45 dBZ (%)", "magma", Normalize(0, 2.0), "Full EU"),
        (rst * 100.0, "Frequenza stuck ≥ 40 dBZ (%)", "inferno", Normalize(0, 0.8), "Full EU"),
        (cm.astype(np.float32), "Mappa Clutter QC (rosso = mascherato)", ListedColormap(["#e2e8f0", "#dc2626"]), BoundaryNorm([-0.5, 0.5, 1.5], 2), "Full EU"),
    ]
    for col, (arr, title, cmap, norm, _) in enumerate(specs):
        ax = axes[0, col]
        masked = np.where(active, arr, np.nan)
        im = ax.imshow(masked[150:1950, 150:1750], origin="upper", interpolation="nearest", cmap=cmap, norm=norm)
        ax.set_facecolor("#1e293b")
        ax.set_title(f"{title}\nDominio europeo (solo Train)", fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.set_xticks([]); ax.set_yticks([])
        if col < 2:
            fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)

        axz = axes[1, col]
        imz = axz.imshow(masked[ar0:ar1, ac0:ac1], origin="upper", interpolation="nearest", cmap=cmap, norm=norm)
        axz.set_facecolor("#1e293b")
        axz.set_title(f"Zoom Alpi (44.5–48.5°N, 5.5–12.0°E)", fontsize=10, color="#334155")
        axz.set_xticks([]); axz.set_yticks([])
        if col < 2:
            fig.colorbar(imz, ax=axz, fraction=0.042, pad=0.02)

    n_clut = int(cm.sum())
    n_act = int(active.sum())
    fig.suptitle(
        f"Mappa climatologica di clutter stazionario (Train-only) — {n_clut:,} pixel mascherati su {n_act:,} attivi ({100*n_clut/max(n_act,1):.3f}%)",
        fontsize=13, fontweight="bold", color="#0f172a", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _load_continuous_postqc_dbzh(
    rtimes: list[str],
    opera_root: Path,
    sub_map: dict,
    clutter_mask: np.ndarray,
    *,
    qi_floor: float = 0.05,
) -> np.ndarray | None:
    """Build continuous 3x3 max DBZH (post-clutter, QI > qi_floor, <=75 dBZ) without QI<=0.2 holes."""
    r0, r1, c0, c1 = sub_map["bounds"]
    if r1 <= r0 or c1 <= c0:
        return None
    crop_h, crop_w = sub_map["crop_shape"]
    sub_k = sub_map["inside"].shape[2] * sub_map["inside"].shape[3]
    inside_f = sub_map["inside"].reshape(crop_h, crop_w, sub_k)
    rr_f = sub_map["rr_rel"].reshape(crop_h, crop_w, sub_k)
    cc_f = sub_map["cc_rel"].reshape(crop_h, crop_w, sub_k)
    cm_sub = clutter_mask[r0:r1, c0:c1]

    out = np.full((len(rtimes), crop_h, crop_w), np.nan, dtype=np.float32)
    for ti, ts in enumerate(rtimes):
        h5p = opera_root / ts[:4] / ts[4:6] / ts[6:8] / "OPERA" / "COMP" / f"OPERA@{ts}@0@DBZH_QIND.h5"
        if not h5p.exists():
            continue
        fr = read_opera_h5(h5p, bounds=(r0, r1, c0, c1))
        ok2 = (
            fr.is_detected
            & (~fr.is_nodata)
            & (~cm_sub)
            & np.isfinite(fr.dbzh)
            & (fr.dbzh >= -32.0)
            & (fr.dbzh <= 75.0)
            & fr.qi_valid
            & np.isfinite(fr.qi)
            & (fr.qi > qi_floor)
        )
        z2 = np.where(ok2, fr.dbzh, -999.0)
        z_sub = np.where(inside_f, z2[rr_f, cc_f], -999.0)
        zmax = z_sub.max(axis=-1)
        out[ti] = np.where(zmax > -500.0, zmax, np.nan)
    return out


def render_clip_frames(
    row: pd.Series,
    dataset_dir: Path,
    reader: SeviriZarrClipReader,
    geom_4ch: np.ndarray,
    clip_out_dir: Path,
    *,
    is_diagnostic: bool,
    opera_root: Path | None = None,
    sub_map: dict | None = None,
    clutter_mask: np.ndarray | None = None,
    ffmpeg_bin: str | None = None,
) -> list[str]:
    clip_out_dir.mkdir(parents=True, exist_ok=True)
    clip = reader.load(
        row["start_time"],
        origin_y=int(row["origin_y_native"]),
        origin_x=int(row["origin_x_native"]),
    )
    y0, x0 = int(row["y_nu0"]), int(row["x_wl0"])
    cs = clip.shape[-1]
    dp_y = float(np.nanmedian(geom_4ch[0, y0 : y0 + cs, x0 : x0 + cs]))
    dp_x = float(np.nanmedian(geom_4ch[1, y0 : y0 + cs, x0 : x0 + cs]))
    # Parallax arrow for a 12 km deep convective anvil
    arr_dy = dp_y * 12.0
    arr_dx = dp_x * 12.0

    with np.load(dataset_dir / str(row["target_relpath"])) as td:
        ridx = np.asarray(td["radar_frame_indices"], dtype=np.int64)
        rtimes = [str(x) for x in td["radar_times"]]
        valid = np.asarray(td["valid_mask"], dtype=bool)
        status = np.asarray(td["status"], dtype=np.uint8)
        zmax = np.asarray(td["z_max_dbz"], dtype=np.float32)
        legacy_d = np.asarray(td["legacy_mask_d"], dtype=bool) if "legacy_mask_d" in td else None
        raw_z = np.asarray(td["raw_z_center"], dtype=np.float32) if "raw_z_center" in td else None

    cont_dbzh = None
    if opera_root is not None and sub_map is not None and clutter_mask is not None:
        cont_dbzh = _load_continuous_postqc_dbzh(rtimes, opera_root, sub_map, clutter_mask, qi_floor=0.05)

    frame_names: list[str] = []
    for i, t_s in enumerate(ridx):
        ir = clip[t_s, 4]
        wv = clip[t_s, 0]
        btd = wv - ir
        ts_lbl = rtimes[i]
        ts_fmt = f"{ts_lbl[:4]}-{ts_lbl[4:6]}-{ts_lbl[6:8]} {ts_lbl[9:11]}:{ts_lbl[11:13]} UTC"

        fig, axes = plt.subplots(1, 4, figsize=(19.2, 5.4), facecolor="#f8fafc")

        v_z = valid[i] & np.isfinite(zmax[i])
        soft_loc = np.zeros_like(zmax[i], dtype=np.float32)
        if v_z.any():
            soft_loc[v_z] = intensity_smoothstep(zmax[i][v_z], low_dbz=35.0, high_dbz=50.0)
        c40 = v_z & (zmax[i] >= 40.0)
        soft_show = np.where(v_z & (soft_loc > 0.02), soft_loc, np.nan)
        soft_hi = v_z & (zmax[i] >= 35.0)
        n_c40 = int(c40.sum())

        # Panel 1 (ALWAYS): IR 10.8 (205-285 K) + full unfragmented local intensity 35-50 dBZ (soft_local)
        ax0 = axes[0]
        ax0.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285)
        ax0.imshow(soft_show, origin="upper", interpolation="nearest", cmap=SOFT_ALPHA_CMAP, vmin=0.0, vmax=1.0)
        sm_soft = plt.cm.ScalarMappable(cmap=SOFT_CMAP, norm=Normalize(0.0, 1.0))
        sm_soft.set_array([])
        cbar0 = fig.colorbar(sm_soft, ax=ax0, fraction=0.044, pad=0.025, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
        cbar0.ax.set_yticklabels(["≤35", "~40", "42.5", "~45", "≥50"])
        cbar0.ax.tick_params(labelsize=7.5)
        cbar0.set_label("dBZ eq. (soft_local)", fontsize=7.5, labelpad=2)
        if c40.any():
            ax0.contour(c40.astype(float), levels=[0.5], colors=["#00f5d4"], linewidths=1.1)
        ax0.annotate(
            "",
            xy=(cs - 22 + arr_dx * 4, 30 + arr_dy * 4),
            xytext=(cs - 22, 30),
            arrowprops=dict(arrowstyle="->", color="#f8fafc", lw=2.0),
        )
        ax0.text(
            cs - 7, 10,
            f"parallasse attesa 12km (non applicata)\ndy={arr_dy:+.1f}, dx={arr_dx:+.1f} px · freccia ×4",
            color="white", fontsize=7.0, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", alpha=0.80, ec="#94a3b8", lw=0.6),
        )
        ttl0 = f"IR 10.8 + Intensità 35–50 dBZ (piena)\nZ≥40 ({n_c40} px, QI>0.2)"
        if is_diagnostic and legacy_d is not None:
            ttl0 += f" · PRIMA D: {int(legacy_d[i].sum())} px"
        ax0.set_title(ttl0, fontsize=10, fontweight="bold", color="#065f46")
        ax0.set_xticks([]); ax0.set_yticks([])

        # Panel 2 (ALWAYS): WV 6.2 - IR 10.8 (-25..+3 K) + optimized radar mask contours
        ax1 = axes[1]
        im1 = ax1.imshow(btd, origin="upper", interpolation="nearest", cmap=BTD_CMAP, vmin=BTD_VMIN, vmax=BTD_VMAX)
        cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.044, pad=0.025)
        cbar1.set_ticks([-25, -15, -8, -3, 0, 3])
        cbar1.ax.tick_params(labelsize=7.5)
        cbar1.set_label("K", fontsize=7.5, labelpad=2)
        if soft_hi.any():
            ax1.contour(soft_hi.astype(float), levels=[0.5], colors=["#fde047"], linewidths=0.8, alpha=0.9)
        if c40.any():
            ax1.contour(c40.astype(float), levels=[0.5], colors=["#00f5d4"], linewidths=1.2)
        ax1.set_title(
            f"WV 6.2 − IR 10.8 (-25..+3 K) + Z≥40\nBTD max={np.nanmax(btd):+.1f} K",
            fontsize=10, fontweight="bold", color="#0f172a",
        )
        ax1.set_xticks([]); ax1.set_yticks([])

        # Panel 3 (ALWAYS): Continuous post-clutter DBZH (QI > 0.05, no QI<=0.2 holes) on IR 10.8
        ax2 = axes[2]
        ax2.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285)
        if cont_dbzh is not None:
            z_show = cont_dbzh[i]
            ttl_z = "Campo continuo DBZH su IR 10.8\n(post-clutter, QI>0.05 · senza buchi)"
        else:
            z_show = raw_z[i] if (is_diagnostic and raw_z is not None) else np.where(valid[i] & (zmax[i] >= 0), zmax[i], np.nan)
            ttl_z = "DBZH valido (3×3) su IR 10.8\n(QI>0.2, post-QC)"
        z_plot = np.where(np.isfinite(z_show) & (z_show >= 5.0), z_show, np.nan)
        im2 = ax2.imshow(z_plot, origin="upper", interpolation="nearest", cmap=DBZH_COLORS, norm=DBZH_NORM, alpha=0.84)
        cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.044, pad=0.025, ticks=[10, 20, 30, 40, 50, 60])
        cbar2.ax.tick_params(labelsize=7.5)
        cbar2.set_label("dBZ", fontsize=7.5, labelpad=2)
        if is_diagnostic and legacy_d is not None and legacy_d[i].any():
            ax2.contour(legacy_d[i].astype(float), levels=[0.5], colors=["#00e676"], linewidths=1.1, linestyles="--")
        if is_diagnostic and legacy_d is not None:
            ttl_z = "Campo continuo DBZH (QI>0.05)\n+ tratteggio Maschera D (PRIMA)"
        ax2.set_title(ttl_z, fontsize=10, fontweight="bold", color="#0f172a")
        ax2.set_xticks([]); ax2.set_yticks([])

        # Panel 4 (ALWAYS): Explicit tri-state valid_mask & QC status
        ax3 = axes[3]
        ax3.imshow(status[i], origin="upper", interpolation="nearest", cmap=STATUS_COLORS, norm=STATUS_NORM)
        n_lqi = int((status[i] == STATUS_LOW_QI_MASKED).sum())
        n_clu = int((status[i] == STATUS_CLUTTER_MASKED).sum())
        n_det = int((status[i] == STATUS_DETECTED_VALID).sum())
        ax3.set_title(f"Validità tri-stato + taglio QI≤0.2\nval={n_det:,} · lowQI={n_lqi:,} · clut={n_clu:,}", fontsize=10, fontweight="bold", color="#0f172a")
        ax3.set_xticks([]); ax3.set_yticks([])

        cid = str(row["clip_id"])
        lat_c = float(row["center_lat"])
        lon_c = float(row["center_lon"])
        reg = str(row["regime"])
        fig.suptitle(
            f"{cid}  |  {reg}  |  {ts_fmt} (frame {i+1}/6, t={int(t_s)*5} min)  |  ({lat_c:.1f}°N, {lon_c:.1f}°E)",
            fontsize=12, fontweight="bold", color="#0f172a", y=0.982,
        )
        # Compact shared legend strip at bottom (status patches + overlay contours)
        handles = [
            Patch(fc="#e2e8f0", ec="#94a3b8", label="undetect (valido=0)"),
            Patch(fc="#059669", label="detected QI>0.2 (valido)"),
            Patch(fc="#f59e0b", label="low-QI ≤0.2 (mascherato)"),
            Patch(fc="#dc2626", label="clutter (mascherato)"),
            Patch(fc="#a855f7", label="anomalo >75 dBZ"),
            Patch(fc="#334155", label="nodata"),
            Line2D([0], [0], color="#00f5d4", lw=1.8, label="Z≥40 dBZ (QI>0.2)"),
            Line2D([0], [0], color="#fde047", lw=1.4, label="Z≥35 dBZ (QI>0.2)"),
        ]
        if is_diagnostic and legacy_d is not None:
            handles.append(Line2D([0], [0], color="#00e676", lw=1.6, ls="--", label="Maschera D (PRIMA)"))
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=len(handles),
            frameon=False,
            fontsize=8.2,
            bbox_to_anchor=(0.5, 0.008),
            handlelength=1.8,
            columnspacing=1.2,
        )
        plt.tight_layout(rect=[0.0, 0.055, 1.0, 0.935])
        fname = f"f{i}.png"
        fig.savefig(clip_out_dir / fname, dpi=125)
        plt.close(fig)
        frame_names.append(fname)

    if ffmpeg_bin is not None and len(frame_names) >= 2:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "2",
                "-i",
                str(clip_out_dir / "f%d.png"),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(clip_out_dir / "video.mp4"),
            ],
            check=False,
        )

    return frame_names


def select_new_examples(dataset_dir: Path) -> pd.DataFrame:
    va = pd.read_csv(dataset_dir / "manifests" / "validation.csv")
    te = pd.read_csv(dataset_dir / "manifests" / "test.csv")
    pool = pd.concat([te, va], ignore_index=True)
    pool["year"] = pd.to_datetime(pool["start_time"]).dt.year

    picked = []
    # 10 convective_positive: prioritize 2023 + extra-Alpine strong events
    pos = pool[pool["regime"] == "convective_positive"].copy()
    pos_2023 = pos[(pos["year"] == 2023) & (~pos["is_alpine"])].sort_values("pos40_px", ascending=False).head(4)
    picked.append(pos_2023)
    rem_pos = pos[(~pos["clip_id"].isin(pos_2023["clip_id"])) & (~pos["is_alpine"])].sort_values("pos40_px", ascending=False)
    # Pick diverse dates
    seen_days: set[str] = set()
    extra_rows = []
    for _, r in rem_pos.iterrows():
        day = str(r["start_time"])[:10]
        if day in seen_days:
            continue
        seen_days.add(day)
        extra_rows.append(r)
        if len(extra_rows) >= 10 - len(pos_2023):
            break
    if extra_rows:
        picked.append(pd.DataFrame(extra_rows))

    # 6 hard_negative: highest cold_frac
    hn = pool[pool["regime"] == "hard_negative"].sort_values("cold_frac", ascending=False).drop_duplicates(subset=["start_time"]).head(6)
    picked.append(hn)

    # 4 stratiform_moderate
    sm = pool[pool["regime"] == "stratiform_moderate"].sort_values("strat_frac", ascending=False).drop_duplicates(subset=["start_time"]).head(4)
    picked.append(sm)

    # 4 clear_low
    cl = pool[pool["regime"] == "clear_low"].drop_duplicates(subset=["start_time"]).head(4)
    picked.append(cl)

    return pd.concat(picked, ignore_index=True)


def write_gallery_html(
    gallery_dir: Path,
    summary: dict,
    cases_meta: list[dict],
) -> None:
    cl = summary["clutter"]
    sp = summary["splits"]
    ev = summary["val_test_btd_comparison"]

    split_rows = ""
    for sname in ("train", "validation", "test"):
        s = sp[sname]
        r = s.get("regimes", {})
        split_rows += (
            f"<tr><td><b>{sname}</b></td><td>{s['count']}</td>"
            f"<td>{r.get('convective_positive',0)}</td><td>{r.get('hard_negative',0)}</td>"
            f"<td>{r.get('stratiform_moderate',0)}</td><td>{r.get('clear_low',0)}</td>"
            f"<td>{100*s['alpine_pos_frac']:.1f}%</td><td>{100*s['valid_frac_mean']:.1f}%</td>"
            f"<td>{s['total_pos40_px']:,}</td><td>{s['total_low_qi_px']:,}</td><td>{s['total_clutter_px']:,}</td></tr>"
        )

    eval_rows = ""
    for k, m in ev.items():
        eval_rows += (
            f"<tr><td><code>{k}</code></td><td>{100*m['prevalence']:.2f}%</td>"
            f"<td>{m['btd_auroc']:.3f}</td><td><b>{m['btd_ap']:.3f}</b></td>"
            f"<td>{m['btd_lift']:.1f}×</td><td>{m['n_samples']:,}</td></tr>"
        )

    cases_json = json.dumps(cases_meta, ensure_ascii=False)
    doc = f"""<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OPERA–SEVIRI Dataset v1 · Galleria Prima vs Dopo</title>
<style>
  :root {{ --bg:#f4f7f9; --card:#fff; --ink:#0f172a; --muted:#475569; --acc:#059669; --line:#d8e1e8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:15px/1.5 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); }}
  header {{ background:#0f172a; color:#f8fafc; padding:20px 28px; }}
  header h1 {{ margin:0 0 6px; font-size:22px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:14px; }}
  main {{ max-width:1680px; margin:0 auto; padding:20px 24px 60px; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin-bottom:18px; }}
  table {{ border-collapse:collapse; width:100%; font-size:13.5px; }}
  th, td {{ padding:7px 10px; border-bottom:1px solid var(--line); text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#f1f5f9; color:#334155; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .kpi .v {{ font-size:22px; font-weight:700; color:var(--acc); }}
  .kpi .l {{ font-size:12px; color:var(--muted); }}
  #viewer {{ position:sticky; top:0; z-index:20; background:#fff; border:2px solid var(--acc); border-radius:10px; padding:14px; margin-bottom:18px; box-shadow:0 6px 18px rgba(15,23,42,.08); }}
  #viewer img {{ width:100%; border-radius:6px; background:#e2e8f0; display:block; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-top:10px; }}
  button {{ border:1px solid #cbd5e1; background:#f8fafc; color:#0f172a; padding:6px 12px; border-radius:6px; cursor:pointer; font:inherit; font-size:13px; }}
  button.active, button.primary {{ background:var(--acc); color:#fff; border-color:var(--acc); }}
  .filters {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:12px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:8px; overflow:hidden; cursor:pointer; transition:.12s; }}
  .card:hover {{ border-color:var(--acc); transform:translateY(-1px); }}
  .card.selected {{ border:2px solid var(--acc); }}
  .card img {{ width:100%; display:block; }}
  .card .meta {{ padding:8px 10px; font-size:12.5px; color:#334155; }}
  .badge {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; font-weight:600; color:#fff; margin-right:5px; }}
  .b-before_after {{ background:#991b1b; }}
  .b-convective_positive {{ background:#059669; }}
  .b-hard_negative {{ background:#2563eb; }}
  .b-stratiform_moderate {{ background:#d97706; }}
  .b-clear_low {{ background:#64748b; }}
  .clutter-img {{ width:100%; border-radius:6px; }}
</style>
</head>
<body>
<header>
  <h1>OPERA–SEVIRI Dataset v1 · Galleria di Verifica (Prima vs Dopo + Nuovi Esempi)</h1>
  <p>Validità tri-stato (QI &gt; 0.2, undetect valido, low-QI mascherato) · QC clutter climatologico train-only · Target Soft [35, 50] dBZ · Geometria di parallasse analitica MSG 9.5°E (non applicata alle immagini)</p>
  <p style="margin-top:4px;font-size:12.5px;color:#94a3b8;">Layout identico su tutte le 34 clip (ordinate per superficie Z≥40 dBZ decrescente): (1) IR 10.8 µm + Intensità locale piena 35–50 dBZ (soft_local senza buchi di copertura gaussiana) e Z≥40 (ciano) · (2) WV 6.2 − IR 10.8 (−25..+3 K) + contorni Z≥40 (ciano) e Z≥35 (giallo) · (3) Campo continuo DBZH post-clutter (QI &gt; 0.05, senza buchi QI≤0.2) su IR 10.8 · (4) Validità tri-stato + dove cade il taglio QI≤0.2.</p>
</header>
<main>
  <div class="kpis">
    <div class="kpi"><div class="v">{sp['train']['count']} / {sp['validation']['count']} / {sp['test']['count']}</div><div class="l">Clip Train / Val / Test (embargo 48h)</div></div>
    <div class="kpi"><div class="v">{cl['clutter_pixels']:,}</div><div class="l">Pixel clutter 2km mascherati ({100*cl['clutter_fraction_of_observed']:.2f}% attivi)</div></div>
    <div class="kpi"><div class="v">{100*sp['train']['alpine_pos_frac']:.1f}%</div><div class="l">Positivi alpini in Train (vs 36% in green100)</div></div>
    <div class="kpi"><div class="v">{ev['legacy_unmasked_qi050_z40_1px']['btd_ap']:.3f} → {ev['new_masked_qi020_z40_1px']['btd_ap']:.3f}</div><div class="l">BTD AP (Val+Test): Prima non masch. → Dopo QI&gt;0.2</div></div>
  </div>

  <div id="viewer">
    <div id="v-title" style="font-weight:700;margin-bottom:8px;">Seleziona un caso dalla griglia qui sotto</div>
    <img id="v-img" src="" alt="Anteprima clip">
    <div class="controls">
      <button id="play-btn" class="primary">Play</button>
      <button id="prev-f">← Frame</button>
      <input id="f-slider" type="range" min="0" max="5" value="2" style="width:200px">
      <button id="next-f">Frame →</button>
      <span id="f-lbl" style="font-size:13px;color:#334155;">Frame 3/6</span>
      <a id="mp4-link" href="#" target="_blank" style="border:1px solid #cbd5e1;background:#f8fafc;color:#0f172a;padding:5px 10px;border-radius:6px;text-decoration:none;font-size:12.5px;">Apri video MP4</a>
      <span id="v-meta" style="margin-left:auto;font-size:12.5px;color:#475569;"></span>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">Esplora i casi (ordinati per area convettiva Z≥40 dBZ decrescente · 10 Prima/Dopo + 24 Val/Test)</h2>
    <div class="filters">
      <button data-f="all" class="active">Tutti ({len(cases_meta)})</button>
      <button data-f="before_after">Prima vs Dopo (10)</button>
      <button data-f="convective_positive">Convective Positive</button>
      <button data-f="hard_negative">Hard Negative</button>
      <button data-f="stratiform_moderate">Stratiform</button>
      <button data-f="clear_low">Clear / Low</button>
    </div>
    <div id="grid" class="grid"></div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">Statistiche Split &amp; Verifica Quantitativa Prima vs Dopo (Validation + Test, probe fisso BTD)</h2>
    <table>
      <thead><tr><th>Split</th><th>Clip</th><th>Pos40</th><th>HardNeg</th><th>Strat.</th><th>Clear</th><th>% Pos Alpi</th><th>Valid %</th><th>px ≥40 dBZ</th><th>px low-QI masch.</th><th>px clutter masch.</th></tr></thead>
      <tbody>{split_rows}</tbody>
    </table>
    <div style="height:14px"></div>
    <table>
      <thead><tr><th>Target / Maschera (Val+Test)</th><th>Prev.</th><th>BTD AUROC</th><th>BTD AP</th><th>Lift</th><th>Campioni px</th></tr></thead>
      <tbody>{eval_rows}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">Mappa Climatologica di Clutter Stazionario (Solo Train)</h2>
    <img class="clutter-img" src="clutter_map_overview.png" alt="Mappa clutter train-only">
  </div>
</main>
<script>
const CASES = {cases_json};
let cur = 0, fr = 2, timer = null, filter = 'all';
const vImg = document.getElementById('v-img');
const vTitle = document.getElementById('v-title');
const vMeta = document.getElementById('v-meta');
const fSlider = document.getElementById('f-slider');
const fLbl = document.getElementById('f-lbl');
const playBtn = document.getElementById('play-btn');
const mp4Link = document.getElementById('mp4-link');

function show() {{
  const c = CASES[cur];
  if (!c) return;
  fr = Math.max(0, Math.min(c.frames.length - 1, fr));
  vImg.src = c.dir + '/' + c.frames[fr];
  if (mp4Link) mp4Link.href = c.dir + '/video.mp4';
  vTitle.textContent = c.title;
  vMeta.textContent = c.meta;
  fSlider.max = c.frames.length - 1;
  fSlider.value = fr;
  fLbl.textContent = 'Frame ' + (fr+1) + '/' + c.frames.length + ' (t=' + (fr*15) + ' min)';
  document.querySelectorAll('.card').forEach(el => el.classList.toggle('selected', Number(el.dataset.idx) === cur));
}}
function renderGrid() {{
  const g = document.getElementById('grid');
  g.innerHTML = '';
  CASES.forEach((c, idx) => {{
    if (filter !== 'all' && c.regime !== filter) return;
    const d = document.createElement('div');
    d.className = 'card' + (idx === cur ? ' selected' : '');
    d.dataset.idx = idx;
    d.innerHTML = `<img loading="lazy" src="${{c.dir}}/f2.png" alt="${{c.clip_id}}">
      <div class="meta"><span class="badge b-${{c.regime}}">${{c.regime_short}}</span><b>${{c.label}}</b><br>${{c.meta}}</div>`;
    d.onclick = () => {{ cur = idx; show(); window.scrollTo({{top:0,behavior:'smooth'}}); }};
    g.appendChild(d);
  }});
}}
playBtn.onclick = () => {{
  if (timer) {{ clearInterval(timer); timer = null; playBtn.textContent = 'Play'; }}
  else {{ playBtn.textContent = 'Pausa'; timer = setInterval(() => {{ fr = (fr+1) % CASES[cur].frames.length; show(); }}, 650); }}
}};
fSlider.oninput = () => {{ fr = Number(fSlider.value); show(); }};
document.getElementById('prev-f').onclick = () => {{ fr = (fr - 1 + CASES[cur].frames.length) % CASES[cur].frames.length; show(); }};
document.getElementById('next-f').onclick = () => {{ fr = (fr + 1) % CASES[cur].frames.length; show(); }};
document.querySelectorAll('.filters button').forEach(b => b.onclick = () => {{
  filter = b.dataset.f;
  document.querySelectorAll('.filters button').forEach(x => x.classList.toggle('active', x === b));
  renderGrid();
}});
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight') {{ fr = (fr + 1) % CASES[cur].frames.length; show(); }}
  else if (e.key === 'ArrowLeft') {{ fr = (fr - 1 + CASES[cur].frames.length) % CASES[cur].frames.length; show(); }}
}});
renderGrid(); show();
</script>
</body>
</html>"""
    (gallery_dir / "index.html").write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--seviri-root", type=Path, default=DEFAULT_SEVIRI_ROOT)
    parser.add_argument("--only-diagnostic", action="store_true")
    args = parser.parse_args()

    ddir: Path = args.dataset_dir
    gdir = ddir / "gallery"
    gdir.mkdir(parents=True, exist_ok=True)

    summary_path = ddir / "dataset_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        clutter_sum = json.loads((ddir / "clutter_map_summary.json").read_text(encoding="utf-8"))
        empty_sp = {"count": 0, "regimes": {}, "alpine_pos_frac": 0.0, "valid_frac_mean": 0.0, "total_pos40_px": 0, "total_low_qi_px": 0, "total_clutter_px": 0}
        summary = {
            "clutter": clutter_sum,
            "splits": {"train": empty_sp, "validation": empty_sp, "test": empty_sp},
            "val_test_btd_comparison": {
                "legacy_unmasked_qi050_z40_1px": {"prevalence": 0.0, "btd_auroc": 0.0, "btd_ap": 0.0, "btd_lift": 0.0, "n_samples": 0},
                "new_masked_qi020_z40_1px": {"prevalence": 0.0, "btd_auroc": 0.0, "btd_ap": 0.0, "btd_lift": 0.0, "n_samples": 0},
            },
        }
    with np.load(ddir / "view_geometry.npz") as g:
        geom_4ch = np.asarray(g["geom_4ch"], dtype=np.float32)
        x_wl = np.asarray(g["x_wl"], dtype=np.float64)
        y_nu = np.asarray(g["y_nu"], dtype=np.float64)
    with np.load(ddir / "clutter_map_train_only.npz") as cd:
        clutter_mask = np.asarray(cd["clutter_mask"], dtype=bool)
    proto_path = ddir / "protocol.json"
    opera_root = Path(json.loads(proto_path.read_text(encoding="utf-8"))["opera_root"]) if proto_path.exists() else Path(r"E:\Datasets\Deep_convection\raw\opera")
    sample_zarr = next(args.seviri_root.glob("2022/*.zarr"))
    with xr.open_zarr(sample_zarr, consolidated=True) as z0:
        seviri_wkt = str(z0.attrs["projection_wkt"])
    ffmpeg_bin = shutil.which("ffmpeg")
    subgrid_cache: dict[tuple[int, int], dict] = {}

    def _get_submap(row: pd.Series) -> dict:
        y0, x0 = int(row["y_nu0"]), int(row["x_wl0"])
        key = (y0, x0)
        sm = subgrid_cache.get(key)
        if sm is None:
            sm = precompute_crop_opera_subgrid(x_wl[x0 : x0 + 224], y_nu[y0 : y0 + 224], seviri_wkt, subgrid=3, halo_px=6)
            subgrid_cache[key] = sm
        return sm

    print("[Gallery] Rendering clutter_map_overview.png...", flush=True)
    render_clutter_overview(ddir, gdir / "clutter_map_overview.png")

    reader = SeviriZarrClipReader(args.seviri_root, num_frames=16, cadence_minutes=5, crop_size=224)
    cases_meta: list[dict] = []
    short_names = {
        "before_after": "PRIMA/DOPO",
        "convective_positive": "CONV+",
        "hard_negative": "HARD-NEG",
        "stratiform_moderate": "STRAT",
        "clear_low": "CLEAR",
    }
    try:
        def _area_km2(row: pd.Series, pos40_total: int) -> float:
            y0, x0 = int(row["y_nu0"]), int(row["x_wl0"])
            cos_z = float(np.nanmedian(geom_4ch[3, y0 : y0 + 224, x0 : x0 + 224]))
            return float((pos40_total / 6.0) * (9.0 / max(cos_z, 0.25)))

        # Section A: 10 Before/After green100 cases
        diag_df = pd.read_csv(ddir / "manifests" / "diagnostic_before_after.csv")
        print(f"[Gallery] Rendering {len(diag_df)} Before/After diagnostic cases...", flush=True)
        for _, row in diag_df.iterrows():
            rel_dir = f"cases/{row['clip_id']}"
            fnames = render_clip_frames(
                row, ddir, reader, geom_4ch, gdir / rel_dir,
                is_diagnostic=True, opera_root=opera_root, sub_map=_get_submap(row),
                clutter_mask=clutter_mask, ffmpeg_bin=ffmpeg_bin,
            )
            pos40_tot = int(row["new_pos40_px"])
            area_km2 = _area_km2(row, pos40_tot)
            cases_meta.append(
                {
                    "clip_id": str(row["clip_id"]),
                    "regime": "before_after",
                    "regime_short": short_names["before_after"],
                    "label": f"#{int(row['green100_idx']):03d} {row['event_id']}",
                    "title": f"PRIMA/DOPO #{int(row['green100_idx']):03d} — {row['event_id']} ({row['start_time'][:16]} UTC)",
                    "meta": (
                        f"Area Z≥40 ≈ {area_km2:,.0f} km²/frame | legacy_D={int(row['legacy_mask_d_px'])} px → "
                        f"new≥40={pos40_tot} px | lowQI={int(row['new_low_qi_masked_px']):,} | clut={int(row['new_clutter_masked_px']):,}"
                    ),
                    "area_km2": round(area_km2, 1),
                    "pos40_px": pos40_tot,
                    "cold_frac": float(row.get("cold_frac", 0.0)),
                    "dir": rel_dir,
                    "frames": fnames,
                }
            )

        if not args.only_diagnostic:
            # Section B: 24 new Val/Test stratified examples
            new_df = select_new_examples(ddir)
            print(f"[Gallery] Rendering {len(new_df)} new Dataset v1 Val/Test examples...", flush=True)
            for _, row in new_df.iterrows():
                rel_dir = f"cases/{row['clip_id']}"
                fnames = render_clip_frames(
                    row, ddir, reader, geom_4ch, gdir / rel_dir,
                    is_diagnostic=False, opera_root=opera_root, sub_map=_get_submap(row),
                    clutter_mask=clutter_mask, ffmpeg_bin=ffmpeg_bin,
                )
                reg = str(row["regime"])
                pos40_tot = int(row["pos40_px"])
                cold_f = float(row["cold_frac"])
                area_km2 = _area_km2(row, pos40_tot)
                cases_meta.append(
                    {
                        "clip_id": str(row["clip_id"]),
                        "regime": reg,
                        "regime_short": short_names[reg],
                        "label": f"{row['split'].upper()} · {row['start_time'][:16]}",
                        "title": f"{row['clip_id']} ({reg}, {row['center_lat']:.1f}°N {row['center_lon']:.1f}°E)",
                        "meta": (
                            f"Area Z≥40 ≈ {area_km2:,.0f} km²/frame | pos40={pos40_tot} px | "
                            f"cold={100*cold_f:.0f}% | lowQI={int(row['low_qi_px']):,} | clut={int(row['clutter_px']):,}"
                        ),
                        "area_km2": round(area_km2, 1),
                        "pos40_px": pos40_tot,
                        "cold_frac": cold_f,
                        "dir": rel_dir,
                        "frames": fnames,
                    }
                )
    finally:
        reader.close()

    cases_meta.sort(key=lambda c: (-c["area_km2"], -c["pos40_px"], -c["cold_frac"]))
    write_gallery_html(gdir, summary, cases_meta)
    print(f"[DONE] Gallery written to {gdir / 'index.html'} ({len(cases_meta)} cases)", flush=True)


if __name__ == "__main__":
    main()
