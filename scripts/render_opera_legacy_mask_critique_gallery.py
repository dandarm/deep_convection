"""Render publication-grade critique gallery: Legacy 50/40 dBZ Mask vs Continuous OPERA DBZH.

Visually demonstrates across 16 diverse convective systems why the legacy Mask D preprocessing
(QI > 0.5 + 50 dBZ seed + 40 dBZ hysteresis + 4 km closing + 4 km Gaussian smoothing) produces
small, jagged, fragmented binary masks that discard the majority of convective cores compared to
the continuous column-maximum reflectivity field (QI > 0.05, post-clutter).

4 publication-grade panels per frame (white background, crisp (a)-(d) labels):
  (a) WV 6.2 - IR 10.8 (-25 to +3 K) — satellite deep-convection context
  (b) OPERA DBZH (continuo) — unbroken continuous reflectivity (5-70 dBZ, QI > 0.05, post-clutter)
  (c) Maschera 50/40 (QI > 0.5) — legacy binary Mask D on IR 10.8 (small & jagged fragments)
  (d) Confronto ≥40 dBZ — retained vs discarded real convective cores (green kept, orange lost)

Also generates ``legacy_mask_loss_summary.png`` (publication bar chart across all 16 storms).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import xarray as xr

from emma_gpm.opera_dataset import (
    build_clip_opera_targets,
    precompute_crop_opera_subgrid,
)
from emma_gpm.seviri_clips import SeviriZarrClipReader


DEFAULT_DATASET_DIR = Path(
    r"E:\Datasets\Deep_convection\processed\opera_seviri_dataset_v1_20261220"
)
DEFAULT_SEVIRI_ROOT = Path(r"E:\Datasets\MSG-SEVIRI")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#1e293b",
        "axes.linewidth": 0.75,
    }
)

DBZH_COLORS = ListedColormap(
    [
        "#64d2ff", "#00a6fb", "#00d26a", "#22b14c", "#b5e61d",
        "#fff200", "#ff9f1c", "#ff5400", "#d90429", "#b5179e", "#e0aaff",
    ]
)
DBZH_BOUNDS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 75]
DBZH_NORM = BoundaryNorm(DBZH_BOUNDS, len(DBZH_BOUNDS) - 1, clip=True)

BTD_CMAP = LinearSegmentedColormap.from_list(
    "btd_pub",
    [
        (0.00, "#0f172a"),
        (0.36, "#3b6ea5"),
        (0.61, "#94c5d8"),
        (0.79, "#f8fafc"),
        (0.89, "#fb923c"),
        (1.00, "#b91c1c"),
    ],
)


def _opera_h5_path(opera_root: Path, ts: pd.Timestamp) -> Path:
    return (
        opera_root
        / f"{ts:%Y}"
        / f"{ts:%m}"
        / f"{ts:%d}"
        / "OPERA"
        / "COMP"
        / f"OPERA@{ts:%Y%m%dT%H%M}@0@DBZH_QIND.h5"
    )


def select_critique_cases(dataset_dir: Path, opera_root: Path) -> pd.DataFrame:
    """Select 16 iconic convective cases (8 diagnostic green100 + 8 major Val/Test/Train storms)."""
    diag = pd.read_csv(dataset_dir / "manifests" / "diagnostic_before_after.csv")
    # Pick 8 clearest convective diagnostic events (excluding pure artifact #003)
    diag_pick = diag[diag["green100_idx"].isin([1, 2, 4, 14, 15, 33, 37, 52])].copy()
    diag_pick["source_group"] = "green100"

    dfs = []
    for sp in ("test", "validation", "train"):
        df = pd.read_csv(dataset_dir / "manifests" / f"{sp}.csv")
        dfs.append(df[df["regime"] == "convective_positive"])
    pool = pd.concat(dfs, ignore_index=True)
    pool["year"] = pd.to_datetime(pool["start_time"]).dt.year
    pool["day"] = pool["start_time"].astype(str).str[:10]

    # Pick 8 diverse extra-Alpine convective storms: 2 from Test 2023, 3 from Val/Test 2022, 3 from Train 2022
    non_alp = pool[~pool["is_alpine"]].copy()
    picked_extra = []
    seen_days: set[str] = set()
    used: set[str] = set()

    def _take(sub: pd.DataFrame, n: int) -> None:
        for _, r in sub.sort_values("pos40_px", ascending=False).iterrows():
            cid = str(r["clip_id"])
            if cid in used or r["day"] in seen_days:
                continue
            used.add(cid)
            seen_days.add(str(r["day"]))
            picked_extra.append(r)
            n -= 1
            if n <= 0:
                break

    _take(non_alp[(non_alp["split"] == "test") & (non_alp["year"] == 2023)], 2)
    _take(non_alp[(non_alp["split"].isin(["test", "validation"])) & (non_alp["year"] == 2022)], 3)
    _take(non_alp[non_alp["split"] == "train"], 3)

    extra_df = pd.DataFrame(picked_extra)
    extra_df["source_group"] = "dataset_v1"

    cols = [
        "clip_id", "split", "start_time", "y_nu0", "x_wl0",
        "origin_y_native", "origin_x_native", "center_lat", "center_lon", "source_group",
    ]
    out = pd.concat([diag_pick[cols], extra_df[cols]], ignore_index=True)

    def _ok(start_iso: str) -> bool:
        seq = pd.date_range(pd.Timestamp(start_iso), periods=6, freq="15min")
        return all(_opera_h5_path(opera_root, t).is_file() for t in seq)

    return out[out["start_time"].map(_ok)].reset_index(drop=True)


def render_critique_case(
    row: pd.Series,
    reader: SeviriZarrClipReader,
    opera_root: Path,
    sub_map: dict,
    clutter_mask: np.ndarray,
    geom_4ch: np.ndarray,
    clip_out_dir: Path,
    *,
    ffmpeg_bin: str | None = None,
) -> dict:
    clip_out_dir.mkdir(parents=True, exist_ok=True)
    clip = reader.load(
        row["start_time"],
        origin_y=int(row["origin_y_native"]),
        origin_x=int(row["origin_x_native"]),
    )
    y0, x0 = int(row["y_nu0"]), int(row["x_wl0"])
    cs = clip.shape[-1]
    cos_z = float(np.nanmedian(geom_4ch[3, y0 : y0 + cs, x0 : x0 + cs]))
    px_area_km2 = 9.0 / max(cos_z, 0.25)

    times6 = pd.date_range(pd.Timestamp(row["start_time"]), periods=6, freq="15min")
    h5_paths = [_opera_h5_path(opera_root, t) for t in times6]

    t_cont = build_clip_opera_targets(
        h5_paths,
        sub_map,
        clutter_mask_full=clutter_mask,
        qi_min=0.05,
        valid_frac_min=0.5,
        include_legacy_mask_d=True,
    )
    valid = t_cont["valid_mask"]
    zmax = t_cont["z_max_dbz"].astype(np.float32)
    leg_d = t_cont["legacy_mask_d"].astype(bool)

    lat_c = float(row["center_lat"])
    lon_c = float(row["center_lon"])
    lon_str = f"{abs(lon_c):.1f}°{'E' if lon_c >= 0 else 'W'}"

    frame_names: list[str] = []
    tot_cont40 = tot_leg = tot_kept = tot_lost = 0

    for i, ts in enumerate(times6):
        ir = clip[i * 3, 4]
        wv = clip[i * 3, 0]
        btd = wv - ir

        v_i = valid[i] & np.isfinite(zmax[i])
        z_plot = np.where(v_i & (zmax[i] >= 5.0), np.clip(zmax[i], 0.0, 74.9), np.nan)
        c40 = v_i & (zmax[i] >= 40.0)
        c35_40 = v_i & (zmax[i] >= 35.0) & (zmax[i] < 40.0)
        ld_i = leg_d[i]

        kept = c40 & ld_i
        lost = c40 & (~ld_i)
        n_c40 = int(c40.sum())
        n_ld = int(ld_i.sum())
        n_lost = int(lost.sum())
        lost_pct = 100.0 * n_lost / max(n_c40, 1)

        tot_cont40 += n_c40
        tot_leg += n_ld
        tot_kept += int(kept.sum())
        tot_lost += n_lost

        fig, axes = plt.subplots(1, 4, figsize=(17.6, 4.7), facecolor="#ffffff")

        # (a) WV 6.2 - IR 10.8
        ax0 = axes[0]
        im0 = ax0.imshow(btd, origin="upper", interpolation="nearest", cmap=BTD_CMAP, vmin=-25.0, vmax=3.0)
        cb0 = fig.colorbar(im0, ax=ax0, fraction=0.043, pad=0.02, ticks=[-25, -15, -8, -3, 0, 3])
        cb0.ax.tick_params(labelsize=7.5)
        cb0.set_label("K", fontsize=8, labelpad=2)
        ax0.set_title("(a) WV 6.2 − IR 10.8", fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax0.set_xticks([]); ax0.set_yticks([])

        # (b) Continuous OPERA DBZH
        ax1 = axes[1]
        ax1.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.55)
        im1 = ax1.imshow(z_plot, origin="upper", interpolation="nearest", cmap=DBZH_COLORS, norm=DBZH_NORM, alpha=0.90)
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.043, pad=0.02, ticks=[5, 15, 25, 35, 40, 50, 60])
        cb1.ax.tick_params(labelsize=7.5)
        cb1.set_label("dBZ", fontsize=8, labelpad=2)
        ax1.set_title("(b) OPERA DBZH continuo", fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax1.set_xticks([]); ax1.set_yticks([])

        # (c) Legacy 50/40 Mask D (QI > 0.5)
        ax2 = axes[2]
        ax2.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.80)
        ld_rgba = np.zeros((cs, cs, 4), dtype=np.float32)
        ld_rgba[ld_i] = (0.02, 0.59, 0.41, 0.92)  # crisp emerald fill
        ax2.imshow(ld_rgba, origin="upper", interpolation="nearest")
        if ld_i.any():
            ax2.contour(ld_i.astype(float), levels=[0.5], colors=["#064e3b"], linewidths=0.7)
        ax2.set_title(f"(c) Maschera 50/40 ({n_ld} px)", fontsize=10.8, fontweight="bold", color="#991b1b", pad=6)
        ax2.set_xticks([]); ax2.set_yticks([])

        # (d) Retained vs Discarded >=40 dBZ cores (and 35-40 dBZ excluded fringe)
        ax3 = axes[3]
        ax3.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.65)
        diff_rgba = np.zeros((cs, cs, 4), dtype=np.float32)
        diff_rgba[c35_40 & (~ld_i)] = (0.98, 0.80, 0.08, 0.45)  # 35-40 dBZ missed (light amber)
        diff_rgba[lost] = (0.92, 0.35, 0.05, 0.92)              # >=40 dBZ lost (vivid orange-red)
        diff_rgba[kept] = (0.02, 0.59, 0.41, 0.95)              # >=40 dBZ kept (emerald)
        diff_rgba[ld_i & (~c40)] = (0.39, 0.40, 0.95, 0.75)     # legacy-only (clutter/border)
        ax3.imshow(diff_rgba, origin="upper", interpolation="nearest")
        ax3.set_title(
            f"(d) Nuclei ≥40 dBZ persi: {lost_pct:.0f}%",
            fontsize=10.8, fontweight="bold", color="#b45309", pad=6,
        )
        ax3.set_xticks([]); ax3.set_yticks([])

        fig.suptitle(
            f"{ts:%Y-%m-%d %H:%M} UTC  ·  {lat_c:.1f}°N, {lon_str}",
            fontsize=11.5,
            fontweight="semibold",
            color="#1e293b",
            y=0.975,
        )
        handles = [
            Patch(fc="#059669", label="≥40 dBZ mantenuti (Maschera 50/40)"),
            Patch(fc="#ea580c", label="≥40 dBZ persi dalla Maschera 50/40"),
            Patch(fc="#facc15", alpha=0.6, label="35–40 dBZ esclusi dalla Maschera 50/40"),
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=3, frameon=False,
            fontsize=8.6, bbox_to_anchor=(0.5, 0.01),
        )
        plt.tight_layout(rect=[0.0, 0.065, 1.0, 0.925])
        fname = f"f{i}.png"
        fig.savefig(clip_out_dir / fname, dpi=180, facecolor="#ffffff")
        plt.close(fig)
        frame_names.append(fname)

    if ffmpeg_bin is not None and len(frame_names) >= 2:
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-loglevel", "error", "-framerate", "2",
                "-i", str(clip_out_dir / "f%d.png"),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(clip_out_dir / "video.mp4"),
            ],
            check=False,
        )

    area_cont = float((tot_cont40 / 6.0) * px_area_km2)
    area_leg = float((tot_leg / 6.0) * px_area_km2)
    lost_frac = 100.0 * tot_lost / max(tot_cont40, 1)
    return {
        "clip_id": str(row["clip_id"]),
        "source_group": str(row["source_group"]),
        "split": str(row["split"]),
        "label": f"{str(row['start_time'])[:16]} UTC · {lat_c:.1f}°N {lon_str}",
        "title": f"{row['clip_id']} ({lat_c:.1f}°N, {lon_str})",
        "meta": (
            f"Continuo ≥40: {area_cont:,.0f} km²/fr ({tot_cont40:,} px)  vs  "
            f"Maschera 50/40: {area_leg:,.0f} km²/fr ({tot_leg:,} px)  ·  Persi: {lost_frac:.1f}%"
        ),
        "area_cont_km2": round(area_cont, 1),
        "area_leg_km2": round(area_leg, 1),
        "cont40_px": tot_cont40,
        "leg_px": tot_leg,
        "kept_px": tot_kept,
        "lost_px": tot_lost,
        "lost_pct": round(lost_frac, 1),
        "dir": f"cases/{row['clip_id']}",
        "frames": frame_names,
    }


def render_summary_figure(cases_meta: list[dict], out_png: Path) -> None:
    """Publication bar chart comparing continuous >=40 dBZ area vs legacy 50/40 Mask D."""
    labels = [f"{c['label'][:10]} ({c['title'].split('(')[-1].rstrip(')')})" for c in cases_meta]
    y = np.arange(len(cases_meta))
    cont_a = np.array([c["area_cont_km2"] for c in cases_meta])
    leg_a = np.array([c["area_leg_km2"] for c in cases_meta])
    lost_p = np.array([c["lost_pct"] for c in cases_meta])

    fig, ax = plt.subplots(figsize=(11.5, 6.2), facecolor="#ffffff")
    h = 0.38
    ax.barh(y - h / 2, cont_a, height=h, color="#ea580c", alpha=0.88, label="Campo continuo ≥40 dBZ (QI > 0.05, post-clutter)")
    ax.barh(y + h / 2, leg_a, height=h, color="#059669", alpha=0.92, label="Maschera storica 50/40 (QI > 0.5)")
    for yi, ca, lp in zip(y, cont_a, lost_p):
        ax.text(ca + max(cont_a) * 0.012, yi, f"−{lp:.0f}% persi", va="center", ha="left", fontsize=8.5, color="#9a3412", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Area media per frame (km²)", fontsize=10, fontweight="bold")
    ax.set_title("Perdita di superficie convettiva (≥40 dBZ) nella maschera storica 50/40 rispetto al campo continuo", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(0, max(cont_a) * 1.18)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_png, dpi=180, facecolor="#ffffff")
    plt.close(fig)


def write_critique_html(gallery_dir: Path, cases_meta: list[dict]) -> None:
    cases_json = json.dumps(cases_meta, ensure_ascii=False)
    tot_c = sum(c["cont40_px"] for c in cases_meta)
    tot_l = sum(c["leg_px"] for c in cases_meta)
    tot_lost = sum(c["lost_px"] for c in cases_meta)
    overall_lost = 100.0 * tot_lost / max(tot_c, 1)

    doc = f"""<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Confronto Visivo · Maschera 50/40 Frammentata vs Campo Continuo OPERA</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#475569; --acc:#b45309; --line:#e2e8f0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:15px/1.5 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); }}
  header {{ background:#0f172a; color:#f8fafc; padding:18px 28px; }}
  header h1 {{ margin:0 0 4px; font-size:21px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:13.5px; }}
  main {{ max-width:1680px; margin:0 auto; padding:20px 24px 60px; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .kpi .v {{ font-size:22px; font-weight:700; color:var(--acc); }}
  .kpi .l {{ font-size:12px; color:var(--muted); }}
  #viewer {{ position:sticky; top:0; z-index:20; background:#fff; border:2px solid var(--acc); border-radius:10px; padding:14px; margin-bottom:18px; box-shadow:0 6px 18px rgba(15,23,42,.08); }}
  #viewer img {{ width:100%; border-radius:4px; background:#fff; display:block; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:9px; margin-top:10px; }}
  button, a.btn {{ border:1px solid #cbd5e1; background:#f8fafc; color:#0f172a; padding:6px 12px; border-radius:6px; cursor:pointer; font:inherit; font-size:13px; text-decoration:none; }}
  button.primary {{ background:var(--acc); color:#fff; border-color:var(--acc); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(360px,1fr)); gap:12px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:8px; overflow:hidden; cursor:pointer; transition:.12s; }}
  .card:hover {{ border-color:var(--acc); transform:translateY(-1px); }}
  .card.selected {{ border:2px solid var(--acc); }}
  .card img {{ width:100%; display:block; }}
  .card .meta {{ padding:8px 10px; font-size:12.5px; color:#334155; }}
  .summary-img {{ width:100%; max-width:1100px; display:block; margin:0 auto; }}
</style>
</head>
<body>
<header>
  <h1>Perché la Maschera Storica 50/40 dBZ Non È Idonea · Confronto Visivo col Campo Continuo</h1>
  <p>(a) WV 6.2 − IR 10.8 · (b) OPERA DBZH continuo (QI &gt; 0.05, post-clutter) · (c) Vecchia Maschera 50/40 (QI &gt; 0.5 + chiusura + gaussiana) · (d) Nuclei ≥40 dBZ mantenuti (verde) vs persi (arancio)</p>
</header>
<main>
  <div class="kpis">
    <div class="kpi"><div class="v">{overall_lost:.1f}%</div><div class="l">Nuclei reali ≥40 dBZ persi dalla Maschera 50/40 sui 16 sistemi</div></div>
    <div class="kpi"><div class="v">{tot_c:,} px</div><div class="l">Pixel-frame ≥40 dBZ nel campo continuo (QI &gt; 0.05)</div></div>
    <div class="kpi"><div class="v">{tot_l:,} px</div><div class="l">Pixel-frame residui nella Maschera 50/40 ({tot_c / max(tot_l,1):.1f}× più piccola)</div></div>
    <div class="kpi"><div class="v">{len(cases_meta)} sistemi</div><div class="l">8 eventi storici green100 + 8 sistemi extra-Alpi 2022–2023</div></div>
  </div>

  <div id="viewer">
    <div id="v-title" style="font-weight:700;margin-bottom:8px;">Seleziona un sistema</div>
    <img id="v-img" src="" alt="Confronto maschera storica">
    <div class="controls">
      <button id="play-btn" class="primary">Play</button>
      <button id="prev-f">← Frame</button>
      <input id="f-slider" type="range" min="0" max="5" value="2" style="width:200px">
      <button id="next-f">Frame →</button>
      <span id="f-lbl" style="font-size:13px;color:#334155;font-weight:600;"></span>
      <a id="mp4-link" class="btn" href="#" target="_blank">Apri video MP4</a>
      <span id="v-meta" style="margin-left:auto;font-size:12.5px;color:#475569;"></span>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">16 sistemi convettivi (ordinati per area continua ≥40 dBZ decrescente)</h2>
    <div id="grid" class="grid"></div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">Sintesi quantitativa della perdita di superficie (16 sistemi)</h2>
    <img class="summary-img" src="legacy_mask_loss_summary.png" alt="Grafico perdita superficie 50/40">
  </div>
</main>
<script>
const CASES = {cases_json};
let cur = 0, fr = 2, timer = null;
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
  mp4Link.href = c.dir + '/video.mp4';
  vTitle.textContent = c.title;
  vMeta.textContent = c.meta;
  fSlider.max = c.frames.length - 1;
  fSlider.value = fr;
  fLbl.textContent = 'Frame ' + (fr+1) + '/6 (t=' + (fr*15) + ' min)';
  document.querySelectorAll('.card').forEach(el => el.classList.toggle('selected', Number(el.dataset.idx) === cur));
}}
function renderGrid() {{
  const g = document.getElementById('grid');
  g.innerHTML = '';
  CASES.forEach((c, idx) => {{
    const d = document.createElement('div');
    d.className = 'card' + (idx === cur ? ' selected' : '');
    d.dataset.idx = idx;
    d.innerHTML = `<img loading="lazy" src="${{c.dir}}/f2.png" alt="${{c.clip_id}}">
      <div class="meta"><b>${{c.label}}</b><br>${{c.meta}}</div>`;
    d.onclick = () => {{ cur = idx; show(); window.scrollTo({{top:0,behavior:'smooth'}}); }};
    g.appendChild(d);
  }});
}}
playBtn.onclick = () => {{
  if (timer) {{ clearInterval(timer); timer = null; playBtn.textContent = 'Play'; }}
  else {{ playBtn.textContent = 'Pausa'; timer = setInterval(() => {{ fr = (fr+1) % CASES[cur].frames.length; show(); }}, 700); }}
}};
fSlider.oninput = () => {{ fr = Number(fSlider.value); show(); }};
document.getElementById('prev-f').onclick = () => {{ fr = (fr - 1 + CASES[cur].frames.length) % CASES[cur].frames.length; show(); }};
document.getElementById('next-f').onclick = () => {{ fr = (fr + 1) % CASES[cur].frames.length; show(); }};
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
    parser = argparse.ArgumentParser(description="Render publication-grade Legacy 50/40 Mask critique gallery")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--seviri-root", type=Path, default=DEFAULT_SEVIRI_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    ddir: Path = args.dataset_dir
    gdir: Path = args.out_dir or (ddir / "gallery_legacy_vs_continuous")
    gdir.mkdir(parents=True, exist_ok=True)

    proto = json.loads((ddir / "protocol.json").read_text(encoding="utf-8"))
    opera_root = Path(proto["opera_root"])
    with np.load(ddir / "view_geometry.npz") as g:
        geom_4ch = np.asarray(g["geom_4ch"], dtype=np.float32)
        x_wl = np.asarray(g["x_wl"], dtype=np.float64)
        y_nu = np.asarray(g["y_nu"], dtype=np.float64)
    with np.load(ddir / "clutter_map_train_only.npz") as cd:
        clutter_mask = np.asarray(cd["clutter_mask"], dtype=bool)

    sample_zarr = next(args.seviri_root.glob("2022/*.zarr"))
    with xr.open_zarr(sample_zarr, consolidated=True) as z0:
        seviri_wkt = str(z0.attrs["projection_wkt"])

    selected = select_critique_cases(ddir, opera_root)
    print(f"[CritiqueGallery] Rendering {len(selected)} Legacy 50/40 vs Continuous cases...", flush=True)

    ffmpeg_bin = shutil.which("ffmpeg")
    subgrid_cache: dict[tuple[int, int], dict] = {}
    reader = SeviriZarrClipReader(args.seviri_root, num_frames=16, cadence_minutes=5, crop_size=224)
    cases_meta: list[dict] = []
    try:
        for idx, (_, row) in enumerate(selected.iterrows(), 1):
            y0, x0 = int(row["y_nu0"]), int(row["x_wl0"])
            sm = subgrid_cache.get((y0, x0))
            if sm is None:
                sm = precompute_crop_opera_subgrid(
                    x_wl[x0 : x0 + 224], y_nu[y0 : y0 + 224], seviri_wkt, subgrid=3, halo_px=16
                )
                subgrid_cache[(y0, x0)] = sm
            meta = render_critique_case(
                row, reader, opera_root, sm, clutter_mask, geom_4ch,
                gdir / "cases" / str(row["clip_id"]), ffmpeg_bin=ffmpeg_bin,
            )
            cases_meta.append(meta)
            if idx % 4 == 0 or idx == len(selected):
                print(f"  [CritiqueGallery] {idx}/{len(selected)} rendered ({row['clip_id']} · lost={meta['lost_pct']}%)", flush=True)
    finally:
        reader.close()

    cases_meta.sort(key=lambda c: (-c["area_cont_km2"], -c["cont40_px"]))
    render_summary_figure(cases_meta, gdir / "legacy_mask_loss_summary.png")
    write_critique_html(gdir, cases_meta)
    print(f"[DONE] Legacy critique gallery written to {gdir / 'index.html'} ({len(cases_meta)} cases)", flush=True)


if __name__ == "__main__":
    main()
