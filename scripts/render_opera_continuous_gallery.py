"""Render publication-grade 24-case continuous OPERA-SEVIRI gallery (t and t+15 min).

Selects 24 fresh examples completely disjoint from ``gallery/``, renders clean publication-style
4-panel figures (white background, concise (a)-(d) headers, no cluttered QC panel, distinct
panels):
  (a) IR 10.8 um (205-285 K)
  (b) WV 6.2 - IR 10.8 (-25 to +3 K)
  (c) OPERA DBZH (t) — continuous column-max reflectivity (QI > 0.05, post-clutter)
  (d) OPERA DBZH (t + 15 min) — next radar scan with thin t contour (Z >= 40 dBZ)

Outputs PNG frames (180 DPI), H.264 MP4 animations, and ``gallery_continuous/index.html``.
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

BTD_VMIN = -25.0
BTD_VMAX = 3.0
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


def _add_scalebar(ax: plt.Axes, cos_z: float, cs: int = 224, bar_km: float = 100.0) -> None:
    """Draw a minimal horizontal 100 km scale bar in the bottom-left corner."""
    px_km = 3.0 / max(float(np.sqrt(max(cos_z, 0.25))), 0.5)
    bar_px = bar_km / px_km
    x0, y0 = 12.0, cs - 14.0
    ax.plot([x0, x0 + bar_px], [y0, y0], color="#ffffff", lw=2.4, solid_capstyle="butt")
    ax.plot([x0, x0 + bar_px], [y0, y0], color="#0f172a", lw=0.8, solid_capstyle="butt")
    ax.text(
        x0 + bar_px / 2.0,
        y0 - 4.5,
        f"{int(bar_km)} km",
        color="#ffffff",
        fontsize=7.5,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", fc="#0f172a", alpha=0.65, ec="none"),
    )


def select_fresh_continuous_examples(dataset_dir: Path, opera_root: Path) -> pd.DataFrame:
    """Pick 24 fresh examples disjoint from gallery/cases across Test 2023/2022, Val, and Train."""
    existing_ids: set[str] = set()
    old_cases = dataset_dir / "gallery" / "cases"
    if old_cases.exists():
        existing_ids = {p.name for p in old_cases.iterdir() if p.is_dir()}

    dfs = []
    for sp in ("test", "validation", "train"):
        mp = dataset_dir / "manifests" / f"{sp}.csv"
        if mp.exists():
            dfs.append(pd.read_csv(mp))
    pool = pd.concat(dfs, ignore_index=True)
    pool = pool[~pool["clip_id"].isin(existing_ids)].copy()
    pool["year"] = pd.to_datetime(pool["start_time"]).dt.year
    pool["day"] = pool["start_time"].astype(str).str[:10]

    def _has_all7(start_iso: str) -> bool:
        seq = pd.date_range(pd.Timestamp(start_iso), periods=7, freq="15min")
        return all(_opera_h5_path(opera_root, t).is_file() for t in seq)

    pool = pool[pool["start_time"].map(_has_all7)].reset_index(drop=True)

    picked: list[pd.DataFrame] = []
    used_ids: set[str] = set()

    def _take_diverse(sub: pd.DataFrame, n: int, sort_col: str) -> pd.DataFrame:
        sub_s = sub[~sub["clip_id"].isin(used_ids)].sort_values(sort_col, ascending=False)
        rows = []
        seen_days: set[str] = set()
        for _, r in sub_s.iterrows():
            if r["day"] in seen_days:
                continue
            seen_days.add(str(r["day"]))
            rows.append(r)
            used_ids.add(str(r["clip_id"]))
            if len(rows) >= n:
                break
        if len(rows) < n:
            for _, r in sub_s.iterrows():
                if str(r["clip_id"]) in used_ids:
                    continue
                rows.append(r)
                used_ids.add(str(r["clip_id"]))
                if len(rows) >= n:
                    break
        return pd.DataFrame(rows)

    pos = pool[(pool["regime"] == "convective_positive") & (~pool["is_alpine"])]
    picked.append(_take_diverse(pos[(pos["split"] == "test") & (pos["year"] == 2023)], 4, "pos40_px"))
    picked.append(_take_diverse(pos[(pos["split"].isin(["test", "validation"])) & (pos["year"] == 2022)], 4, "pos40_px"))
    picked.append(_take_diverse(pos[pos["split"] == "train"], 4, "pos40_px"))

    hn = pool[pool["regime"] == "hard_negative"]
    picked.append(_take_diverse(hn[hn["split"].isin(["test", "validation"])], 5, "cold_frac"))

    sm = pool[pool["regime"] == "stratiform_moderate"]
    picked.append(_take_diverse(sm[sm["split"].isin(["test", "validation"])], 4, "strat_frac"))

    cl = pool[pool["regime"] == "clear_low"]
    picked.append(_take_diverse(cl[cl["split"].isin(["test", "validation"])], 3, "valid_frac_mean"))

    return pd.concat([p for p in picked if len(p)], ignore_index=True)


def render_continuous_clip(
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
    # Remove stale f6.png if re-rendering over a prior 7-frame layout
    stale_f6 = clip_out_dir / "f6.png"
    if stale_f6.exists():
        stale_f6.unlink()

    clip = reader.load(
        row["start_time"],
        origin_y=int(row["origin_y_native"]),
        origin_x=int(row["origin_x_native"]),
    )
    y0, x0 = int(row["y_nu0"]), int(row["x_wl0"])
    cs = clip.shape[-1]
    cos_z = float(np.nanmedian(geom_4ch[3, y0 : y0 + cs, x0 : x0 + cs]))
    px_area_km2 = 9.0 / max(cos_z, 0.25)

    # 7 radar frames [t0-75m .. t0, t0+15m] -> 6 paired frames showing (t, t+15 min)
    times7 = pd.date_range(pd.Timestamp(row["start_time"]), periods=7, freq="15min")
    h5_paths = [_opera_h5_path(opera_root, t) for t in times7]

    t_005 = build_clip_opera_targets(
        h5_paths, sub_map, clutter_mask_full=clutter_mask, qi_min=0.05, valid_frac_min=0.5
    )
    valid = t_005["valid_mask"]
    zmax = t_005["z_max_dbz"].astype(np.float32)

    frame_names: list[str] = []
    lat_c = float(row["center_lat"])
    lon_c = float(row["center_lon"])
    lon_str = f"{abs(lon_c):.1f}°{'E' if lon_c >= 0 else 'W'}"

    for i in range(6):
        ts = times7[i]
        s_idx = i * 3
        ir = clip[s_idx, 4]
        wv = clip[s_idx, 0]
        btd = wv - ir

        v_now = valid[i] & np.isfinite(zmax[i])
        v_nxt = valid[i + 1] & np.isfinite(zmax[i + 1])
        z_now = np.where(v_now & (zmax[i] >= 5.0), np.clip(zmax[i], 0.0, 74.9), np.nan)
        z_nxt = np.where(v_nxt & (zmax[i + 1] >= 5.0), np.clip(zmax[i + 1], 0.0, 74.9), np.nan)
        c40_now = v_now & (zmax[i] >= 40.0)

        fig, axes = plt.subplots(1, 4, figsize=(17.6, 4.45), facecolor="#ffffff")

        # (a) Pure IR 10.8 um
        ax0 = axes[0]
        im0 = ax0.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285)
        cb0 = fig.colorbar(im0, ax=ax0, fraction=0.043, pad=0.02, ticks=[210, 230, 250, 270])
        cb0.ax.tick_params(labelsize=7.5)
        cb0.set_label("K", fontsize=8, labelpad=2)
        _add_scalebar(ax0, cos_z, cs=cs, bar_km=100.0)
        ax0.set_title("(a) IR 10.8 µm", fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax0.set_xticks([]); ax0.set_yticks([])

        # (b) Pure WV 6.2 - IR 10.8
        ax1 = axes[1]
        im1 = ax1.imshow(btd, origin="upper", interpolation="nearest", cmap=BTD_CMAP, vmin=BTD_VMIN, vmax=BTD_VMAX)
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.043, pad=0.02, ticks=[-25, -15, -8, -3, 0, 3])
        cb1.ax.tick_params(labelsize=7.5)
        cb1.set_label("K", fontsize=8, labelpad=2)
        ax1.set_title("(b) WV 6.2 − IR 10.8", fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax1.set_xticks([]); ax1.set_yticks([])

        # (c) Continuous OPERA MaxZ DBZH at time t
        ax2 = axes[2]
        ax2.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.55)
        im2 = ax2.imshow(z_now, origin="upper", interpolation="nearest", cmap=DBZH_COLORS, norm=DBZH_NORM, alpha=0.90)
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.043, pad=0.02, ticks=[5, 15, 25, 35, 40, 50, 60])
        cb2.ax.tick_params(labelsize=7.5)
        cb2.set_label("dBZ", fontsize=8, labelpad=2)
        ax2.set_title("(c) OPERA DBZH (t)", fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax2.set_xticks([]); ax2.set_yticks([])

        # (d) Continuous OPERA MaxZ DBZH at t + 15 min (with subtle t Z>=40 contour for motion reference)
        ax3 = axes[3]
        ax3.imshow(ir, origin="upper", interpolation="nearest", cmap="gray_r", vmin=205, vmax=285, alpha=0.55)
        im3 = ax3.imshow(z_nxt, origin="upper", interpolation="nearest", cmap=DBZH_COLORS, norm=DBZH_NORM, alpha=0.90)
        if c40_now.any():
            ax3.contour(c40_now.astype(float), levels=[0.5], colors=["#0f172a"], linewidths=0.7, alpha=0.75)
        cb3 = fig.colorbar(im3, ax=ax3, fraction=0.043, pad=0.02, ticks=[5, 15, 25, 35, 40, 50, 60])
        cb3.ax.tick_params(labelsize=7.5)
        cb3.set_label("dBZ", fontsize=8, labelpad=2)
        lbl_d = "(d) OPERA DBZH (t₀ + 15 min)" if i == 5 else "(d) OPERA DBZH (t + 15 min)"
        ax3.set_title(lbl_d, fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax3.set_xticks([]); ax3.set_yticks([])

        fig.suptitle(
            f"{ts:%Y-%m-%d %H:%M} UTC  ·  {lat_c:.1f}°N, {lon_str}",
            fontsize=11.5,
            fontweight="semibold",
            color="#1e293b",
            y=0.985,
        )
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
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

    p40_sync = int((valid[:6] & np.isfinite(zmax[:6]) & (zmax[:6] >= 40.0)).sum())
    p40_t0 = int((valid[5] & np.isfinite(zmax[5]) & (zmax[5] >= 40.0)).sum())
    p40_fut = int((valid[6] & np.isfinite(zmax[6]) & (zmax[6] >= 40.0)).sum())
    area_km2 = float((p40_sync / 6.0) * px_area_km2)

    short_names = {
        "convective_positive": "CONV+",
        "hard_negative": "HARD-NEG",
        "stratiform_moderate": "STRAT",
        "clear_low": "CLEAR",
    }
    reg = str(row["regime"])
    return {
        "clip_id": str(row["clip_id"]),
        "split": str(row["split"]),
        "regime": reg,
        "regime_short": short_names.get(reg, reg.upper()),
        "label": f"{str(row['split']).upper()} · {str(row['start_time'])[:16]}",
        "title": f"{row['clip_id']} ({reg}, {lat_c:.1f}°N {lon_str})",
        "meta": f"Area Z≥40 ≈ {area_km2:,.0f} km²/fr | t₀={p40_t0} px → t₀+15m={p40_fut} px",
        "area_km2": round(area_km2, 1),
        "pos40_px": p40_sync,
        "fut_pos40_px": p40_fut,
        "cold_frac": float(row.get("cold_frac", 0.0)),
        "dir": f"cases/{row['clip_id']}",
        "frames": frame_names,
    }


def write_continuous_html(gallery_dir: Path, cases_meta: list[dict]) -> None:
    cases_json = json.dumps(cases_meta, ensure_ascii=False)
    doc = f"""<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OPERA–SEVIRI · Galleria Campo Continuo (Formato Pubblicazione)</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#475569; --acc:#0284c7; --line:#e2e8f0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:15px/1.5 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); }}
  header {{ background:#0f172a; color:#f8fafc; padding:18px 28px; }}
  header h1 {{ margin:0 0 4px; font-size:21px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:13.5px; }}
  main {{ max-width:1680px; margin:0 auto; padding:20px 24px 60px; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin-bottom:18px; }}
  #viewer {{ position:sticky; top:0; z-index:20; background:#fff; border:2px solid var(--acc); border-radius:10px; padding:14px; margin-bottom:18px; box-shadow:0 6px 18px rgba(15,23,42,.08); }}
  #viewer img {{ width:100%; border-radius:4px; background:#fff; display:block; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:9px; margin-top:10px; }}
  button, a.btn {{ border:1px solid #cbd5e1; background:#f8fafc; color:#0f172a; padding:6px 12px; border-radius:6px; cursor:pointer; font:inherit; font-size:13px; text-decoration:none; }}
  button.active, button.primary {{ background:var(--acc); color:#fff; border-color:var(--acc); }}
  .filters {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(360px,1fr)); gap:12px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:8px; overflow:hidden; cursor:pointer; transition:.12s; }}
  .card:hover {{ border-color:var(--acc); transform:translateY(-1px); }}
  .card.selected {{ border:2px solid var(--acc); }}
  .card img {{ width:100%; display:block; }}
  .card .meta {{ padding:8px 10px; font-size:12.5px; color:#334155; }}
  .badge {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; font-weight:600; color:#fff; margin-right:5px; }}
  .b-convective_positive {{ background:#059669; }}
  .b-hard_negative {{ background:#2563eb; }}
  .b-stratiform_moderate {{ background:#d97706; }}
  .b-clear_low {{ background:#64748b; }}
</style>
</head>
<body>
<header>
  <h1>OPERA–SEVIRI · Campo Continuo DBZH (24 Nuovi Esempi · Formato Pubblicazione)</h1>
  <p>(a) IR 10.8 µm · (b) WV 6.2 − IR 10.8 · (c) OPERA DBZH continuo a t (QI &gt; 0.05, post-clutter) · (d) OPERA DBZH a t + 15 min (con contorno sottile Z≥40 dBZ di t)</p>
</header>
<main>
  <div id="viewer">
    <div id="v-title" style="font-weight:700;margin-bottom:8px;">Seleziona un caso</div>
    <img id="v-img" src="" alt="Anteprima pubblicazione">
    <div class="controls">
      <button id="play-btn" class="primary">Play</button>
      <button id="prev-f">← Frame</button>
      <input id="f-slider" type="range" min="0" max="5" value="5" style="width:200px">
      <button id="next-f">Frame →</button>
      <span id="f-lbl" style="font-size:13px;color:#334155;font-weight:600;"></span>
      <a id="mp4-link" class="btn" href="#" target="_blank">Apri video MP4</a>
      <span id="v-meta" style="margin-left:auto;font-size:12.5px;color:#475569;"></span>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">24 nuovi esempi disgiunti (ordinati per area Z≥40 dBZ decrescente)</h2>
    <div class="filters">
      <button data-f="all" class="active">Tutti ({len(cases_meta)})</button>
      <button data-f="convective_positive">Convective Positive</button>
      <button data-f="hard_negative">Hard Negative</button>
      <button data-f="stratiform_moderate">Stratiform</button>
      <button data-f="clear_low">Clear / Low</button>
    </div>
    <div id="grid" class="grid"></div>
  </div>
</main>
<script>
const CASES = {cases_json};
const STEP_LABELS = ['t₀−75m → t₀−60m','t₀−60m → t₀−45m','t₀−45m → t₀−30m','t₀−30m → t₀−15m','t₀−15m → t₀','t₀ → t₀+15m (target futuro)'];
let cur = 0, fr = 5, timer = null, filter = 'all';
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
  fLbl.textContent = 'Frame ' + (fr+1) + '/6 · ' + (STEP_LABELS[fr] || '');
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
    d.innerHTML = `<img loading="lazy" src="${{c.dir}}/f5.png" alt="${{c.clip_id}}">
      <div class="meta"><span class="badge b-${{c.regime}}">${{c.regime_short}}</span><b>${{c.label}}</b><br>${{c.meta}}</div>`;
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
    parser = argparse.ArgumentParser(description="Render publication-grade continuous OPERA-SEVIRI gallery")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--seviri-root", type=Path, default=DEFAULT_SEVIRI_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    ddir: Path = args.dataset_dir
    gdir: Path = args.out_dir or (ddir / "gallery_continuous")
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

    selected = select_fresh_continuous_examples(ddir, opera_root)
    print(f"[ContinuousGallery] Rendering {len(selected)} publication-grade fresh clips...", flush=True)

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
                    x_wl[x0 : x0 + 224], y_nu[y0 : y0 + 224], seviri_wkt, subgrid=3, halo_px=12
                )
                subgrid_cache[(y0, x0)] = sm
            meta = render_continuous_clip(
                row, reader, opera_root, sm, clutter_mask, geom_4ch,
                gdir / "cases" / str(row["clip_id"]), ffmpeg_bin=ffmpeg_bin,
            )
            cases_meta.append(meta)
            if idx % 6 == 0 or idx == len(selected):
                print(f"  [ContinuousGallery] {idx}/{len(selected)} rendered ({row['clip_id']})", flush=True)
    finally:
        reader.close()

    cases_meta.sort(key=lambda c: (-c["area_km2"], -c["pos40_px"], -c["fut_pos40_px"], -c["cold_frac"]))
    write_continuous_html(gdir, cases_meta)
    print(f"[DONE] Publication continuous gallery written to {gdir / 'index.html'} ({len(cases_meta)} cases)", flush=True)


if __name__ == "__main__":
    main()
