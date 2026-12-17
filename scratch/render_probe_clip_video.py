#!/usr/bin/env python3
"""Render a multi-model animated comparison video and GIF across all 16 frames for test sample 18."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.animation as animation

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "results" / "local_probe_loki" / "three_head_dataset"
PROBES_DIR = ROOT / "results" / "local_probe_loki" / "three_head_probes"
OUT_DIR = ROOT / "results" / "local_probe_loki" / "animated_clips"
OUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = json.loads((DS_DIR / "manifest.json").read_text())
sample_idx = 18
meta = manifest["samples"][sample_idx]
clip_path = DS_DIR / meta["clip"]
clip = np.load(clip_path, mmap_mode="r")  # (16, 7, 224, 224)

# Load model predictions
leo_path = PROBES_DIR / "Compare-Base-131K-future" / f"example_{sample_idx:05d}.npz"
rand_path = PROBES_DIR / "E0-Rand" / f"example_{sample_idx:05d}.npz"
rgb_path = PROBES_DIR / "E1-Joint3" / f"example_{sample_idx:05d}.npz"

arc_leo = np.load(leo_path)
arc_rand = np.load(rand_path)
arc_rgb = np.load(rgb_path)

palette_rdt = ['#1e293b', '#3b82f6', '#fae014', '#ff8800', '#eb0055']
cmap_rdt = ListedColormap(palette_rdt); cmap_rdt.set_bad('#64748b')
norm_rdt = BoundaryNorm(np.arange(6) - 0.5, 5)
rdt_labels = ['Background', 'Cold non-conv', 'Growing', 'Mature', 'Overshooting Top']

palette_ct = ['#1e293b', '#f59e0b', '#10b981', '#ef4444', '#06b6d4']
cmap_ct = ListedColormap(palette_ct); cmap_ct.set_bad('#64748b')
norm_ct = BoundaryNorm(np.arange(6) - 0.5, 5)
ct_labels = ['Clear', 'Low cloud', 'Mid cloud', 'High opaque', 'Cirrus']

num_frames = 16
fig, axes = plt.subplots(2, 5, figsize=(18, 7.5), layout='constrained', dpi=120)

def get_frame_artists(t):
    artists = []
    # Row 0: RDT
    # Col 0: IR 10.8
    axes[0, 0].clear()
    im_ir = axes[0, 0].imshow(clip[t, 4], cmap='gray_r', vmin=205, vmax=300)
    axes[0, 0].set_title(f'IR 10.8 µm · t={t*5} min', fontsize=10, fontweight='bold')
    axes[0, 0].axis('off')

    # Col 1: Teacher RDT
    axes[0, 1].clear()
    val_rdt = arc_leo['target_rdt'][t] != 255
    axes[0, 1].imshow(np.ma.array(arc_leo['target_rdt'][t], mask=~val_rdt), cmap=cmap_rdt, norm=norm_rdt, interpolation='nearest')
    axes[0, 1].set_title('RDT · Teacher (Ground Truth)', fontsize=10, fontweight='bold')
    axes[0, 1].axis('off')

    # Col 2: Leonardo SSL RDT
    axes[0, 2].clear()
    axes[0, 2].imshow(np.ma.array(arc_leo['prediction_rdt'][t], mask=~val_rdt), cmap=cmap_rdt, norm=norm_rdt, interpolation='nearest')
    axes[0, 2].set_title('RDT · Leonardo SSL (From Scratch)', fontsize=10, fontweight='bold', color='#1d4ed8')
    axes[0, 2].axis('off')

    # Col 3: Random Control RDT
    axes[0, 3].clear()
    axes[0, 3].imshow(np.ma.array(arc_rand['prediction_rdt'][t], mask=~val_rdt), cmap=cmap_rdt, norm=norm_rdt, interpolation='nearest')
    axes[0, 3].set_title('RDT · Controllo Random', fontsize=10, fontweight='bold', color='#475569')
    axes[0, 3].axis('off')

    # Col 4: Kinetics RGB RDT
    axes[0, 4].clear()
    axes[0, 4].imshow(np.ma.array(arc_rgb['prediction_rdt'][t], mask=~val_rdt), cmap=cmap_rdt, norm=norm_rdt, interpolation='nearest')
    axes[0, 4].set_title('RDT · Kinetics RGB (Autori)', fontsize=10, fontweight='bold', color='#b91c1c')
    axes[0, 4].axis('off')

    # Row 1: CT (Cloud Type)
    # Col 0: Water Vapor WV 6.2
    axes[1, 0].clear()
    axes[1, 0].imshow(clip[t, 0], cmap='Blues_r', vmin=215, vmax=250)
    axes[1, 0].set_title(f'WV 6.2 µm · t={t*5} min', fontsize=10, fontweight='bold')
    axes[1, 0].axis('off')

    # Col 1: Teacher CT
    axes[1, 1].clear()
    val_ct = arc_leo['target_ct'][t] != 255
    axes[1, 1].imshow(np.ma.array(arc_leo['target_ct'][t], mask=~val_ct), cmap=cmap_ct, norm=norm_ct, interpolation='nearest')
    axes[1, 1].set_title('CT · Teacher (Ground Truth)', fontsize=10, fontweight='bold')
    axes[1, 1].axis('off')

    # Col 2: Leonardo SSL CT
    axes[1, 2].clear()
    axes[1, 2].imshow(np.ma.array(arc_leo['prediction_ct'][t], mask=~val_ct), cmap=cmap_ct, norm=norm_ct, interpolation='nearest')
    axes[1, 2].set_title('CT · Leonardo SSL (From Scratch)', fontsize=10, fontweight='bold', color='#1d4ed8')
    axes[1, 2].axis('off')

    # Col 3: Random Control CT
    axes[1, 3].clear()
    axes[1, 3].imshow(np.ma.array(arc_rand['prediction_ct'][t], mask=~val_ct), cmap=cmap_ct, norm=norm_ct, interpolation='nearest')
    axes[1, 3].set_title('CT · Controllo Random', fontsize=10, fontweight='bold', color='#475569')
    axes[1, 3].axis('off')

    # Col 4: Kinetics RGB CT
    axes[1, 4].clear()
    axes[1, 4].imshow(np.ma.array(arc_rgb['prediction_ct'][t], mask=~val_ct), cmap=cmap_ct, norm=norm_ct, interpolation='nearest')
    axes[1, 4].set_title('CT · Kinetics RGB (Autori)', fontsize=10, fontweight='bold', color='#b91c1c')
    axes[1, 4].axis('off')

    fig.suptitle(f"{meta['period_label']} · Slot {t+1}/16 (t = +{t*5} min / 75 min totali) · Fine clip: {meta['end_time'][:16].replace('T', ' ')} UTC\nRiga 1: RDT (Convezione e Overshooting Top) · Riga 2: CT (Tipo di Nube e Cirri)",
                 fontsize=12, fontweight='bold')

def update(frame):
    get_frame_artists(frame)
    return []

# Generate animation
ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=400, blit=False)

gif_path = OUT_DIR / f"convective_clip_{meta['id']}_16frames.gif"
mp4_path = OUT_DIR / f"convective_clip_{meta['id']}_16frames.mp4"

print(f"Rendering GIF animation ({num_frames} frames)...", flush=True)
ani.save(gif_path, writer='pillow', fps=2.5)
print(f"Saved GIF: {gif_path}", flush=True)

try:
    print(f"Rendering MP4 video...", flush=True)
    ani.save(mp4_path, writer='ffmpeg', fps=2.5, dpi=120)
    print(f"Saved MP4: {mp4_path}", flush=True)
except Exception as e:
    print(f"MP4 rendering skipped or failed: {e}", flush=True)

plt.close(fig)
print("Rendering completed successfully!")
