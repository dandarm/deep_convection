import json
from pathlib import Path
import nbformat

NB_PATH = Path("notebooks/study_seviri_cloud_mask_probe.ipynb")

nb = nbformat.read(NB_PATH, as_version=4)

new_cell_source = """def plot_multi_period_reconstructions(suite, time_index=15):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    ds_dir = Path(suite['plan']['dataset'])
    manifest_path = ds_dir / 'manifest.json'
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    samples = manifest['samples']
    palette = {
        'cma': ['#1e293b', '#f1f5f9'],
        'ct': ['#1e293b', '#f59e0b', '#10b981', '#ef4444', '#06b6d4'],
        'rdt': ['#1e293b', '#3b82f6', '#fae014', '#ff8800', '#eb0055'],
    }
    leo_run = suite['runs'].get('Compare-Base-131K-future')
    rgb_run = suite['runs'].get('E1-Joint3')
    rand_run = suite['runs'].get('E0-Rand')
    
    # Pick primary run to get example file list
    primary_run = leo_run if (leo_run and leo_run.get('result')) else rgb_run
    if not primary_run or not primary_run.get('result'):
        return
        
    files = sorted(primary_run['directory'].glob('example_*.npz'))
    for fpath in files:
        idx = int(fpath.stem.removeprefix('example_'))
        if idx >= len(samples):
            continue
        meta = samples[idx]
        clip = np.load(ds_dir / meta['clip'], mmap_mode='r')
        
        # Load available models
        arcs = {}
        for key, run in [('leo', leo_run), ('rgb', rgb_run), ('rand', rand_run)]:
            if run and run.get('result'):
                p = run['directory'] / fpath.name
                if p.exists():
                    arcs[key] = np.load(p)
                    
        try:
            # Columns: IR, Teacher, Leonardo SSL, Kinetics RGB, Random
            models_to_show = []
            if 'leo' in arcs:
                models_to_show.append((arcs['leo'], 'Leonardo SSL (SEVIRI from scratch)'))
            if 'rgb' in arcs:
                models_to_show.append((arcs['rgb'], 'Kinetics RGB (Preaddestrato naturale)'))
            if 'rand' in arcs:
                models_to_show.append((arcs['rand'], 'Controllo Random (Encoder a caso)'))
                
            ncols = 2 + len(models_to_show) # IR + Teacher + models
            ref_arc = list(arcs.values())[0]
            heads = [h for h in three.CLASS_NAMES if f'target_{h}' in ref_arc.files]
            
            fig, axes = plt.subplots(len(heads), ncols, figsize=(3.7 * ncols + 1.4, 3.4 * len(heads)), layout='constrained')
            ir_frames = [(0, 't=0 min (frame 1)'), (7, 't=+35 min (frame 8)'), (time_index, 't=+75 min (frame 16)')]
            
            for row, head in enumerate(heads):
                t_idx, t_lbl = ir_frames[min(row, len(ir_frames) - 1)]
                axes[row, 0].imshow(clip[t_idx, 4], cmap='gray_r', vmin=205, vmax=305)
                axes[row, 0].set_title(f'IR 10.8 µm · {t_lbl}', fontsize=9.5)
                axes[row, 0].axis('off')
                
                cmap = ListedColormap(palette[head]); cmap.set_bad('#64748b')
                norm = BoundaryNorm(np.arange(len(three.CLASS_NAMES[head]) + 1) - 0.5, len(three.CLASS_NAMES[head]))
                valid = ref_arc[f'target_{head}'][time_index] != 255
                
                panels = [(ref_arc[f'target_{head}'][time_index], f'{head.upper()} · Originale (Teacher)')]
                for arc, title in models_to_show:
                    panels.append((arc[f'prediction_{head}'][time_index], f'{head.upper()} · {title}'))
                    
                for col, (arr, title) in enumerate(panels, start=1):
                    masked = np.ma.array(arr, mask=~valid)
                    im = axes[row, col].imshow(masked, cmap=cmap, norm=norm, interpolation='nearest')
                    axes[row, col].set_title(title, fontsize=9.5)
                    axes[row, col].axis('off')
                    
                cbar = fig.colorbar(im, ax=axes[row, 1:].tolist(), ticks=range(len(three.CLASS_NAMES[head])), fraction=0.02, pad=0.015)
                cbar.ax.set_yticklabels(three.CLASS_NAMES[head])
                cbar.ax.tick_params(labelsize=8)
                
            period = meta.get('period_label', meta.get('period_tag', meta['day']))
            loc = f"lat {meta['center_lat']:.1f}°, lon {meta['center_lon']:.1f}°" if 'center_lat' in meta else f"crop ({meta['canonical_y']}, {meta['canonical_x']})"
            fig.suptitle(f"{period} · {meta['end_time'][:16].replace('T', ' ')} UTC · {loc} (OT={meta.get('contains_ot', False)})", fontsize=11.5, fontweight='bold')
            show_three(fig, f"convective_reconstruction_{meta['id']}.png")
        finally:
            for arc in arcs.values():
                arc.close()

plot_multi_period_reconstructions(THREE_SUITE)
"""

for i, cell in enumerate(nb.cells):
    if cell.cell_type == "code" and "plot_multi_period_reconstructions" in cell.source:
        cell.source = new_cell_source
        print(f"Updated cell {i} with ListedColormap and BoundaryNorm imports")
        break

nbformat.write(nb, NB_PATH)
print("Saved updated notebook successfully!")
