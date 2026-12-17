import json
from pathlib import Path
import nbformat

NB_PATH = Path("notebooks/study_seviri_cloud_mask_probe.ipynb")
nb = nbformat.read(NB_PATH, as_version=4)

cell_26_md = """### Video di ricostruzione temporale a 16 frame (CMA, CT, RDT)

I precedenti pannelli statici a tre fotogrammi (frame 1, 8, 16) sono stati rimossi e sostituiti da **video sincronizzati su tutti i 16 frame consecutivi** (cadenza di 5 minuti, 75 minuti totali per clip).

- La colonna sinistra mostra tre campi fisici SEVIRI **allo stesso istante $t$** delle maschere: `IR 10.8 µm` (accanto a CMA), `WV 6.2 µm` (accanto a CT/cirri) e `BTD WV 6.2 − IR 10.8` (accanto a RDT/convezione profonda).
- Per non comprimere sei colonne nello stesso fotogramma, per ogni clip di test sono riprodotti **due video distinti a 5 colonne**:
  1. **Confronto Leonardo (131K vs 10K Spaced vs Random):** `SEVIRI` · `Originale (Teacher)` · `Leonardo 131K` · `Leonardo 10K Spaced` · `Controllo Random`.
  2. **Confronto con Kinetics RGB:** `SEVIRI` · `Originale (Teacher)` · `Leonardo 131K` · `Kinetics RGB (Autori)` · `Controllo Random`.
- La galleria contiene **15 clip held-out**: le **6 clip originali del test set** (inclusa la clip #6 di stratocumuli marini `20220628T1750_496_112`) più **9 clip aggiuntive** estratte dalle stesse finestre temporali held-out su regimi meteorologici diversi (innesco/crescita convettiva, nuclei maturi/OT secondari, cirri estesi, nubi basse stratiformi e transizioni sereno/nuvoloso)."""

cell_27_code = """from IPython.display import HTML, display

def display_reconstruction_videos(figures_dir):
    videos_dir = Path(figures_dir) / 'videos'
    catalog_path = videos_dir / 'video_catalog.json'
    if not catalog_path.exists():
        print('Catalogo video non trovato:', catalog_path)
        return

    catalog = json.loads(catalog_path.read_text())['clips']
    total_mb = sum(c.get('vid_kinetics_kb', 0) + c.get('vid_leonardo_kb', 0) for c in catalog) / 1024.0

    def video_tag(rel_path_str, prefix='../'):
        src = prefix + rel_path_str
        return (
            f'<video controls loop muted playsinline preload="metadata" '
            f'style="width:100%;max-width:1180px;border:1px solid #cbd5e1;border-radius:6px;background:#0f172a;">'
            f'<source src="{src}" type="video/mp4">'
            f'</video>'
        )

    print(f'Galleria video caricata: {len(catalog)} clip held-out ({len(catalog)*2} video MP4, {total_mb:.1f} MB totali).')

    sections = [
        ('Clip originali del test set (6 esempi core)', [c for c in catalog if c.get('source_kind') == 'core_test']),
        ('Esempi aggiuntivi held-out su regimi diversi (9 clip extra)', [c for c in catalog if c.get('source_kind') != 'core_test']),
    ]

    standalone_blocks = [
        '<!DOCTYPE html><html lang="it"><head><meta charset="utf-8"><title>Galleria Video Probing SEVIRI (15 Clip)</title>'
        '<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1240px;margin:24px auto;padding:0 16px;color:#0f172a;background:#ffffff;}'
        'h2{border-bottom:2px solid #334155;padding-bottom:6px;margin-top:32px;}</style></head><body>'
        '<h1>Galleria Video di Ricostruzione a 16 Frame — Probing 3 Teste (CMA, CT, RDT)</h1>'
        f'<p>{len(catalog)} clip held-out ({len(catalog)*2} video MP4 sincronizzati su 75 minuti, dt = 5 min).</p>'
    ]

    for sec_title, items in sections:
        if not items:
            continue
        display(HTML(f'<h3 style="margin-top:24px;border-bottom:2px solid #334155;padding-bottom:4px;">{sec_title}</h3>'))
        standalone_blocks.append(f'<h2>{sec_title}</h2>')
        for i, c in enumerate(items, 1):
            loc = f"lat {c['center_lat']:.1f}°, lon {c['center_lon']:.1f}°"
            header = (
                f"<div style='margin:18px 0 8px 0;padding:8px 12px;background:#f8fafc;border-left:4px solid #1d4ed8;border-radius:4px;'>"
                f"<strong>Clip {i}/{len(items)} · {c['id']}</strong> — {c['period_label']} ({loc})<br>"
                f"<span style='color:#475569;font-size:0.92em;'>Regime: <b>{c.get('regime_note', '')}</b> · "
                f"Finestra: {c['start_time'][:16].replace('T', ' ')} → {c['end_time'][:16].replace('T', ' ')} UTC · OT={c.get('contains_ot', False)}</span>"
                f"</div>"
            )
            details_attr = " open" if c.get('source_kind') == 'core_test' else ""

            def make_block(prefix):
                return (
                    header
                    + "<div style='margin-bottom:6px;font-weight:600;color:#047857;'>▶ Confronto Leonardo 131K vs Leonardo 10K Spaced vs Controllo Random</div>"
                    + video_tag(c['vid_leonardo'], prefix=prefix)
                    + f"<details{details_attr} style='margin-top:6px;margin-bottom:16px;'>"
                    + "<summary style='cursor:pointer;font-weight:600;color:#1d4ed8;'>▶ Confronto Leonardo 131K vs Kinetics RGB (Autori VideoMAE) vs Controllo Random</summary>"
                    + "<div style='margin-top:6px;'>" + video_tag(c['vid_kinetics'], prefix=prefix) + "</div>"
                    + "</details>"
                )

            display(HTML(make_block(prefix='../')))
            # For standalone gallery.html located inside videos/, paths are bare filenames
            leo_name = Path(c['vid_leonardo']).name
            kin_name = Path(c['vid_kinetics']).name
            standalone_blocks.append(
                header
                + "<div style='margin-bottom:6px;font-weight:600;color:#047857;'>▶ Confronto Leonardo 131K vs Leonardo 10K Spaced vs Controllo Random</div>"
                + video_tag(leo_name, prefix='')
                + f"<details{details_attr} style='margin-top:6px;margin-bottom:16px;'>"
                + "<summary style='cursor:pointer;font-weight:600;color:#1d4ed8;'>▶ Confronto Leonardo 131K vs Kinetics RGB (Autori VideoMAE) vs Controllo Random</summary>"
                + "<div style='margin-top:6px;'>" + video_tag(kin_name, prefix='') + "</div>"
                + "</details>"
            )

    standalone_blocks.append('</body></html>')
    gallery_html = videos_dir / 'gallery.html'
    gallery_html.write_text('\\n'.join(standalone_blocks), encoding='utf-8')
    print(f'Galleria HTML standalone salvata in: {gallery_html}')

display_reconstruction_videos(THREE_FIGURES)"""

nb.cells[26].source = cell_26_md
nb.cells[27].source = cell_27_code

nbformat.write(nb, NB_PATH)
print("Updated notebook cells 26 and 27 cleanly!")
