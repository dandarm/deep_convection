import json
from pathlib import Path
import nbformat

NB_PATH = Path("notebooks/study_seviri_cloud_mask_probe.ipynb")
nb = nbformat.read(NB_PATH, as_version=4)

# 1. Update Cell 13 Markdown
cell_13_text = """## Esempi spaziali sul test

Gli esempi provengono da posizioni fissate nell’elenco ordinato delle clip di test del protocollo storico mono-task a 10 frame (`cloud_mask_probe_20261031`).

> [!NOTE]
> **Identità del modello "Pretrained" in questa sezione storica:**
> Il modello indicato come `Pretrained` (`small_videomae_rgb7ch`) è il checkpoint VideoMAE preaddestrato dagli autori originali su video naturali RGB (**Kinetics-400**, `MCG-NJU/videomae-small-finetuned-kinetics`) e successivamente adattato a 7 canali SEVIRI mediante media e replica dei pesi RGB su tutti i canali ($\\\\frac{1}{7}\\\\sum T_c$).
> Poiché non conosce la termodinamica atmosferica e la mediazione spettrale cancella le differenze tra canali di vapore acqueo e infrarosso (BTD), questo modello ottiene una ricostruzione peggiore persino del controllo random (`Cloud IoU = 0.475` contro `0.628` del controllo random).
> 
> **Distinzione dal modello nostro preaddestrato from scratch:**
> Il nostro modello scientifico principale è invece addestrato direttamente sui 7 canali SEVIRI **from scratch** sul cluster Cineca Leonardo (`ddp_spaced_iou020_base_future_250_20261110`, 131.072 clip per 250 epoche con obiettivo future prediction). Tale modello opera sul protocollo canonico a 16 frame (`T=16`) ed è valutato approfonditamente nella sezione successiva **Three-Head Probing** (dove ottiene per CMA un IoU di **0.941**, superando nettamente sia il random che il modello Kinetics).

Le colonne mostrano IR 10.8 µm, il target CMA e le probabilità di nube del modello Kinetics RGB e del controllo casuale. Nel campo IR, la scala comune copre 210–300 K e i valori più freddi appaiono più chiari. Per target e probabilità, il bianco indica zero e il blu scuro uno. La maschera CMA descrive quindi due classi, mentre le predizioni mostrano il grado di probabilità assegnato alla nube. Date e posizioni dei ritagli sono riportate dopo la figura.

La testa decodifica separatamente i pixel di ciascuna patch. Questa struttura può produrre discontinuità lungo bordi distanziati di 16 pixel, visibili nelle mappe di probabilità. Il confronto mantiene la stessa testa per tutti gli encoder."""

nb.cells[13].source = cell_13_text

# 2. Update Cell 14 Code to explicitly label columns
cell_14_code = """if selected_case is not None:
    figure, example_metadata = plot_examples(RESULTS, selected_case)
    # Rinomina esplicitamente i titoli per distinguere il modello Kinetics dagli autori dal controllo random
    for line in range(len(figure.axes) // 4):
        figure.axes[line * 4 + 2].set_title('Kinetics RGB (Autori VideoMAE)')
        figure.axes[line * 4 + 3].set_title('Controllo Random')
    plt.show()
    for index, description in enumerate(example_metadata, 1):
        print(f'Esempio {index}: {description}')"""

nb.cells[14].source = cell_14_code

# 3. Update Cell 19 Markdown to include Leonardo from-scratch model
cell_19_text = nb.cells[19].source
if "Compare-Base-131K-future" not in cell_19_text:
    addition = """

**Compare-Base-131K-future** è il nostro modello VideoMAE-Base preaddestrato **from scratch** sul cluster Cineca Leonardo su 131.072 clip SEVIRI per 250 epoche con obiettivo di future prediction a 7 canali. I suoi pesi dell'encoder restano rigorosamente congelati (`frozen`), e le sue feature alimentano la medesima testa 3D FPN condivisa per valutare la decodificabilità delle rappresentazioni atmosferiche apprese rispetto ai controlli casuale e RGB."""
    nb.cells[19].source = cell_19_text + addition

# 4. Update Cell 20 Code to include Compare-Base-131K-future in FROZEN_NAMES and learning_figure
cell_20_code = """FROZEN_NAMES = ["E0-Rand", "E0-RGB", "E1-Single-cma", "E1-Single-ct", "E1-Single-rdt", "E1-Joint3", "Compare-Base-131K-future"]
show_three(three.learning_figure(THREE_SUITE, names=FROZEN_NAMES), "frozen_validation_losses.png")
show_three(three.comparison_figure(THREE_SUITE, FROZEN_NAMES, "Frozen-encoder class agreement"), "frozen_class_iou.png")
show_three(three.comparison_figure(THREE_SUITE, FROZEN_NAMES, "Frozen-encoder class F1", metric="f1"), "frozen_class_f1.png")
show_three(three.active_convection_figure(THREE_SUITE, FROZEN_NAMES), "frozen_active_convection_csi.png")
show_three(three.brier_figure(THREE_SUITE, FROZEN_NAMES), "frozen_rdt_brier.png")
current_result_summary = three.result_summary_text(THREE_SUITE)
if current_result_summary:
    display(Markdown(current_result_summary))"""

nb.cells[20].source = cell_20_code

nbformat.write(nb, NB_PATH)
print("Updated notebook cells 13, 14, 19, 20 successfully!")
