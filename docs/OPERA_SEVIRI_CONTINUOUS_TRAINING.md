# Da VideoMAE preaddestrato al campo continuo OPERA a +15 minuti

**21 dicembre 2026 · Guida all’avvio del probing su SEVIRI**

L’obiettivo è stimare dalla storia satellitare la riflettività del primo composito OPERA successivo. Il punto di partenza è un encoder VideoMAE preaddestrato su SEVIRI, scelto nell’ambiente remoto e mantenuto congelato. L’esempio esegue un aggiornamento del solo decoder su una clip reale. Il ciclo multi-epoca per questo target futuro resta da implementare.

## 1. Quale campo si stima

La [galleria nativa](../scripts/render_opera_raw_gallery.py) visualizza la DBZH del composito a 2 km, senza filtri aggiuntivi. Per un primo esperimento sulla griglia satellitare proponiamo **il massimo continuo di riflettività valida nell’impronta di ciascun pixel SEVIRI**, senza smoothing spaziale. È il campo `z_max_dbz` già prodotto da [build_clip_opera_targets](../src/emma_gpm/opera_dataset.py#L638). L’uscita ha 224 × 224 valori. Questa riduzione conserva i picchi ma può dare lo stesso valore a un picco isolato e a un nucleo esteso. Non equivale alla ricostruzione della griglia radar nativa.

| Passaggio | Convenzione del primo esempio |
|---|---|
| Input | 16 frame ogni 5 minuti da t₀ − 75 min a t₀, con sette canali SEVIRI |
| Osservazione futura | Composito nominale a t₀ + 15 min, con acquisizioni ODYSSEY fra t₀ + 5 e t₀ + 20 min |
| Controllo qualità | QI > 0,2 sugli echi rilevati, mappa di clutter del training, controllo temporale e copertura minima 0,5 come in v1 |
| Target | Massimo sui campioni validi della griglia 3×3, in dBZ, senza gaussiana o smoothstep |
| Supporto | `valid_mask` radar e riflettività finita. La disponibilità di `soft_target` non condiziona la regressione |
| Valore appreso | `clip(z_max_dbz, 0, 65) / 65`, con uscita lineare, Huber con transizione a 5 dBZ |

Il taglio 0–65 dBZ è una scelta iniziale. Raggruppa al fondo gli `undetect` validi, codificati con −32 dBZ, e gli echi negativi. Sopra 65 dBZ la risposta satura. La conversione per le mappe è `65 × pred`, con eventuale limite alla scala visualizzata. La previsione rappresenta un indice di riflettività in dBZ entro questo intervallo, non una probabilità calibrata. I valori radar originali, gli stati e la copertura rimangono disponibili per interpretare gli errori. I pixel mancanti o esclusi dal QC non partecipano alla loss.

La scelta del massimo e dei limiti è modificabile. L’[analisi del preprocessing](OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY_analisi.md) discute l’effetto dell’aggregazione e della copertura. Una soglia a 40 o 50 dBZ è utile per verificare la localizzazione dei nuclei senza binarizzare il target di training.

## 2. Preparazione nell’ambiente remoto

La guida non seleziona un run SSL. Il percorso dell’encoder e quello delle statistiche sono parametri indipendenti perché gli export possono avere layout diversi. Le statistiche devono provenire dallo stesso training SSL del modello scelto.

| Variabile d’ambiente | Contenuto atteso |
|---|---|
| `VIDEOMAE_SOURCE` | Sorgente remota compatibile con [make_encoder](../src/emma_gpm/three_head_model.py#L19) e con il caricatore in [ssl_model.py](../src/emma_gpm/ssl_model.py) |
| `SSL_STATS` | JSON con `channels`, `global_mean_k`, `global_std_k` del pretraining |
| `OPERA_DATASET` | Directory v1 con `protocol.json`, `manifests/train.csv`, `view_geometry.npz` e `clutter_map_train_only.npz` |
| `SEVIRI_ROOT` | Archivio con giornate `YYYY/YYYYMMDD.zarr` e attributo `projection_wkt` |
| `OPERA_ROOT` | Archivio H5 ODYSSEY con struttura `YYYY/MM/DD/OPERA/COMP/` |

L’esempio presuppone un encoder a 12 blocchi compatibile con [SubPatchFPN3D](../src/emma_gpm/subpatch_probe.py), patch 16×16, tubelet di due frame e larghezza letta dalla configurazione. Il decoder usa soltanto le feature dei blocchi 3, 6, 9 e 12. Per una variante remota con diversa profondità, griglia o formato di esportazione, la compatibilità va verificata prima di riutilizzare l’esempio.

L’ordine dei canali è `WV_062, WV_073, IR_087, IR_097, IR_108, IR_120, IR_134`. Il lettore usa le coordinate per l’orientamento nord in alto e ovest a sinistra. Una sola trasformazione globale si applica ai valori in kelvin. Le clip incomplete o riordinate sono escluse. Nessun campo radar, geometrico o RDT entra nel modello. La geometria serve alla costruzione offline delle etichette.

## 3. Un passo di training su una clip

Il blocco seguente è autonomo una volta configurate le cinque variabili e l’ambiente Python del progetto. Dalla radice del repository, su Linux, si può estrarre ed eseguire il blocco direttamente dal documento. Il comando usa CPU e non scrive pesi.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
awk '/^```python$/{p=1; next} /^```$/{p=0} p' docs/OPERA_SEVIRI_CONTINUOUS_TRAINING.md | python -
```

I sei file radar usati qui terminano **al frame futuro**. I primi cinque servono solo alla verifica offline degli echi bloccati, che richiede almeno quattro osservazioni. Il target è l’ultimo elemento di questa nuova sequenza. L’ultimo elemento degli NPZ sincroni di v1 coinciderebbe invece con t₀.

```python
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch import nn
from emma_gpm.opera_dataset import build_clip_opera_targets, precompute_crop_opera_subgrid
from emma_gpm.seviri_clips import SeviriZarrClipReader
from emma_gpm.subpatch_probe import SubPatchFPN3D
from emma_gpm.three_head_model import make_encoder

torch.manual_seed(42)
torch.set_num_threads(4)
root = Path(os.environ["OPERA_DATASET"])
source = Path(os.environ["VIDEOMAE_SOURCE"])
protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
stats = json.loads(Path(os.environ["SSL_STATS"]).read_text(encoding="utf-8"))
assert stats["channels"] == protocol["channels"]
row = pd.read_csv(root / "manifests/train.csv").iloc[0]
start, t0 = pd.Timestamp(row.start_time), pd.Timestamp(row.end_time)
assert t0 - start == pd.Timedelta(minutes=75)
future = t0 + pd.Timedelta(minutes=15)
seviri = Path(os.environ["SEVIRI_ROOT"])
reader = SeviriZarrClipReader(seviri, num_frames=16, cadence_minutes=5, crop_size=224)
try:
    clip = reader.load(row.start_time, origin_y=int(row.origin_y_native),
                       origin_x=int(row.origin_x_native),
                       global_mean=stats["global_mean_k"], global_std=stats["global_std_k"])
finally:
    reader.close()
assert clip.shape == (16, 7, 224, 224) and np.isfinite(clip).all()

with xr.open_zarr(seviri / start.strftime("%Y/%Y%m%d.zarr"), consolidated=True) as day:
    wkt = day.attrs["projection_wkt"]
x, y = int(row.x_wl0), int(row.y_nu0)
with np.load(root / "view_geometry.npz") as g:
    grid = precompute_crop_opera_subgrid(g["x_wl"][x:x+224], g["y_nu"][y:y+224],
                                        wkt, subgrid=3, halo_px=20)
times = pd.date_range(end=future, periods=6, freq="15min")
paths = [Path(os.environ["OPERA_ROOT"]) / t.strftime("%Y/%m/%d/OPERA/COMP/OPERA@%Y%m%dT%H%M@0@DBZH_QIND.h5")
         for t in times]
assert all(p.is_file() for p in paths), paths
with np.load(root / "clutter_map_train_only.npz") as c:
    radar = build_clip_opera_targets(paths, grid, clutter_mask_full=c["clutter_mask"],
                                     qi_min=0.2, valid_frac_min=0.5)
z = torch.from_numpy(radar["z_max_dbz"][-1].astype("float32"))[None]
valid = torch.from_numpy(radar["valid_mask"][-1])[None] & torch.isfinite(z)
assert valid.any()
target = z.clamp(0, 65) / 65

encoder, provenance = make_encoder(str(source), kind="pretrained")
encoder.requires_grad_(False).eval()
cfg = encoder.config
assert (cfg.num_channels, cfg.num_frames, cfg.tubelet_size, cfg.patch_size) == (7, 16, 2, 16)
with torch.no_grad():
    states = encoder(torch.as_tensor(clip, dtype=torch.float32)[None],
                     output_hidden_states=True).hidden_states
    features = [states[i].reshape(1, 8, 14, 14, cfg.hidden_size).permute(0, 4, 1, 2, 3)
                for i in (3, 6, 9, 12)]

decoder = nn.Sequential(
    SubPatchFPN3D(cfg.hidden_size, out_channels=48),
    nn.Conv3d(48, 4, kernel_size=(16, 1, 1)),
    nn.Flatten(1, 2),
    nn.PixelShuffle(2),
)
optimizer = torch.optim.AdamW(decoder.parameters(), lr=3e-4, weight_decay=0.05)
optimizer.zero_grad(set_to_none=True)
pred = decoder(features).squeeze(1)
assert pred.shape == target.shape == (1, 224, 224)
loss = nn.HuberLoss(delta=5/65)(pred[valid], target[valid])
assert torch.isfinite(loss)
loss.backward()
assert all(p.grad is None for p in encoder.parameters())
norm = nn.utils.clip_grad_norm_(decoder.parameters(), 1.0, error_if_nonfinite=True)
assert norm > 0
optimizer.step()
print(row.clip_id, future, int(valid.sum()), int((valid & (z >= 40)).sum()), loss.item())
```

Il decoder spaziale produce `(B, 48, 16, 112, 112)`. La convoluzione temporale con kernel di lunghezza 16 combina tutta la storia in quattro canali su un solo istante. PixelShuffle li dispone in una mappa a risoluzione doppia. La corrispondenza con il futuro è determinata dall’etichetta associata alla clip. Il decoder non riceve i sette canali grezzi, nemmeno attraverso connessioni laterali.

Il risultato atteso è una riga con identificativo della clip, tempo futuro, numero di pixel validi, numero di superamenti a 40 dBZ e loss finita. Una loss bassa su una scena quasi priva di echi può derivare da una previsione vicina a zero. Il passo verifica il percorso dei dati e dei gradienti, senza dimostrare capacità predittiva.

## 4. Dal singolo passo al primo training

**Preparazione offline.** La lettura e l’elaborazione degli H5 a ogni iterazione sarebbe costosa. Una versione dedicata del dataset può salvare per ogni clip `z_max_dbz[-1]`, `valid_mask[-1]`, `status[-1]`, QI e timestamp, riutilizzando il codice sopra. Il manifest associa input, target, origine del crop, orizzonte e versione QC. Le 1.160 clip v1 hanno un file futuro nominale a +15 minuti, ma restano da misurare copertura e distribuzione dei nuovi target. In 54 casi il file è del giorno successivo. Un file mancante non può essere sostituito dal successivo senza cambiare l’orizzonte.

**Campionamento.** Gli split restano temporali con embargo di 48 ore esteso alla finestra futura. Le categorie di v1 descrivono gli echi interni alla clip. I conteggi sul nuovo target permettono di distinguere innesco, persistenza e decadimento. Per dati a 5 minuti cambiano cadenza, intervallo di acquisizione e potenzialmente griglia radar. La configurazione ODYSSEY di questo esempio riguarda soltanto +15 minuti.

**Ottimizzazione.** Nel ciclo multi-batch encoder, decoder e optimizer si inizializzano una volta sola. Il batch sostituisce il primo asse di dimensione 1 nel reshape delle feature. Per un primo controllo bastano poche clip di training fisse, comprendenti nuclei intensi e scene tranquille. Sono informativi il calo della loss su questo piccolo insieme, l’evoluzione dei massimi previsti e l’invarianza dei pesi dell’encoder. Il primo assetto proposto è AdamW a 3 × 10⁻⁴ per il decoder, con precisione piena prima di verificare BF16 sulla GPU. Un batch senza pixel validi va saltato. Una scena valida senza nuclei resta informativa.

**Validazione.** L’errore assoluto in dBZ sul supporto valido, distinto per intensità osservata, rende visibile il rischio di sottostimare i nuclei rari. AP a 40 e 50 dBZ, falsi allarmi sotto incudine e FSS a scala di vicinato completano la verifica spaziale. Per AP il punteggio è la previsione continua e l’evento deriva dalla riflettività osservata. Le metriche per giorno riducono l’ambiguità dovuta a pochi sistemi estesi. Il confronto con IR108 e WV–IR usa soltanto l’ultimo frame satellitare contro il medesimo target futuro. L’eventuale CNN di confronto viene addestrata separatamente.

**Riproducibilità.** Per un run lungo servono identificativo e hash dell’encoder scelto, statistiche, commit, seed, hash dei manifest, logging di loss, throughput e memoria, checkpoint atomici con decoder, optimizer, scheduler se presente e stati RNG. La ripresa va verificata con un’interruzione breve. La selezione del modello avviene sulla validation. L’esempio non esegue fine-tuning né modifica il pretraining SSL.

Per i dettagli si vedano [strategia OPERA, §6.6](OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY.md), [percorsi](PATHS.md), [handoff GPU](../HANDOFF_VIDEOMAE_PRETRAINING_GPU.md).
