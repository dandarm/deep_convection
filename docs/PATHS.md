# Percorsi operativi SEVIRI e SSL

Percorsi distinti per ambiente. Le sezioni iniziali descrivono `fenrir`,
come documentato il 10 dicembre 2026; la sezione **EWC** riporta i percorsi
verificati direttamente su questa macchina nella stessa data. I percorsi
`/media/BIFROST/…` richiedono i volumi NAS montati su Fenrir. I percorsi
`results/…` sono relativi alla radice del repository.

## Archivio delle osservazioni

| Percorso | Contenuto |
|---|---|
| `/media/BIFROST/N1/MSG_SEVIRI/_zip_2020_2024/` | Archivio uniforme in `ZIP_STORED`, con 1.626 giornate disponibili dal 2020 al 2024. Ogni anno contiene `AAAAMMGG.zarr.zip` e il relativo `.zip.manifest.json` con i checksum. `archive_ready.json` riporta la copertura verificata. |
| `/media/BIFROST/N1/MSG_SEVIRI/` | Archivio NAS originario. Il 2022 è in directory `2022/AAAAMMGG.zarr`. Gli altri quattro anni sono in ZIP e sono condivisi tramite hard link con l’archivio uniforme. |
| `/media/fenrir/disk1/Datasets/MSG-SEVIRI/` | Zarr giornalieri locali del 2020, 2021, 2023 e 2024. La materializzazione completata ha usato questi Zarr e gli Zarr del 2022 su N1. |
| `results/seviri_nas_homogeneous_20261208/` | `normalization.log`, `progress.json` e `receipts/` documentano la conversione del 2022. `benchmark.json` contiene i tempi di lettura per ZIP e directory Zarr. |

Per leggere i bundle direttamente, usare il [lettore dell’archivio ZIP](../src/emma_gpm/ssl_archive_stores.py).
Per copia, verifica ed estrazione, vedere la [guida all’acquisizione e al NAS](../download_data.md).

## Dataset SSL materializzato

**Radice su N4** `/media/BIFROST/N4/Studio_MSG_Dan/ssl_2020_2023_20261208/`

Il collegamento locale `results/ssl_2020_2023_20261208/dataset` punta alla
stessa directory. La preparazione è terminata il 9 dicembre 2026.

| Percorso relativo alla radice N4 | Contenuto |
|---|---|
| `training/dataset/train.csv` | 131.072 clip di training dalle osservazioni 2020–2023. |
| `training/dataset/validation.csv` | 512 clip di validation principale del 2024. |
| `extended/dataset/validation.csv` | 2.048 clip di validation estesa del 2024, incluse le 512 principali. |
| `test/dataset/test.csv` | 2.048 clip di test su giornate distinte del 2024. |
| `training/dataset/channel_stats.json` | Media e deviazione standard globali calcolate sul solo training. |
| `training/dataset/protocol.json` | Split, date riservate, dominio, campionamento e controlli di sovrapposizione. |
| `candidate_clips/` e `candidate_clips/metadata.json` | File `.blosc` con clip float16 in Kelvin. I metadati collegano i quattro manifest ai rispettivi file. |
| `sources/` | Snapshot dei metadati Zarr associato al dataset. |
| `dataset_ready.json`, `progress.json`, `materialization.log` | Esito finale con hash dei manifest, stato e log cronologico. |
| `inventory.json`, `preparation_plan.json`, `preparation_sources/` | Inventario congelato, piano e sorgenti della preparazione. |
| `candidates.csv`, `daily/`, `sampling_daily/` | Pool delle clip candidate e registri giornalieri. |
| `recovery/native_order_20261209/protocol.json` | Protocollo di ripresa per le giornate con timestamp fuori ordine negli Zarr. |

Per il caricamento delle clip con [`pretrain_seviri_ssl.py`](../scripts/pretrain_seviri_ssl.py),
impostare `--clip-root` su `candidate_clips/`, `--zarr-root` su `sources/`
e `--global-stats` su `training/dataset/channel_stats.json`, tutti relativi
alla radice N4. Usare i manifest di training e validation con `--manifest`
e `--validation-manifest`.

## Dataset e cache materializzati su EWC

Verifica locale del **10 dicembre 2026**. Il volume dati è montato su `/data1`.
La radice generale è `/data1/deep_convection_data/`; alcune cache storiche
rimangono invece sotto `/home/isac/deep_convection_data/`.

Il dataset Fenrir/N4 `ssl_2020_2023_20261208` descritto sopra **non è
accessibile ai suoi percorsi su EWC**: qui non risultano presenti né
`/media/BIFROST/N4/Studio_MSG_Dan/ssl_2020_2023_20261208/` né il collegamento
`results/ssl_2020_2023_20261208/dataset`. I dataset EWC seguenti sono raccolte
distinte, anche quando il numero di clip coincide.

### Raccolta compatibile con Small Future / 4.096 clip

**File materializzati:** `/data1/deep_convection_data/ssl_clip_files_20261025/`

Il percorso storico `/home/isac/deep_convection_data/ssl_clip_files_20261025/`
è un collegamento simbolico alla stessa directory su `/data1`.

| Elemento | Percorso su EWC |
|---|---|
| Clip compresse e metadati | `/data1/deep_convection_data/ssl_clip_files_20261025/` e `metadata.json` al suo interno |
| Manifest delle 4.096 clip | `/home/isac/deep_convection/results/ssl_scaling_20261025/n4096/dataset/train.csv` |
| Manifest di validation (512 clip) | `/home/isac/deep_convection/results/ssl_scaling_20261025/n4096/dataset/validation.csv` |
| Normalizzazione globale del training | `/home/isac/deep_convection/results/ssl_scaling_20261025/n4096/dataset/channel_stats.json` |
| Radice sorgente registrata nei metadati | `/home/isac/deep_convection_data/MSG-SEVIRI/` |
| Miglior checkpoint Small Future | `/home/isac/deep_convection/results/ssl_scaling_20261025/n4096/future/checkpoint_best.pt` |

La cache contiene **8.704 file `.blosc` catalogati**, circa **39,61 GiB**:
8.192 clip di training e 512 di validation. Include anche la mappatura del
sottoinsieme esatto da **4.096 clip**: il loader seleziona i file attraverso
l'hash del manifest, non attraverso il nome o il prefisso della directory.
La compatibilità dei manifest di training e validation è stata verificata
con `ClipFileDataset`, che controlla anche ordine e dimensione dei file.
Una clip per ciascuno dei due split è stata letta, verificata mediante
checksum e decodificata con valori finiti.

Ogni file conserva una clip `(16, 7, 224, 224)`, float16 in Kelvin, north-up e
west-left, compressa senza perdita. Per usare questa materializzazione con
il trainer, associare `--clip-root` alla directory su `/data1`, `--manifest`,
`--validation-manifest` e `--global-stats` ai tre file del run da 4.096 e
`--zarr-root` alla radice sorgente registrata sopra. Il `run_config.json`
originale di questo training usava la lettura Zarr: questa cache è una
materializzazione compatibile, non la prova che il run originale l'abbia usata.

L'estensione `/data1/deep_convection_data/ssl_clip_files_20261026_n16384/`
contiene **16.896 clip catalogate** (16.384 training + 512 validation),
circa 76,62 GiB. Anche il corrispondente percorso sotto
`/home/isac/deep_convection_data/` è un symlink alla directory su `/data1`.
I manifest e le statistiche sono in
`results/ssl_extension_20261026/n16384/dataset/`.

### Dataset successivi con clip complete materializzate

Le radici seguenti sono tutte sotto `/data1/deep_convection_data/`.
I conteggi di training derivano dai rispettivi `dataset_ready.json`, con
stato `completed`. Ogni raccolta include 512 clip di validation principale
all'interno della validation estesa da 10.240 clip; i numeri nella colonna
"Clip catalogate" contano i file unici nei metadati della cache.

| Directory | Clip training | Clip catalogate in `clips/` | GiB registrati |
|---|---:|---:|---:|
| `ssl_continuous_iou020_20261111/` | 17.568 | 27.808 | 129,57 |
| `ssl_spaced_iou020_20261110/` | 35.016 | 45.256 | 210,43 |
| `ssl_uniform_async_iou020_20261110/` | 9.900 | 20.140 | 93,92 |
| `ssl_incremental_iou020_shared020_20261110/` | 14.784 | 25.024 | 116,65 |
| `ssl_incremental_patience10_20261111/` | 16.536 | 26.776 | 124,79 |

In particolare, il dataset continuo da **17.568 clip** descritto nel
notebook del dataset è materializzato in:
`/data1/deep_convection_data/ssl_continuous_iou020_20261111/clips/`.

Per ciascuna radice della tabella:

| Percorso relativo | Uso |
|---|---|
| `clips/` e `clips/metadata.json` | `--clip-root`, clip compresse e associazione ai manifest |
| `training/dataset/train.csv` | `--manifest` |
| `training/dataset/validation.csv` | `--validation-manifest`, validation principale |
| `training/dataset/channel_stats.json` | `--global-stats`, statistiche del solo training |
| `extended/dataset/validation.csv` | Validation estesa |
| `sources/` | `--zarr-root`, snapshot sorgente registrato nei metadati |
| `dataset_ready.json` | Riepilogo della preparazione, distinto dallo stato dei training |

Sono stati verificati metadati, manifest e presenza di tutti i file catalogati;
non è stato ricalcolato il checksum dell'intera raccolta. Gli eventuali file
aggiuntivi fuori catalogo non contribuiscono ai conteggi indicati.

La directory `ssl_continuous_fresh_week_20261111/` è una preparazione
separata: il manifest e la cache osservati contengono **1.413 clip di training**.
Non è stata individuata una finalizzazione `dataset_ready.json`; non va
confusa con la raccolta completa da 17.568 clip. Le directory con `smoke` nel
nome conservano prove di integrazione.

### Cache di frame giornalieri

Questi percorsi contengono frame condivisi fra più clip, anziché un file
compresso per ciascuna clip. Il trainer li usa tramite `--frame-cache`.

| Percorso assoluto | Contenuto |
|---|---|
| `/home/isac/deep_convection_data/cache_native_seviri_20261025/` | Cache nativa storica |
| `/home/isac/deep_convection_data/cache_native_seviri_20261026_n32768/` | Cache registrata dai training Base su 32.768 clip |
| `/home/isac/deep_convection_data/cache_native_seviri_20261028_n65536/` | Cache registrata dai training Base su 65.536 clip |
| `/home/isac/deep_convection_data/cache_native_seviri_20261102_n131072/` | Cache nativa della serie geografica da 131.072 clip |
| `/data1/deep_convection_data/cache_tiled_seviri_20261102_n131072/` | Cache alternativa a blocchi spaziali della stessa serie geografica |
| `/data1/deep_convection_data/ssl_calendar_131072_20261110/frames/` | Cache del dataset calendar: 131.072 training, 512 validation principale, 10.240 estesa; circa 347,79 GiB |

La radice del dataset calendar è
`/data1/deep_convection_data/ssl_calendar_131072_20261110/`; i manifest,
le statistiche e le sorgenti sono rispettivamente in `training/dataset/`,
`extended/dataset/` e `sources/`. È una raccolta EWC distinta dal dataset
Fenrir/N4 2020–2023. Per le cache native storiche usare la radice sorgente
registrata nel rispettivo `metadata.json`: non tutte puntano allo stesso
archivio sotto `/home/isac`.

## Notebook e figure

- [`study_seviri_ssl_dataset.ipynb`](../notebooks/study_seviri_ssl_dataset.ipynb)
  visualizza la copertura dell’archivio e la selezione delle clip. Impostare
  `SEVIRI_ZARR_ROOT` sull’archivio uniforme N1 e `SEVIRI_SSL_DATASET` sulla
  radice N4 per usare entrambe le raccolte.
- `results/dataset_study_final_20261111/nas/` contiene le figure e le tabelle
  dell’inventario NAS già eseguito. `archive_monthly_coverage.png` è il
  pannello mensile e `archive_temporal_coverage.png` comprende anche la
  copertura giornaliera. `SEVIRI_DATASET_STUDY_OUTPUT` permette di scegliere
  la directory dei prossimi export.
- [`study_seviri_ssl_training.ipynb`](../notebooks/study_seviri_ssl_training.ipynb)
  raccoglie i risultati dei training SSL già eseguiti. La
  [procedura della raccolta di riferimento](../SEVIRI_SSL_DATASET.md)
  documenta il precedente dataset da 17.568 clip.

## GPU e probing

- [Handoff GPU](../HANDOFF_VIDEOMAE_PRETRAINING_GPU.md) e
  [guida Leonardo](SEVIRI_HPC.md) riportano i percorsi e i comandi dei rispettivi ambienti.
- [Handoff del teacher RDT](../HANDOFF_RDT_TEACHER_IMPLEMENTATION.md) e
  [notebook RDT](../notebooks/visualize_seviri_rdt_rules.ipynb) rimandano alle
  mappe, ai cataloghi e ai risultati sotto `results/rdt_preview/`.
- [Probing cloud mask](SEVIRI_CLOUD_MASK_PROBE.md),
  [probing a tre teste](three_head_probe_implementation.md) e
  [decoder subpatch](SUBPATCH_3D_DECODER.md) riportano i percorsi specifici
  dei dataset downstream, delle configurazioni e dei risultati.

## Snapshot versionati per ambiente

La raccolta [training_runs/ewc/2026-12-09_ssl](training_runs/ewc/2026-12-09_ssl/README.md)
contiene le quattro figure delle loss rispetto agli aggiornamenti, in PNG e PDF,
con CSV, inventario dei training e checksum. Si consulta dopo un clone su
qualsiasi macchina, senza montaggi o checkpoint locali. `ewc` identifica
l'ambiente dell'export; i run eseguiti su Leonardo restano indicati separatamente.
Questa raccolta storica non descrive il nuovo dataset N4 2020–2023.
