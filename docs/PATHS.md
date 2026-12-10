# Percorsi operativi SEVIRI e SSL

Percorsi verificati il 10 dicembre 2026 sulla macchina `fenrir`. I percorsi
`/media/BIFROST/…` richiedono i volumi NAS montati. I percorsi `results/…`
sono relativi alla radice del repository.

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
