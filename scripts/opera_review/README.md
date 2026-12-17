# Analisi OPERA, SEVIRI e RDT

La [guida metodologica](full_archive_qi_gt050_rdt_overlap_20261214/green100/metodo.html)
descrive le soglie, le varianti delle maschere, il catalogo delle coincidenze
e le verifiche di persistenza. Per leggerla nel browser aprire il file HTML
locale. La galleria completa si trova sulla macchina Loki, nella sottocartella
`full_archive_qi_gt050_rdt_overlap_20261214/green100` di
`E:\Datasets\Deep_convection\processed\opera_event_screen_v2_qi050`.

Questa cartella conserva i sorgenti della sessione del 17 dicembre 2026 con
la struttura relativa usata sul disco dati. Gli script dipendono da percorsi
locali, dai moduli del progetto e dagli archivi esterni. Gli HTML rimandano
anche a materiali generati che restano sul disco dati. Per riprodurre le
verifiche utilizzare una copia di lavoro con gli stessi percorsi relativi
e controllare i percorsi assoluti prima dell'esecuzione. Alcuni script
eseguono operazioni già all'importazione.

## Sequenza per una galleria con inventario già disponibile

1. Verificare inventario, cataloghi SQLite, geometrie, contorni e metriche.
   Il catalogo è prodotto da `full_archive_rdt_worker_20261214.py` e
   `full_archive_coordinator_20261214.py`. Il riferimento per la maschera è
   `strict_qi_envelope` in `render_opera_rdt_qi050_btd10.py`.
2. Eseguire `green_extract.py 0 1` dalla copia sul disco dati per estrarre
   tutti i casi. I due argomenti sono indice iniziale e passo.
3. Eseguire `green_final.py 0` e `green_final.py 1` per i due gruppi di video.
   Entrambi richiedono FFmpeg e i font Windows usati dal renderer.
4. Nella sottocartella della galleria eseguire `publish.py` per verificare
   le immagini e produrre `cases.js`, poi `persistence.py` e
   `check_recurrence.py` per i controlli diagnostici.

Gli script riusano i risultati esistenti. Separare le cartelle degli
esperimenti quando cambiano selezione, soglie o sorgenti.
