# EWC: loss SSL rispetto agli aggiornamenti

Figure esportate il **9 dicembre 2026**, raccolte nel repository il
**10 dicembre 2026**. Tutti i link e le immagini in questa pagina sono relativi:
basta clonare o aggiornare il repository per consultarli, senza dataset,
checkpoint, GPU o mount delle macchine di training.

`ewc` identifica l'ambiente che ha prodotto la raccolta. Le figure includono
anche i report importati del training **Base Future eseguito su Leonardo**;
non indicano che tutti i run siano stati eseguiti su EWC.

## Figure

Ogni PNG è a 300 dpi (4534 × 2576 pixel); i PDF sono vettoriali.

| Task | PNG | PDF |
|---|---|---|
| MVM | [Immagine](learning_mvm.png) | [Vettoriale](learning_mvm.pdf) |
| Future | [Immagine](learning_future.png) | [Vettoriale](learning_future.pdf) |
| Joint | [Immagine](learning_joint.png) | [Vettoriale](learning_joint.pdf) |
| Residual | [Immagine](learning_residual.png) | [Vettoriale](learning_residual.pdf) |

### MVM

![MVM: training e validation rispetto agli aggiornamenti](learning_mvm.png)

### Future

![Future: training e validation rispetto agli aggiornamenti](learning_future.png)

### Joint

![Joint: training e validation rispetto agli aggiornamenti](learning_joint.png)

### Residual

![Residual: training e validation rispetto agli aggiornamenti](learning_residual.png)

## Esperimenti rappresentati

- **40 training storici completati:** Small/Base × MVM/Future/Joint/Residual ×
  4.096, 8.192, 16.384, 32.768, 65.536 clip. Condividono le 512 clip della
  validation storica del 17 settembre 2020 e batch globale 32. Quasi tutti
  usano 150 epoche; Small Future e Joint a 16.384 clip usano 75 epoche.
- **Base Future / 131.072 clip:** 150 epoche e 32.400 aggiornamenti, eseguito
  su Leonardo con batch globale 608. La validation principale contiene
  512 clip ricampionate: il manifest differisce da quello storico.
- **Small MVM / 131.072 clip:** solo tre epoche salvate; run incompleto,
  con la validation ricampionata. La sua curva non rappresenta un training
  concluso né un checkpoint comparabile a quelli finali.
- **Validation estesa di Base Future / 131.072:** 10.240 clip su venti date
  di gennaio–giugno 2022, valutate ogni dieci epoche. Usa gli stessi pesi
  della relativa curva principale, ma una popolazione diversa.

MVM nella griglia corrente ricostruisce parti mascherate dei primi **10 frame**,
come controllo con la stessa finestra temporale degli obiettivi predittivi.
Future, Joint e Residual prevedono i frame di indice 12 e 15 della clip da
16 frame, cioè +15 e +30 minuti rispetto al frame 9. Questa raccolta non
riguarda il nuovo dataset Fenrir/N4 2020–2023 descritto in
[PATHS.md](../../../PATHS.md).

## Lettura e limiti

I colori indicano il numero di clip, la linea continua Small e quella
tratteggiata Base. I pannelli superiori mostrano training e validation su
assi logaritmici. Il pannello inferiore ingrandisce la validation su asse
verticale lineare. Stelle: minimi osservati; rombi: validation ricampionata;
quadrati: validation estesa. I picchi non sono rimossi o smussati.

Le loss sono espresse in **K²** usando la normalizzazione globale originale
di ogni training. Joint somma ricostruzione e previsione; le loss dei quattro
obiettivi non costituiscono una graduatoria comune di qualità. I minimi
selezionati sulla validation non descrivono da soli la stabilità del training.

Aumentare le clip a epoche costanti aumenta anche gli aggiornamenti. Inoltre
batch 32 e batch 608 attribuiscono significati diversi allo stesso numero
di aggiornamenti. Le popolazioni di validation diverse restano etichettate:
le loro medie non sono confronti appaiati. I run hanno un solo seed di
pretraining per configurazione.

## Dati e provenienza

| File | Contenuto |
|---|---|
| [runs.csv](runs.csv) | 42 run con storia disponibile: obiettivo, architettura, dimensioni, stato, epoche, aggiornamenti, batch, sito, normalizzazione e hash dei manifest |
| [learning_trajectories.csv](learning_trajectories.csv) | Valori per ogni epoca salvata; training/validation, popolazione e identità del manifest |
| [objective_validation_minima.csv](objective_validation_minima.csv) | Minimi delle loss native e relativi aggiornamenti/epoche |
| [base_future_131072_extended_validation.csv](base_future_131072_extended_validation.csv) | Valutazioni sulla popolazione estesa |
| [manifest.json](manifest.json) | Checksum dei file, data dell'export, revisione di base e hash dei sorgenti |

Le traiettorie archiviate sono state confrontate con tutte le 42 storie dei
run disponibili durante la preparazione della raccolta. I percorsi di origine
in `runs.csv` sono riferimenti di provenienza; non servono per visualizzare
queste figure su altre macchine.

La cella **Learning trajectories by optimizer updates** del
[notebook di training](../../../../notebooks/study_seviri_ssl_training.ipynb)
genera le figure mediante
[ssl_study.py](../../../../src/emma_gpm/ssl_study.py).
Rieseguirla richiede i risultati originali locali; il CSV contiene invece
le coordinate numeriche delle curve conservate in questo snapshot.

Da questa directory è possibile verificare l'integrità dei file con:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('manifest.json').read_text())
for name, entry in manifest['files'].items():
    path = Path(name)
    assert path.stat().st_size == entry['bytes'], name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], name
print('Checksum verificati')
PY
```
