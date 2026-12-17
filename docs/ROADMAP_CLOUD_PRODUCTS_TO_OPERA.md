# Dai Prodotti Nuvolosi Deterministici (CMA/CT/RDT) al Rilevamento Convettivo su Target Radar OPERA

**Report decisionale dell'esplorazione svolta e proposta di confronto architetturale (Modello A vs Modello B)**

- **Documenti collegati:**
  - Specifica decoder sub-patch: [`docs/SUBPATCH_3D_DECODER.md`](SUBPATCH_3D_DECODER.md)
  - Handoff operativo probing GPU: [`HANDOFF_SUBPATCH_PROBING_GPU.md`](../HANDOFF_SUBPATCH_PROBING_GPU.md)
  - Script controllo Zero-Backbone: [`scripts/run_nobackbone_control.py`](../scripts/run_nobackbone_control.py)

---

## 1. Sintesi dell'attività compiuta e utilità dei prodotti nuvolosi (CMA, CT, RDT)

L'esplorazione condotta con i prodotti deterministici derivati da SEVIRI (**CMA** Cloud Mask, **CT** Cloud Type, **RDT-CW-inspired** evoluzione convettiva) su backbone congelati VideoMAE-Base preaddestrati *from scratch* su Cineca Leonardo (`10K Spaced` a 250 epoche e `131K` a 150 epoche) ha chiarito in modo definitivo il ruolo che questi prodotti devono avere nel progetto:

1. **Estremamente utili come strumento diagnostico (*probing scientifico*):**
   - Hanno dimostrato in modo quantitativo e interpretabile che il pretraining SSL su SEVIRI (`future prediction` a 7 canali) apprende fisica atmosferica reale rispetto sia al controllo casuale (`E0-Rand`) sia al transfer da video naturali RGB (`Kinetics RGB`, che collassa su cirri e convezione per effetto della mediazione spettrale $\frac{1}{7}\sum T_c$).
   - Hanno messo in luce differenze fisiche reali fra strategie di campionamento del pretraining: `10K Spaced` (`max_iou_active <= 0.20`) eccelle su CMA e convezione attiva/OT, mentre `131K` eccelle sui regimi a firma radiativa debole come cirri (`0.520` IoU) e incudini fredde non convettive.
   - Hanno permesso di scoprire e risolvere il collo di bottiglia passa-basso del vecchio decoder trilineare (`LightweightFPN3D`), portando alla progettazione del decoder deterministico [`SubPatchFPN3D`](../src/emma_gpm/subpatch_probe.py).

2. **Non utili come fase sequenziale obbligatoria di pre-training prima del radar OPERA (`SSL -> RDT -> OPERA`):**
   - CMA, CT e RDT sono **funzioni deterministiche degli stessi 7 canali IR SEVIRI**: non aggiungono informazione esterna nuova rispetto alla fisica continua già assorbita dal backbone SSL su centinaia di migliaia di clip.
   - Pre-addestrare i pesi del backbone su maschere discrete RDT prima di passare a OPERA rischia anzi di **imprimere i bias di soglia di RDT** (falsi positivi sulle incudini fredde non precipitanti, falsi negativi sulla convezione calda/marittima o orografica meno fredda in IR ma chiaramente visibile al radar).

---

## 2. Verifica Zero-Backbone (`No-Backbone / Raw-Pixel-Patch`): cosa fa il decoder da solo vs VideoMAE

Per verificare se la testa di segmentazione potesse svolgere da sola il grosso del lavoro senza alcun backbone neurale, è stato eseguito un esperimento controllato rimuovendo completamente VideoMAE ([`scripts/run_nobackbone_control.py`](../scripts/run_nobackbone_control.py)) e fornendo direttamente ai decoder **tutti e 16 i frame completi della clip SEVIRI (75 minuti)** impacchettati geometricamente nella stessa griglia `(D, 8, 14, 14)`:

- **`NoBackbone-RawAvg7-FPN`** (`20.910` parametri): `AvgPool3d(2, 16, 16)` $\to$ `(7, 8, 14, 14)` dentro `LightweightFPN3D` (7 temperature medie per tubelet, tutti i 16 frame in coppie da 2).
- **`NoBackbone-RawSub4x4-SubPatch`** (`549.823` parametri): `AvgPool3d(1, 4, 4)` + impacchettamento deterministico `(2, 4, 4)` nei canali $\to$ `(224, 8, 14, 14)` dentro `SubPatchFPN3D` (tutti i 16 frame distinti a risoluzione spaziale 4 px, **zero Transformer**).

### Risultati verificati sulle stesse 15 clip held-out (Medicane Ianos `2020-09-17` + Outbreak `2022-06-28`)

| Configurazione (15 clip held-out) | Backbone | CMA IoU | Low Cloud | Mid Cloud | High Opaque | Cirrus | Active CSI | OT IoU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Leonardo 10K · Legacy FPN** | VideoMAE-Base (10K) | **0.784** | 0.377 | 0.260 | 0.575 | 0.488 | **0.446** | **0.072** |
| **Leonardo 131K · Legacy FPN** | VideoMAE-Base (131K) | 0.769 | **0.379** | **0.266** | 0.576 | **0.520** | 0.445 | 0.056 |
| **Random Small · Legacy FPN** | VideoMAE-Small (random) | 0.734 | 0.287 | 0.247 | 0.568 | 0.441 | 0.428 | 0.000 |
| **NO-BACKBONE · RawAvg7 + FPN** | **NESSUNO** (16 frame avg7) | 0.740 | 0.307 | 0.206 | 0.527 | 0.425 | **0.374** | 0.038 |
| **Leonardo 10K · SubPatch 3D** | VideoMAE-Base (10K) | 0.775 | 0.345 | 0.236 | 0.599 | 0.470 | **0.413** | 0.028 |
| **Random Small · SubPatch 3D** | VideoMAE-Small (random) | 0.760 | 0.306 | 0.199 | 0.576 | 0.337 | 0.396 | 0.018 |
| **NO-BACKBONE · RawSub4x4 + SP** | **NESSUNO** (16 frame 4×4) | 0.766 | 0.301 | 0.227 | **0.603** | 0.429 | **0.184** | **0.010** |

### Conclusioni sperimentali nette

1. **Compiti radiometrici locali (`CMA` e `CT High Opaque`):** il decoder da solo sui pixel grezzi 4×4 eguaglia quasi VideoMAE (`CMA = 0.766`, `High Opaque = 0.603`) con bordi nitidi. Classificare una nube spessa e fredda è un problema prevalentemente locale.
2. **Compiti non-locali, spettralmente deboli e dinamici (`RDT Active Convection`, `Cirrus`, `Low Cloud`, `OT`):** rimuovere VideoMAE provoca un **crollo netto**, anche fornendo tutti e 16 i frame completi:
   - **`RDT Active Convection CSI` (Sub-Patch):** crolla da **`0.413`** (Leonardo) a **`0.184`** (`-22.9` punti percentuali!). Visivamente su Medicane Ianos, `RawAvg7` scambia l'eyewall attivo per nube non convettiva blu e `RawSub4x4` si frantuma in frammenti sparsi.
   - **`CT Low Cloud`:** `-7.5` punti rispetto a Leonardo (`0.301–0.307` vs `0.377–0.379`).
   - **`CT Cirrus`:** `-9.1` punti rispetto a Leonardo 131K (`0.425–0.429` vs `0.520`).
   - **`RDT OT`:** crolla a `0.010`.
3. **Spiegazione fisica:** le convoluzioni $3\times 3\times 3$ del decoder hanno un campo recettivo locale e mancano del contesto globale sull'intera scena $224\times 224 \times 75\text{ min}$ necessario per stimare il plateau dell'incudine/tropopausa e l'evoluzione convettiva. La *self-attention* globale di VideoMAE è indispensabile; il pretraining SSL su SEVIRI aggiunge poi sopra quel contesto globale la fisica multispettrale e dinamica che batte sistematicamente anche il controllo casuale.

---

## 3. Verso l'obiettivo finale: celle convettive su target Radar OPERA

### 3.1 Perché per OPERA il backbone VideoMAE SSL è indispensabile

Il passaggio da **IR $\to$ RDT** a **IR $\to$ OPERA** cambia radicalmente la difficoltà fisica del problema inverso:
- Sotto una stessa incudine fredda uniforme a $210\text{--}215\text{ K}$ larga 200 km, **l'80% dei pixel non ha convezione intensa**, mentre solo il **10–20%** nasconde veri nuclei convettivi precipitanti ($> 40\text{--}45\text{ dBZ}$ in OPERA), spesso spostati da parallasse e *wind shear*.
- **Un backbone random congelato non può bastare** (anche pre-addestrando il decoder su RDT): abbiamo già osservato che fallisce esattamente sui segnali fini ad alta difficoltà (OT = `0.000`, forte perdita su cirri e stratocumuli).
- **VideoMAE SSL (`future prediction`) + fine-tuning finale (`last4` o `full` con `lr` basso, es. $10^{-5}$)** offre tre vantaggi decisivi:
  1. Per predire i 7 canali futuri durante il pretraining su Leonardo, l'encoder ha già dovuto separare gli **updraft attivi** (in espansione e raffreddamento) dalle **incudini passive** (in advezione e dissolvimento).
  2. Riduce drasticamente l'overfitting di un ViT-Base (86M parametri) su dataset radar finiti e su eventi estremi rari.
  3. Permette di **generalizzare fuori copertura radar** (mare aperto, Mediterraneo meridionale, aree schermate dall'orografia alpina), trasferendo la fisica appresa in SSL sull'intero bacino.

### 3.2 Costo reale misurato della pipeline deterministica CMA/CT/RDT

Sulla macchina locale Loki (CPU, intero dominio europeo `763 × 1762` px), i tempi reali registrati in `three_head_teachers/*/complete.json` sono:
- **7.0–7.7 s/frame** eseguendo tutti i tracker insieme (~**4–5 s/frame** con un solo tracker RDT);
- **~112–123 s** per elaborare a freddo una finestra da 16 frame (~2 min 20 s includendo 3 frame di warm-up).

In operatività real-time (1 nuovo frame ogni **300 s**), 5–7 s/frame sono **ampiamente sostenibili**. Di conseguenza, la scelta se fornire o meno prodotti CMA/CT/RDT come input ausiliario per OPERA non è limitata dal tempo di calcolo, ma va presa unicamente sulla base di **prestazioni reali su OPERA, rischio di *shortcut learning* e semplicità operativa**.

---

## 4. Proposta sperimentale su OPERA: Confronto Modello A vs Modello B

Per decidere in modo rigoroso e basato sui dati, si propone di confrontare direttamente sui medesimi split temporali OPERA (zero leakage) due architetture principali, entrambe basate sul backbone **VideoMAE-Base SSL preaddestrato su Leonardo** (scongelato in fine-tuning `last4` / `full` con `lr` basso):

### Modello A — Pure-SEVIRI (VideoMAE + Skip 3D leggero sui 7 canali grezzi)

Architettura ibrida ViT + CNN (*TransUNet / ViT-Adapter*), **100% autonoma dai soli 7 canali SEVIRI**:

```text
                  SEVIRI 7 canali grezzi (16, 7, 224, 224)
                      │                                │
                      ▼                                ▼
    ┌──────────────────────────────────┐    ┌────────────────────────────────┐
    │ Ramo Globale: VideoMAE-Base SSL  │    │ Ramo Locale (CNN 3D leggera)   │
    │ (fine-tuning last4 / full)       │    │ 2-3 blocchi Conv3d (3x3x3)     │
    │ -> [f3, f6, f9, f12] (8, 14, 14) │    │ -> (16, 32, 112, 112)          │
    └─────────────────┬────────────────┘    │ Preserva bordi e BTD a 1-2 px  │
                      ▼                     └───────────────┬────────────────┘
            SubPatchFPN3D (Stages 1-3)                      │
              -> (16, 48, 112, 112) ──────────► concat + fuse ◄─┘
                                                    │
                                                    ▼
                                        Stage 4: PixelShuffle(1,2,2)
                                                    │
                                                    ▼
                                    Mappa Radar OPERA (16, C_opera, 224, 224)
```

- **Punti di forza:** zero dipendenze da tracker esterni o warm-up di stato; zero ereditarietà di errori di soglia RDT (es. convezione calda/marittima); nitidezza nativa a 1 pixel grazie allo skip locale sui 7 canali grezzi; massima semplicità di deploy.

### Modello B — Ibrido in *Late Fusion* (VideoMAE + campi continui full-domain CMA/CT/RDT)

Mantiene **intatto** l'input a 7 canali del backbone VideoMAE (preservando il pretraining su Leonardo) e inietta nel decoder le informazioni di **contesto di dominio intero** calcolate dalla pipeline deterministica:

```text
SEVIRI 7ch (16,7,224,224) ──► VideoMAE-Base SSL (fine-tuned) ──► SubPatchFPN3D (16,48,112,112)
                                                                            │
Campi Full-Domain (16, K, 224, 224):                                        │
 • Continui (prioritari): profondità relativa D = T_UTLS - T_108,           ├──► [Modality Dropout 30-50%]
   cooling_15m_k lagrangiano, età/area cella tracciata                      │              │
 • Discreti (opzionali): probabilità/maschere CMA, CT                       │              ▼
                 └──► Piccola CNN 3D (2 blocchi) ──► (16,32,112,112) ───────┘    Fuse + PixelShuffle(1,2,2)
                                                                                           │
                                                                                           ▼
                                                                         Mappa Radar OPERA (16, C_opera, 224, 224)
```

- **Due requisiti architetturali essenziali per il Modello B:**
  1. **Usare prioritariamente i campi *continui* di RDT** ($D$, `cooling_15m_k`, età/area della cella) anziché le sole classi discrete `0..4`, evitando il troncamento informativo delle soglie rigide e sfruttando il vero valore aggiunto della pipeline full-domain (informazione *esterna* alla finestra $224\times 224$).
  2. **Applicare `Modality Dropout` (30–50%) in training:** azzerare casualmente il ramo ausiliario CMA/CT/RDT in una frazione dei batch costringe il modello a non dipendere da scorciatoie (*shortcut learning*) e a restare accurato anche quando RDT manca una cella.

---

## 5. Matrice di valutazione e criteri decisionali verso la produzione

Sui dati accoppiati SEVIRI–OPERA (escludendo i pixel fuori copertura radar dalla loss OPERA mediante maschera di validità esplicita), si raccomanda di confrontare:

| ID | Modello | Obiettivo del confronto |
| :-: | :--- | :--- |
| **`C0`** | `NoBackbone-RawSub4x4 + SubPatch` (zero VideoMAE) | Limite inferiore puramente locale sui pixel SEVIRI |
| **`C1`** | `VideoMAE-Base Random` (congelato e fine-tuned da zero) | Quantificare il guadagno reale del pretraining SSL su Leonardo |
| **`A`** | **Modello A** (`VideoMAE SSL + SubPatch + Skip 7ch`, fine-tuned) | **Candidato principale puro SEVIRI** |
| **`B`** | **Modello B** (`VideoMAE SSL + SubPatch + Late Fusion RDT continui + Modality Dropout`) | Verificare se il contesto full-domain CMA/CT/RDT porta un guadagno reale |
| **`A-MT`** *(opz.)* | Modello A + loss ausiliaria leggera `CMA/CT` fuori copertura radar | Testare la regolarizzazione e la generalizzazione in mare aperto |

### Criterio di scelta tra Modello A e Modello B

- **Adottare il Modello B** solo se sugli split di test OPERA (valutati con CSI, F1, Brier score e *Fractions Skill Score* FSS a diverse scale spaziali) mostra un **miglioramento chiaro e consistente rispetto al Modello A** (es. $\ge +2\text{--}3$ punti di CSI sui nuclei convettivi intensi) **senza degradare** sui casi di convezione calda/marittima o orografica dove RDT è debole.
- **Adottare il Modello A** se il guadagno di B è marginale ($< 1\text{--}2$ punti) o instabile: in tal caso VideoMAE SSL + skip locale sui 7 canali cattura già l'informazione fisica necessaria con una pipeline operativa drasticamente più semplice, veloce e robusta.

---

## 6. Ordine operativo consigliato dei prossimi passi

1. **Sulla macchina GPU (fase corrente — vedi [`HANDOFF_SUBPATCH_PROBING_GPU.md`](../HANDOFF_SUBPATCH_PROBING_GPU.md)):** completare il probing A/B su dataset reale da 512–2.048 clip (`LightweightFPN3D` vs `SubPatchFPN3D` su `Leonardo 10K`, `Leonardo 131K` e `Random Base D=768`) per validare definitivamente il decoder `SubPatchFPN3D` e scegliere il miglior checkpoint SSL di partenza (10K Spaced vs 131K).
2. **Costruzione dataset accoppiato SEVIRI–OPERA:** allineare i 7 canali SEVIRI (16 frame, orientamento canonico north-up/west-left) con le mappe radar OPERA e la relativa maschera di copertura/qualità radar su split temporali disgiunti senza leakage rispetto al pretraining.
3. **Training e confronto A vs B su OPERA:** eseguire la matrice `C0`, `C1`, `A`, `B` in `bf16` su GPU, accompagnata da verifica visiva in video a 16 frame (in particolare su casi critici: grandi MCS, celle convettive calde/marittime, e aree al margine della copertura radar).
