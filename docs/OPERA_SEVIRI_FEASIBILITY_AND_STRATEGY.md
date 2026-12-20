# Fattibilità e Strategia per la Supervisione Radar OPERA su VideoMAE SEVIRI

**Audit visivo e quantitativo della galleria `green100` (catalogo `full_archive_qi_gt050_rdt_overlap_20261214`) e proposta operativa per dati, target, geometria e addestramento.**

- **Documenti collegati:**
  - [Roadmap da CMA/CT/RDT a OPERA](ROADMAP_CLOUD_PRODUCTS_TO_OPERA.md)
  - [Specifica decoder sub-patch (`SubPatchFPN3D`)](SUBPATCH_3D_DECODER.md)
  - [Percorsi operativi SEVIRI e SSL](PATHS.md)
  - [Piano RDT-CW-inspired e vincoli scientifici](../RDT_plan.md)
  - [Guida della galleria `green100`](file:///E:/Datasets/Deep_convection/processed/opera_event_screen_v2_qi050/full_archive_qi_gt050_rdt_overlap_20261214/green100/metodo.html)

---

## 1. Sintesi esecutiva: risposte dirette alle tre domande

1. **È normale che scorrendo a occhio alcune decine di clip della galleria `green100` l'associazione IR–OPERA sembri frammentaria o inconsistente?**  
   **Sì, è del tutto normale**, ed è l'effetto combinato di quattro distorsioni della galleria attuale — non dell'assenza di segnale fisico nei dati:
   - la galleria `green100` è ordinata per **area massima d'intersezione**, che spinge in cima al ranking proprio le regioni con echi stazionari e artefatti alpini (65/100 finestre hanno echi persistenti $\ge 40\text{ dBZ}$ per tutti i 6 frame; 14 dei primi 20 eventi e 36/100 dell'intera galleria ricadono nel box alpino `[45–48°N, 6–11°E]`);
   - il filtro rigido `0.5 < QI <= 1.0` esclude circa **due terzi degli echi intensi reali** ($\ge 40\text{ dBZ}$: il 66.9% ha `QI <= 0.5` o `nodata`) e lascia visivamente buchi e sfrangiature dentro i sistemi convettivi più freddi;
   - la Maschera D (`50/40` + chiusura + gaussiana) frammenta le celle prive di seme $\ge 50\text{ dBZ}$ e taglia parte dei nuclei;
   - la parallasse geostazionaria (non corretta) e il *lead–lag* fisico fra raffreddamento della sommità IR e picco radar (15–30 minuti) spostano i nuclei nello spazio e nel tempo, rendendo il confronto visivo su singoli fotogrammi a 15 minuti molto più ambiguo di quanto sia in realtà nel cubo spazio-temporale a 5 minuti.

2. **Il segnale radiometrico SEVIRI e i dati OPERA hanno correlazione e supporto sufficienti per addestrare VideoMAE?**  
   **Sì.** Una verifica quantitativa su **tutti i 100 eventi** di `green100` (600 frame, 5.529.600 pixel SEVIRI letti insieme ai file ODIM H5 nativi) dimostra che, non appena si corregge la semantica della maschera di validità radar (evitando di trasformare i pixel `detected` a basso `QI` in zeri negativi) e si valuta su regioni coerenti:
   - già una singola differenza statica `WV 6.2 - IR 10.8` passa da `AUROC = 0.777` (`AP = 0.055`, valutazione ingenua non mascherata con `QI > 0.5`) a **`AUROC = 0.891` (`AP = 0.232`, lift `7.1x`)** per `Z >= 40 dBZ` su tutti i 100 eventi, e raggiunge **`AUROC = 0.904` (`AP = 0.267`)** nei 71 eventi estivi MJJAS;
   - una baseline lineare elementare (Ridge CV su sole 14 feature spazio-temporali da 2 canali a 15 minuti, senza i restanti 5 canali spettrali e senza risoluzione a 5 minuti) ottiene già **`AUROC = 0.869`, `AP = 0.266` (`lift = 5.0x`)** a scala 1 px (`~4–5 km`) e **`AP = 0.502`, `FSS(23 km) = 0.560`** a scala `5×5 px` su `QI > 0.2` (e `AP = 0.569`, `FSS(23 km) = 0.595` sui 71 eventi estivi MJJAS).
   - Questo stabilisce un forte *lower bound* di apprendibilità: **il segnale fisico c'è ed è robusto**. Tuttavia, **non si deve addestrare VideoMAE né sulla Maschera D binaria 50/40 attuale né sul solo catalogo filtrato per overlap RDT**.

3. **I dati vanno riprocessati diversamente prima del training?**  
   **Sì, in modo mirato.** Il dato grezzo SEVIRI e OPERA è idoneo, ma vanno cambiati: (a) la maschera di validità `QI` / `undetect` / clutter stazionario, (b) la formulazione del target (multi-soglia / continuo *soft* invece della sola maschera binaria isteretica 50/40), (c) l'esposizione della geometria di parallasse nel decoder, e (d) la strategia di campionamento e split (archivio multi-anno completo non condizionato da RDT, includendo *hard negatives* e mantenendo i 16 frame SEVIRI a 5 minuti).

---

## 2. Audit visivo della galleria `green100`: cosa mostrano davvero i casi

L'ispezione diretta dei `preview.png`, dei `video.mp4` a 6 frame e del confronto con `multispectral_trial10_compact_20261216` e `audit_5340` rivela tre famiglie nettamente distinte di comportamenti all'interno di `green100`.

| Indice | Evento | Data/Ora UTC | Posizione | `ovl_mean` | `IoU_mean` (`max`) | `p40`/`p50`/`ex40`/`hi` | Diagnosi visiva e fisica |
|---:|---|---|---|---:|---:|---|---|
| **001** | `opera_rdt_s0877_e0000016` | `2022-08-18 11:00` | `46.2°N, 9.7°E` (Alpi) | `0.924` | `0.072` (`0.091`) | `1/1/1/0` | **Caso chiave sul taglio QI:** senza filtro QI (`multispectral_trial10_compact`) mostra un MCS compatto e coerente `>45 dBZ`; con `QI > 0.5` (`green100`) restano raggi radiali sfrangiati e 2 pixel bloccati identici (`40.5`, `43.5 dBZ`, `QI=1.0`). |
| **002** | `opera_rdt_s0877_e0005340` | `2022-09-07 23:30` | `47.1°N, 8.5°E` (Alpi) | `0.935` | `0.054` (`0.059`) | `1/1/1/1` | **Clutter + taglio QI/smoothing:** echi in cielo sereno (`IR > 265 K`), 5 pixel bloccati identici (`42–51 dBZ`), valore `>95 dBZ` su tutti i 6 frame; `audit_5340` mostra 238 px reali tagliati da `QI<=0.5` e 665/3.562 px di nucleo $\ge 50\text{ dBZ}$ persi dal filtro gaussiano. |
| **003** | `opera_rdt_s0867_e0004438` | `2022-04-26 07:30` | `48.2°N, 10.0°E` | `0.999` | `0.050` (`0.072`) | `1/0/0/0` | **Artefatto geometrico radar:** anelli/dischi radar su nubi medio-calde con `WV-IR` ovunque negativo (non convettive in IR). |
| **010** | `opera_rdt_s0883_e0005091` | `2022-11-03 20:15` | `46.0°N, 8.9°E` (Alpi) | `0.673` | `0.036` (`0.047`) | `1/1/0/1` | **Anello clutter + bright band autunnale:** anello radar isolato in cielo sereno in alto a sinistra + banda frontale/orografica con echi diffusi. |
| **004** | `opera_rdt_s0874_e0002118` | `2022-07-30 13:15` | `48.3°N, 22.2°E` | `0.989` | `0.065` (`0.073`) | `1/0/0/0` | **Forte accoppiamento + parallasse:** tripla eruzione di OT visibile nel video; i contorni verdi radar seguono fedelmente le torri con offset sistematico verso sud. |
| **014** | `opera_rdt_s0877_e0002967` | `2022-08-28 19:00` | `48.4°N, 22.3°E` | `0.956` | `0.045` (`0.078`) | `0/0/0/0` | **Esempio pulito di sviluppo:** due nuclei dentro il sistema principale e una cella isolata in sviluppo a destra si muovono in sincronia perfetta nei 6 frame (presente però anche un blob clutter fermo in alto). |
| **015** | `opera_rdt_s0877_e0001776` | `2022-08-22 15:30` | `47.8°N, 20.4°E` | `0.957` | `0.046` (`0.064`) | `1/1/0/0` | **Squall line / bow echo in moto:** fascia radar intensa ancorata all'OT rosso e al gradiente caldo/freddo dell'incudine lungo tutta la sequenza. |
| **033** | `opera_rdt_s0872_e0005824` | `2022-07-12 11:00` | `48.3°N, 21.8°E` | `0.639` | `0.068` (`0.141`) | `0/0/0/0` | **Secondo miglior IoU assoluto (`0.141` max):** celle convettive isolate in crescita rapida con corrispondenza chirurgica fra nuclei radar e torri `WV-IR` nel video. |
| **034** | `opera_rdt_s0874_e0001230` | `2022-07-26 22:15` | `45.1°N, 9.8°E` | `0.942` | `0.018` (`0.032`) | `0/0/0/0` | **MCS notturno pulito:** nuclei radar localizzati lungo il bordo meridionale attivo dell'incudine dove si formano nuovi OT. |
| **037** | `opera_rdt_s0870_e0000679` | `2022-05-28 20:00` | `45.0°N, 9.1°E` | `0.806` | `0.014` (`0.034`) | `0/0/0/0` | **Coincidenza puntuale OT–radar:** nucleo radar esattamente sovrapposto all'OT (`WV-IR > 0`) della cella attiva. |
| **052** | `opera_rdt_s0869_e0002566` | `2022-05-20 21:00` | `49.5°N, 16.9°E` | `1.000` | `0.007` (`0.013`) | `0/0/0/0` | **Lezione sull'IoU basso:** `IoU = 0.7%` solo perché l'incudine è enorme, ma il nucleo radar sta esattamente sul gradiente sopravvento SE dove si alimenta il sistema. |
| **064** | `opera_rdt_s0876_e0001149` | `2022-08-16 04:45` | `47.5°N, 22.0°E` | `0.643` | `0.063` (`0.136`) | `1/0/0/0` | **Innesco precoce:** piccolo nucleo radar allineato con cella RDT gialla in sviluppo. |
| **018** | `opera_rdt_s0877_e0003948` | `2022-09-03 01:30` | `44.5°N, 28.9°E` (Mar Nero) | `0.932` | `0.014` (`0.051`) | `0/0/0/0` | **Margine di copertura OPERA:** l'incudine si estende sul Mar Nero dove il composito radar si interrompe bruscamente. |
| **036** | `opera_rdt_s0867_e0002038` | `2022-04-12 08:15` | `40.6°N, -8.7°E` (Portogallo) | `0.727` | `0.058` (`0.097`) | `0/0/0/0` | **Convezione marittima/primaverile:** echi radar moderato-forti sotto nubi con sommità più calde di un MCS estivo continentale. |
| **040** | `opera_rdt_s0861_e0000345` | `2022-01-05 21:00` | `51.1°N, 5.0°E` (Benelux) | `0.475` | `0.028` (`0.066`) | `0/0/0/0` | **Regime invernale:** convezione bassa/shallow o contaminazione da *bright band* con temperatura IR calda. |

**Conclusione visiva:** quando si guarda un evento senza artefatti alpini né tagli `QI` patologici (`014`, `015`, `033`, `004`, `034`, `037`, `052`), l'associazione tra strutture dinamiche IR/WV e nuclei radar **è fisicamente nitida**, soprattutto osservando il movimento sincronizzato nei 6 fotogrammi video piuttosto che un singolo fermo immagine. Al contrario, i primi eventi della lista (`001`, `002`, `003`, `010`) concentrano artefatti radar e tagli distruttivi di `QI`, dando all'ispezione iniziale un'impressione artificialmente caotica.

---

## 3. Evidenze quantitative: le sei cause radice della frammentazione apparente

Tutti i numeri seguenti derivano dall'audit diretto in sola lettura su **tutti i 100 eventi di `green100`** (600/600 frame letti dai file NPZ e dai file nativi OPERA ODIM H5, per **5.529.600** pixel-frame SEVIRI) e sulle metriche dell'intero catalogo da **3.484 video / 3.645 eventi** (`gallery_area_metrics.sqlite3`, `selected_events.json`).

### 3.1 Causa 1 — Taglio distruttivo `QI > 0.5` e trappola `QIND == nodata` sugli `undetect`

Nei file ODIM H5 di OPERA (`dataset1 = DBZH`, `dataset2 = QIND`) emergono due fatti critici:

1. **Il 100.0000% dei pixel `DBZH == undetect` (`3.000.549 / 3.000.549` pixel nei 600 frame) ha `QIND == nodata`.** In altre parole, l'assenza di eco rilevato non ha mai un indice numerico `QI > 0.5`. Questo rende impossibile applicare meccanicamente `QI > 0.5` per separare «cielo sereno/nessuna pioggia osservata» da «dato mancante», e spiega perché un'interpretazione ingenua del `QI` confonda copertura valida e assenza di precipitazione.
2. **Sotto il filtro `QI > 0.5`, il 35.77% dell'intera scena (`1.977.970` pixel) — e il 75.09% dei pixel sotto incudine profonda (`WV 6.2 - IR 10.8 >= -2 K`, `698.111` pixel) — è classificato come `detected con QI <= 0.5` e scartato dalla maschera.**

| Soglia `DBZH` (totale pixel `detected`) | `q==0/nodata` | `QI (0.0, 0.2]` | `QI (0.2, 0.5]` | `QI (0.5, 0.8]` | `QI (0.8, 1.0]` | Quota persa da `QI > 0.5` |
|---|---:|---:|---:|---:|---:|---:|
| **`>= 30 dBZ`** (`778.058`) | 3.5% (`227.7 K`) | 33.0% (`229.6 K`) | 36.0% (`234.2 K`) | 20.2% (`236.4 K`) | 7.2% (`233.1 K`) | **72.6%** |
| **`>= 35 dBZ`** (`512.565`) | 2.7% (`227.8 K`) | 31.3% (`227.8 K`) | 35.5% (`232.3 K`) | 22.1% (`234.8 K`) | 8.5% (`231.8 K`) | **69.5%** |
| **`>= 40 dBZ`** (`280.228`) | 2.7% (`227.1 K`) | 30.3% (`226.5 K`) | 33.9% (`230.4 K`) | 23.2% (`233.1 K`) | 9.8% (`230.4 K`) | **66.9%** |
| **`>= 50 dBZ`** (`53.277`) | 3.6% (`223.9 K`) | 23.7% (`225.7 K`) | 30.7% (`226.9 K`) | 25.9% (`228.1 K`) | 16.2% (`228.0 K`) | **57.9%** |

L'aspetto più rivelatore è la temperatura IR media per fascia di `QI`: per `Z >= 40 dBZ`, i pixel con `QI in (0.0, 0.2]` hanno **`IR_108` medio = `226.5 K`, `BTD` medio = `-5.0 K` e solo il `4.1%` di pixel caldi (`IR > 260 K`)**, mentre i pixel accettati con `QI in (0.5, 0.8]` sono **più caldi (`233.1 K`, `BTD = -8.2 K`) e con quasi il doppio di potenziali falsi echi caldi (`7.6%` con `IR > 260 K`)**. Questo dimostra che `QI <= 0.5` in OPERA non isola solo rumore: penalizza sistematicamente grandi porzioni di **convezione profonda reale** (attenuazione, distanza dal radar, copertura composita). Nascondere questi pixel — o peggio trattarli come sfondo `0` — distrugge visivamente e statisticamente la coerenza spaziale dei sistemi convettivi.

### 3.2 Causa 2 — Frammentazione indotta dalla Maschera D (`50/40` + chiusura + gaussiana) e asimmetria di scala

- **Dipendenza dal seme `>= 50 dBZ`:** sull'intero set di 100 eventi, solo il **`44.7%`** dei pixel validi `>= 40 dBZ` (`QI > 0.2`, `187.786` px) ha un seme `>= 50 dBZ` entro `3×3` pixel SEVIRI (`~14 km`), e il **`57.9%`** entro `5×5` (`~23 km`). Con `QI > 0.5` (`92.730` px) le frazioni sono **`47.7%`** e **`60.9%`**. Tutte le celle convettive tra 40 e 49 dBZ prive di un nucleo $\ge 50\text{ dBZ}$ connesso (o il cui seme 50 dBZ ricade in un pixel a `QI <= 0.5`) spariscono completamente dalla Maschera D.
- **Perdita da smoothing gaussiano:** in `audit_5340` (`opera_rdt_s0877_e0005340`), la convoluzione gaussiana con soglia 0.5 elimina **`665 / 3.562` (`18.7%`)** delle osservazioni di nucleo `>= 50 dBZ`.
- **Asimmetria fisica di scala rispetto a RDT:** sui **3.484 video** del catalogo completo (`gallery_area_metrics.sqlite3`), la mediana di `radar_area` è **`227.7 km²`** (IQR `90.7–555.5`), contro una mediana di `rdt_area` di **`33.797 km²`** (rapporto **`~148×`**). Ne segue un `overlap_ratio` mediano del **`76.4%`** (il radar cade quasi sempre dentro RDT), ma un **`IoU` mediano dello `0.46%`** (`p90 = 2.15%`, `max = 10.58%`). Aspettarsi che l'eco radar intenso riempia l'intero contorno RDT è fisicamente sbagliato: l'updraft convettivo attivo occupa tipicamente il **5–15%** dell'incudine fredda.

### 3.3 Causa 3 — Contaminazione da clutter stazionario, echi anomali e bias di campionamento

L'ordinamento di `green100` per massima area di intersezione e la mancata rimozione del clutter introducono forti bias:
- **Persistenza fissa (`persistence.json` / `recurrence.json`):** `65/100` finestre hanno almeno una posizione costantemente `>= 40 dBZ` su tutti e 6 i frame (`52/100` anche con escursione IR `>= 10 K`); `32/100` hanno pixel costantemente `>= 50 dBZ`; `4/100` hanno valori **identici al decimo di dBZ** su tutti i 6 frame; `27/100` contengono pixel `> 95 dBZ` (`13/100` su tutti e 6 i frame, `452` pixel SEVIRI nell'audit H5).
- **Concentrazione geografica e temporale:** nei `3.645` eventi selezionati, il **`93.9%` (`3.422/3.645`) proviene dal solo 2022**. In `green100`, **`36/100` eventi** (e **14 dei primi 20**) sono nel box alpino `[45–48°N, 6–11°E]`, dove orografia, blocchi di fascio e clutter di montagna dominano.
- **Impatto della contaminazione calda:** sui `221.430` pixel `>= 40 dBZ` negli `.npz` di `green100`, il **`9.5%`** ha `IR_108 > 260 K` e quasi metà (`46.9%`) ha `WV 6.2 - IR 10.8 <= -5 K`, con netto divario fra estate MJJAS (`71` eventi: `IR` mediano `226.8 K`, `BTD` mediano `-3.0 K`) e mesi freddi (`29` eventi: `IR` mediano `240.4 K`, `BTD` mediano `-9.9 K`, caratterizzati da convezione bassa o *bright band*).

### 3.4 Causa 4 — Parallasse geostazionaria non corretta

Nel protocollo attuale `parallax: false` (MSG centrato a `9.5°E`, latitudini medie europee `40–55°N`). Una sommità nuvolosa a `10–14 km` di quota viene proiettata dal satellite **più a nord** (e leggermente spostata rispetto al meridiano `9.5°E`) rispetto alla colonna precipitante vista dal radar al suolo.

La cross-correlazione 2D fra `BTD = WV 6.2 - IR 10.8` e `Z >= 40 dBZ` su tutti i 100 eventi mostra uno spostamento sistematico e coerente con la geometria MSG:

| Sottoinsieme (`green100`) | `n` eventi | `r(0, 0)` | Picco `r(dy, dx)` | Shift ottimale `(dy, dx)` px SEVIRI | Guadagno |
|---|---:|---:|---:|---|---|
| **Tutti i 100 eventi** | 100 | `0.1913` | `0.2037` | `dy = +2` (SUD), `dx = -1` (OVEST) | `+6.5%` |
| **Puliti (`non-persistent40`)** | 35 | `0.1752` | `0.1869` | `dy = +1` (SUD), `dx = -1` (OVEST) | `+6.7%` |
| **Nubi profonde (`min IR < 225 K`)** | 83 | `0.1868` | `0.2004` | `dy = +2` (SUD), `dx = -1` (OVEST) | `+7.3%` |
| **Profonde + Est (`lon > 15°E`)** | 18 | `0.2173` | `0.2347` | `dy = +2` (SUD), `dx = -1` (OVEST) | `+8.0%` |
| **Profonde + Ovest (`lon < 5°E`)** | 20 | `0.1367` | `0.1512` | `dy = +2` (SUD), `dx = 0` | `+10.6%` |

Un offset di `1–2` pixel SEVIRI equivale a **~5–12 km medi** (fino a `15–20 km` per OT a `13–14 km`): su una cella convettiva di raggio `5–10 km`, questo sposta letteralmente il bersaglio radar fuori dal contorno OT/nucleo più freddo, riducendo l'IoU pixel-per-pixel a occhio nudo e penalizzando qualunque modello locale privo di informazione geometrica.

### 3.5 Causa 5 — Lead–lag temporale fisico (+15 / +30 minuti)

Nei 35 eventi puliti (`non-persistent40`), la correlazione tra il tasso di raffreddamento su 15 minuti (`-dIR_15m = IR(t-1) - IR(t)`) e la presenza di eco convettivo forte (`Z >= 40 dBZ`) al tempo `t + lag` è nettamente asimmetrica:

| Lag (`radar - satellite`) | `-30 min` | `-15 min` | `0 min` (sincrono) | **`+15 min`** | `+30 min` |
|---|---:|---:|---:|---:|---:|
| `corr(-dIR_15m, Z >= 40 dBZ)` (35 puliti) | `-0.0517` | `-0.0468` | `+0.0218` | **`+0.0618`** | `+0.0539` |
| `corr(BTD, Z >= 40 dBZ)` (35 puliti) | `0.1325` | `0.1511` | **`0.1680`** | `0.1560` | `0.1271` |

Il raffreddamento della sommità precede leggermente il picco di riflettività radar negli eventi campionati, mentre `BTD` è massimo in fase sincrona. Va però interpretato con cautela: una correlazione di `+0.0618` su 35 eventi selezionati è **suggeritiva ma debole** e non dimostra di per sé una relazione causale isolata (concorrono avvezione, shear, inclinazione dell'updraft e tempi di scansione). Un modello spazio-temporale come **VideoMAE su 16 frame a 5 minuti (75 minuti)** resta comunque strutturalmente adatto a verificare se la storia recente a 5 minuti aggiunga skill oltre il solo istante sincrono.

### 3.6 Causa 6 — Prova quantitativa di apprendibilità (confronto mascherato vs non mascherato)

La tabella seguente riassume i risultati sui **100/100 eventi** di `green100` (5-fold cross-validation raggruppata per evento, regressione lineare Ridge su 14 feature elementari da soli 2 canali `IR10.8 + WV6.2` a 15 minuti), confrontando la valutazione **UNMASKED** (dove i pixel `detected` con `QI <= q_min` vengono trattati come `0`, replicando la vista `green100`) contro la valutazione **MASKED** (`valid = undetect | (detected & QI > q_min)`, escludendo `nodata` e `low-QI detected`):

| Subset / Modalità | Target & Scala | Prev. | `BTD` statico (`AUC` / `AP`) | Ridge 2-ch (`AUC` / `AP` / `Lift`) | `FSS` (`23 km`) |
|---|---|---:|---|---|---:|
| `ALL 100 · UNMASKED QI>0.5` | `Z >= 40 dBZ @ 1×1 px` | `2.01%` | `0.777` / `0.055` | `0.792` / `0.059` (`2.9×`) | `0.157` |
| **`ALL 100 · MASKED QI>0.5`** | `Z >= 40 dBZ @ 1×1 px` | `3.25%` | `0.891` / `0.232` | **`0.896` / `0.238` (`7.3×`)** | **`0.376`** |
| `ALL 100 · UNMASKED QI>0.2` | `Z >= 40 dBZ @ 1×1 px` | `3.95%` | `0.790` / `0.112` | `0.800` / `0.120` (`3.0×`) | `0.283` |
| **`ALL 100 · MASKED QI>0.2`** | `Z >= 40 dBZ @ 1×1 px` | `5.32%` | `0.864` / `0.259` | **`0.869` / `0.266` (`5.0×`)** | **`0.442`** |
| `ALL 100 · MASKED QI>0.2` | `Z >= 40 dBZ @ 3×3 px (~14 km)` | `11.01%` | `0.845` / `0.402` | `0.858` / `0.420` (`3.8×`) | `0.532` |
| `ALL 100 · MASKED QI>0.2` | `Z >= 40 dBZ @ 5×5 px (~23 km)` | `15.92%` | `0.824` / `0.478` | `0.841` / `0.502` (`3.2×`) | `0.560` |
| `ALL 100 · MASKED QI>0.2` | `Z >= 35 dBZ @ 1×1 px` | `9.47%` | `0.864` / `0.389` | `0.873` / `0.405` (`4.3×`) | `0.544` |
| `ALL 100 · MASKED QI>0.2` | `Z >= 35 dBZ @ 5×5 px (~23 km)` | `21.82%` | `0.823` / `0.561` | `0.843` / `0.597` (`2.7×`) | `0.612` |
| `CLEAN (35) · MASKED QI>0.2` | `Z >= 40 dBZ @ 1×1 px` | `3.87%` | `0.877` / `0.233` | `0.880` / `0.206` (`5.3×`) | `0.384` |
| `CLEAN (35) · MASKED QI>0.2` | `Z >= 40 dBZ @ 5×5 px (~23 km)` | `13.41%` | `0.814` / `0.436` | `0.834` / `0.442` (`3.3×`) | `0.495` |
| **`SUMMER (71) · MASKED QI>0.2`** | `Z >= 40 dBZ @ 1×1 px` | `5.86%` | `0.878` / `0.297` | **`0.886` / `0.311` (`5.3×`)** | **`0.532`** |
| **`SUMMER (71) · MASKED QI>0.2`** | `Z >= 40 dBZ @ 3×3 px (~14 km)` | `11.40%` | `0.865` / `0.455` | **`0.877` / `0.487` (`4.3×`)** | **`0.593`** |
| **`SUMMER (71) · MASKED QI>0.2`** | `Z >= 40 dBZ @ 5×5 px (~23 km)` | `16.16%` | `0.844` / `0.530` | **`0.859` / `0.569` (`3.5×`)** | **`0.595`** |
| `SUMMER (71) · MASKED QI>0.5` | `Z >= 40 dBZ @ 1×1 px` | `3.42%` | `0.904` / `0.267` | `0.909` / `0.282` (`8.2×`) | `0.514` |

**Lettura chiave e significato delle metriche (perché il segnale è realmente apprendibile):**

Per interpretare correttamente questi numeri senza cadere nell'illusione dell'accuracy globale (che sarebbe artificialmente altissima ~95–98% su un fenomeno raro), occorre distinguere il ruolo di ciascuna metrica:

- **`AUROC` (Area Under ROC Curve, 0.5 = caso casuale, 1.0 = separazione perfetta):** misura la probabilità che un pixel scelto a caso con convezione forte (`Z >= 40 dBZ`) riceva un punteggio più alto di un pixel scelto a caso senza convezione. Valori di `0.86–0.91` indicano che il segnale radiometrico separa già in modo molto netto i nuclei attivi dalla maggior parte della scena. Tuttavia, quando i pixel positivi rappresentano solo il `2–5%` della scena (o lo `0.1–0.5%` su box interi da `1.000 km`), l'`AUROC` può apparire ottimistica anche in presenza di numerosi falsi allarmi residui sotto l'incudine fredda.
- **`PR-AUC` o `AP` (Average Precision / Precision-Recall AUC):** è la metrica **decisiva** in regime fortemente sbilanciato, perché penalizza direttamente i falsi positivi tra i pixel con punteggio più alto. Un predittore casuale ottiene un'AP pari alla sola prevalenza `p` (es. `0.0325` al `3.25%`). Il **`Lift = AP / p`** misura quante volte il modello concentra i veri nuclei convettivi rispetto al caso: un `Lift = 7.3×` su `QI > 0.5` (`AP = 0.238`) e **`5.0–5.3×`** su `QI > 0.2` (`AP = 0.266–0.311` in estate MJJAS) indica una reale capacità di localizzazione selettiva.
- **`FSS` (Fractions Skill Score, qui a scala 23 km):** è la metrica standard in meteorologia operativa per la verifica di precipitazione e convezione ad alta risoluzione, perché evita la *double penalty* (doppia penalizzazione: falso allarme + mancato evento) quando un nucleo è previsto corretto ma spostato di 1–2 pixel per parallasse o advection. Un **`FSS = 0.442`** su tutti i 100 eventi e **`0.532–0.595`** in estate MJJAS già con 2 soli canali e una regressione lineare è un risultato fisicamente robusto (in verifica nowcasting operativa, `FSS >= 0.5` è la soglia classica di utilità skill).
- **Perché passare da `UNMASKED` a `MASKED` quadruplica l'`AP` (`0.059 -> 0.238` su `QI > 0.5`; `0.120 -> 0.266` su `QI > 0.2`):** nella modalità `UNMASKED`, il modello viene valutato (e, durante il training, **punito**) sui pixel `detected` a basso `QI` trattandoli come `0` (nessuna pioggia). Poiché quei pixel sono spesso il cuore della convezione profonda attenuata o ai bordi di copertura dei singoli radar, la loss insegna al modello che **una nube freddissima con `BTD` positivo «non è convezione»**, creando un gradiente contraddittorio. Mascherare quei pixel (`weight = 0`, senza mai forzarli a `0`) ripristina la coerenza fisica tra input e target.
- **Perché questa tabella è un *lower bound* molto conservativo per VideoMAE SSL:** il modello Ridge usato qui disponeva soltanto di: (i) **2 canali** (`IR 10.8` e `WV 6.2`), ignorando gli altri 5 canali (`WV 7.3`, `IR 8.7`, `IR 9.7`, `IR 12.0`, `IR 13.4`) fondamentali per fase microfisica del ghiaccio, spessore ottico e altezza rispetto alla tropopausa; (ii) **cadenza 15 minuti** anziché **5 minuti** (perdendo la firma rapida di overshooting top e il *lead–lag* di `+15 min` catturato dai 16 frame SEVIRI); (iii) **una combinazione lineare statica** priva di geometria di vista (parallasse), di contesto spazio-temporale multi-scala (100–500 km attorno al nucleo) e di rappresentazioni non lineari apprese in self-supervised su tutto l'archivio europeo.

---

## 4. Strategia proposta per dati, target, geometria e campionamento

L'obiettivo resta quello definito in [`ROADMAP_CLOUD_PRODUCTS_TO_OPERA.md`](ROADMAP_CLOUD_PRODUCTS_TO_OPERA.md): addestrare `VideoMAE-Base SSL` (+ `SubPatchFPN3D` + ramo skip locale a 7 canali) su target OPERA, rispettando tutti gli invarianti di [`AGENTS.md`](../AGENTS.md) e [`RDT_plan.md`](../RDT_plan.md) (pretraining SSL separato e intatto, input 7 canali in Kelvin con normalizzazione globale condivisa del pretraining, nessuna trasformazione geometrica vietata, cadenza SEVIRI a 5 minuti su 16 frame). Di seguito il dettaglio operativo completo dei sei interventi sui dati e sulla formulazione del problema (applicati nel Dataset v1 descritto in Sezione 5); le istruzioni complete per il training sul backbone preaddestrato sono raccolte nella Sezione 6.

### 4.1 Intervento 1 — Semantica rigorosa di Validità e Qualità OPERA (Tri-stato esplicito)

Il difetto più grave della pipeline storica era collassare in una singola maschera booleana tre stati fisicamente incompatibili: *«assenza di pioggia osservata»*, *«assenza di misura / fuori copertura»* e *«eco rilevato con basso indice di qualità `QI`»*. Nei file ODIM H5 di OPERA (`dataset1 = DBZH`, `dataset2 = QIND`) si osserva che il **100.0000%** dei pixel `DBZH == undetect` ha `QIND == nodata`, mentre circa il **66.9%** degli echi reali `>= 40 dBZ` (e il **75.09%** dei pixel sotto incudine profonda) ha `QIND <= 0.5`.

La soluzione adotta un codice di stato esplicito `uint8` (`STATUS_*` in `src/emma_gpm/opera_dataset.py`) con separazione netta tra osservazione, QC e target:

| Codice | Stato grezzo OPERA ODIM H5 (`DBZH`, `QIND`) | `valid_mask` | Valore target | Peso loss | Motivazione fisica e statistica |
|---:|---|---|---|---|---|
| `0` | Fuori dominio / `DBZH == nodata` / non finito | `False` | ignorato (`255`/`NaN`) | `0.0` | Assenza reale di misura radar. |
| `1` | **`DBZH == undetect`** *(anche con `QIND == nodata`)* | **`True`** | **`0.0` (negativo valido)** | `1.0` | Confermato su 3.000.549/3.000.549 pixel: ignorarlo distruggerebbe tutti i cieli sereni e gli *hard negatives*. |
| `2` | **`DBZH detected` con `QI > q_min` e `DBZH <= 75 dBZ`** | **`True`** | target (`soft` / ordinale) | `1.0` | Raccomandato **`q_min = 0.2`** (preserva più osservazioni nei sistemi convettivi estesi, pur includendo echi a qualità più incerta). **Attenzione:** `OperaSeviriDataset(..., qi_threshold=0.5)` a runtime filtra la media aggregata `qi_mean` della cella SEVIRI, **non** il `QI` nativo a 2 km (che richiede di rigenerare i target con `qi_min=0.5`). |
| `3` | `DBZH detected` con `0 <= QI <= q_min` o `QIND` invalido | **`False`** | **mascherato** | `0.0` | **Mai trattare `low-QI detected` come `0` negativo.** La temperatura IR fredda rende plausibile che una quota rilevante corrisponda a convezione reale, ma non convalida in modo indipendente la riflettività misurata sotto la nube. |
| `4` | Pixel incluso nella mappa di clutter climatologico o *stuck* | **`False`** | **mascherato** | `0.0` | Elimina torri alpine, raggi spuri e dischi bloccati anche quando `QI = 1.0`. |
| `5` | `DBZH > 75 dBZ` o `DBZH < -100 dBZ` | **`False`** | **mascherato** | `0.0` | Echi anomali / codici non fisici (più conservativo del vecchio limite `95 dBZ`). |
| `6` | `DBZH == undetect` circondato da `> 50%` di `nodata` (finestra `11×11` a 2 km) | **`False`** | **mascherato** | `0.0` | Protegge i bordi ciechi del composito (es. limiti su mare/confini esterni) da falsi negativi `0`. |

### 4.2 Intervento 2 — Quality Control radar indipendente dal QI

L'audit di `001` e `002` mostra che **`QI = 1.0` non protegge dal clutter stazionario né da valori fisicamente impossibili (`> 95 dBZ`)**. Per questo il QC viene eseguito sul composito nativo a 2 km **prima** dell'aggregazione sulla griglia SEVIRI, attraverso quattro meccanismi complementari:

1. **Taglio fisico stretto:** ogni eco con `DBZH > 75 dBZ` o `DBZH < -100 dBZ` è marcato `STATUS_ANOMALOUS_MASKED (5)`.
2. **Mappa climatologica di clutter stazionario (*train-only*):** calcolata esclusivamente sulle giornate del split di training (senza alcun leakage verso Validation/Test) campionando coppie a 15 minuti. Un pixel nativo 2 km viene marcato `STATUS_CLUTTER_MASKED (4)` se soddisfa almeno uno dei tre criteri rispetto al fondo locale (filtro mediano `25×25`, ~50 km):
   - tasso `DBZH > 75 dBZ >= 0.5%` (su almeno `20` osservazioni);
   - tasso *stuck* (`|DBZH(t+15m) - DBZH(t)| <= 0.5 dBZ` con `DBZH >= 40 dBZ`) con almeno `3` occorrenze, rate `>= 0.3%` e `> 5×` il fondo locale;
   - tasso persistente `DBZH >= 45 dBZ >= 1.5%` e `> 4×` il fondo locale.
   Con questa regola relativa al fondo locale si rimuovono con precisione torri alpine, raggi radiali anomali (es. Islanda/Norvegia) ed echi bloccati, senza mai mascherare regioni naturalmente più convettive.
3. **Guardia *anti-stuck* per sequenza:** all'interno di ogni singola clip, se un pixel nativo mantiene un valore `>= 40 dBZ` esattamente identico (`ptp == 0.0`) su tutti i frame della finestra (`>= 4` frame), viene aggiunto dinamicamente alla maschera di clutter.
4. **Stratificazione stagionale (*Bright Band*):** nei mesi freddi (ONDJFMA), l'isoterma di `0°C` bassa produce echi intensi da *bright band* e convezione shallow con `IR_108 > 240 K`. Il Dataset v1 mantiene il core di training sui mesi caldi convettivi (**MJJAS**) e traccia data/ora di ogni clip per consentire sempre il breakdown stagionale in valutazione.

### 4.3 Intervento 3 — Riformulazione multi-testa del target OPERA (abbandono della Maschera D 50/40)

La vecchia Maschera D combinava tre scelte rigide che frammentavano i bersagli: soglia di seme `>= 50 dBZ` (che elimina il `55%` delle celle valide `40–49 dBZ`), filtro `QI > 0.5` e smoothing gaussiano con soglia binaria `0.5` (che erode il `18.7%` dei nuclei `>= 50 dBZ`). La nuova pipeline proietta i `3×3` sotto-pixel nativi OPERA dentro ciascun pixel SEVIRI (richiedendo copertura sub-pixel valida `>= 0.5`) e costruisce **tre teste complementari**:

1. **Testa primaria — Target *soft* continuo d'intensità (`soft_target`, `[0, 1]`):**
   - applica una funzione cubica *smoothstep* sulla riflettività nativa 2 km valida: `0.0` per `Z <= 35 dBZ`, transizione liscia fino a `0.5` a `42.5 dBZ` (solo *prima* dello smoothing spaziale; dopo media/gaussiana `0.5` può derivare da un mix di echi deboli e forti), `1.0` per `Z >= 50 dBZ`. **Non è una probabilità**, bensì un indice continuo di intensità/estensione convettiva locale;
   - esegue una **convoluzione gaussiana normalizzata per la copertura valida** (`sigma = 5.0 km`, `min_coverage = 0.75` in v1, parametrizzato come `soft_min_coverage` in `build_clip_opera_targets` per v1.1), escludendo **sia dal numeratore sia dal denominatore** tutti i pixel `low-QI`, `clutter`, `anomalous` e `nodata`;
   - **compromesso di copertura (Sezione 5.3C):** `min_coverage = 0.75` rende più prudente la stima spaziale ma esclude il `47–59%` dei pixel-frame `>= 40 dBZ` da `soft_target`; per questo il loader separa **`valid_mask`** (validità radar piena, allineata a `ord_1px`) da **`soft_valid_mask`** (subset dove `soft_target` è finito) e fornisce anche **`soft_local`** (smoothstep non smussato su `z_max_dbz`, disponibile sul `100%` di `valid_mask`).
2. **Testa secondaria — Classificazione multi-soglia ordinale a doppia scala (`ord_1px` e `ord_3px`):**
   - classi `uint8`: `0` (`< 35 dBZ`), `1` (`35–40 dBZ`), `2` (`40–50 dBZ`), `3` (`>= 50 dBZ`), `255` (`ignore_index` per ogni cella non valida);
   - `ord_1px` valuta il massimo valido sub-pixel `3×3` nella cella SEVIRI (localizzazione precisa);
   - `ord_3px` applica un max-pool `3×3` (`~14 km`) sui soli pixel validi per fornire un gradiente stabile rispetto alla parallasse residua delle nubi più alte.
3. **Testa ausiliaria — Riflettività continua (`z_max_dbz`, `z_p90_dbz`) e `qi_mean`:**
   - permette una loss di regressione Huber mascherata anche nella fascia stratiforme/di innesco (`20–35 dBZ`). *(Nota: `qi_mean` è la media dei QI dei sotto-pixel già accettati e non conserva la coppia `(Z, QI)` individuale; un'ablazione esatta `QI > 0.5` richiede rigenerazione con `qi_min=0.5`.)*

### 4.4 Intervento 4 — Gestione esplicita della parallasse senza alterare il backbone SSL

Per un osservatore geostazionario sopra `9.5°E` (MSG) alle latitudini europee (`36–56°N`), un overshooting top a `12 km` di quota appare spostato di **~2.7–3.3 pixel a nord** rispetto alla colonna precipitante vista dal radar al suolo (con componente est-ovest negativa a est di `9.5°E` e positiva a ovest). L'audit 2D lo conferma direttamente (`+6.5%` fino a `+10.6%` di correlazione con shift verso sud).

Poiché **VideoMAE SSL non deve mai ricevere canali extra all'input né crop distorti**, la geometria viene gestita con un modello analitico esatto **WGS84 + ECEF ray-intersection** (`compute_seviri_view_geometry`):

- **Approccio P1 (Principale — implementato in `view_geometry.npz`):** precalcolare per l'intero dominio north-up/west-left la mappa statica a 4 canali `geom_4ch = [dp_y_px_per_km, dp_x_px_per_km, (lat - 47.5)/15.0, cos_zenith]`, dove `(dp_y, dp_x)` è il vettore di spostamento **(radar − sommità nuvolosa)** in pixel SEVIRI per ogni chilometro di quota cloud-top. Questa mappa entra **esclusivamente nel decoder** (`SubPatchFPN3D` / testa di fusione finale), dove può essere combinata con l'altezza implicita della nube estratta dal backbone SSL (da `IR 10.8`, `IR 13.4` e `WV 6.2/7.3`) per apprendere lo shift locale `1–3 px`.
- **Approccio P2 (Ablazione futura):** proiezione esplicita a terra dei campi satellitari mediante altezza cloud-top stimata da `IR 10.8` + profilo termico/UTLS, per confrontare la rettifica geometrica esplicita rispetto al conditioning nel decoder.

### 4.5 Intervento 5 — Campionamento stratificato multi-anno senza bias RDT

Il catalogo storico `RDT-overlap` è inadatto al training perché: (i) esclude per costruzione i negativi puri e le celle calde mancate da RDT; (ii) concentra il `93.9%` degli eventi nel solo 2022 e il `36%` (`14/20` top) nel box alpino; (iii) premia la massima area d'intersezione, attirando clutter persistente.

La strategia di costruzione del Dataset v1 sostituisce completamente quel catalogo con un reticolo di crop regolari `224×224` (`stride = 64`, copertura OPERA attiva `>= 60%`, **68 posizioni candidate** di cui `2` alpine e `66` extra-alpine) campionato con **zero utilizzo di label RDT** e proporzioni bilanciate **40 / 30 / 20 / 10**:

- **40% `convective_positive`:** `n_p40 >= 30` in screening (`>= 20` esatti post-subgrid), con **tetto massimo alpino `<= 25%`** sui positivi per forzare generalizzazione su pianure continentali, Mediterraneo, Iberia ed Europa orientale/settentrionale;
- **30% `hard_negative`:** frazione fredda significativa (`(IR < 245 K) | (BTD > -6 K) >= 3%`) con convezione forte assente o trascurabile (`n_p40 <= 20` e `n_p40 / n_cold < 0.003`). È il regime più importante per insegnare a VideoMAE a distinguere gli updraft attivi dalle incudini passive o dai falsi allarmi tipo RDT;
- **20% `stratiform_moderate`:** pioggia diffusa debole-moderata (`15 <= Z < 35 dBZ`, `strat_frac >= 0.5%`, `n_p40 <= 25`), essenziale per calibrare la risposta del modello nella fascia sub-convettiva;
- **10% `clear_low`:** scene sereno / nubi basse (`IR < 240 K` < 3%, `n_p40 == 0`, `strat_frac < 1%`), per ancorare il fondo a zero falsi allarmi.

A questo si aggiungono: (a) non sovrapposizione spaziale nella stessa finestra (`IoU <= 0.10`), (b) cap giornaliero per regime (garantisce diversità su decine di giornate sinottiche), (c) **embargo temporale di 48 ore** tra `train`, `validation` e `test`, e (d) inclusione esplicita di giornate **out-of-year 2023** nel `test` split.

### 4.6 Intervento 6 — Input 16 frame a 5 min e loss sparsa sui frame radar reali

In coerenza con il pretraining SSL e con il *lead–lag* fisico di `+15 / +30 min` misurato nell'audit, il modello riceve **sempre** il cubo completo `(T, C, H, W) = (16, 7, 224, 224)` a passo reale di **5 minuti** (75 minuti totali), ordinato in modo strettamente crescente e orientato north-up/west-left. Quando OPERA è disponibile a cadenza 15 minuti (2020–2023), la supervisione radar viene applicata **unicamente ai 6 frame sincroni reali** (`t = 0, 3, 6, 9, 12, 15`), ponendo `valid_mask = False` e `ord = 255` sugli altri 10 frame intermedi — **senza mai interpolare o ripetere il radar**. Questo permette a VideoMAE di usare i frame intermedi a 5 minuti per stimare velocità di raffreddamento, avvezione e sviluppo degli overshooting top, valutando la loss esclusivamente su osservazioni radar fisiche reali. Quando l'archivio verrà esteso al **2024+** (dove OPERA è disponibile a 5 minuti), lo stesso loader potrà abilitare tutti i 16 frame di supervisione senza cambiare architettura.

---

## 5. Dataset Operativo Costruito (`opera_seviri_dataset_v1_20261220`)

Tutte le strategie della Sezione 4 sono state implementate in [`src/emma_gpm/opera_dataset.py`](../src/emma_gpm/opera_dataset.py) (coperto da 9 unit test in [`tests/test_opera_dataset.py`](../tests/test_opera_dataset.py)), costruite tramite [`scripts/build_opera_seviri_dataset.py`](../scripts/build_opera_seviri_dataset.py) e visualizzate con [`scripts/render_opera_dataset_gallery.py`](../scripts/render_opera_dataset_gallery.py). I dati restano fuori da Git in:

- **Root dataset v1:** [`E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/`](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/)
- **Galleria interattiva completa (34 casi):** [`gallery/index.html`](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery/index.html)
- **Panoramica mappa di clutter (Train-only):** [`gallery/clutter_map_overview.png`](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery/clutter_map_overview.png)
- **Protocollo e riepilogo JSON:** [`protocol.json`](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/protocol.json) · [`dataset_summary.json`](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/dataset_summary.json)

### 5.1 Mappa climatologica di clutter (Train-only)

Calcolata su **880 coppie** a 15 minuti distribuite sui **110 giorni** del training split (`2022-05-01` → `2022-08-22`, `386.15 s`):

- pixel nativi attivi osservati (`n_obs >= 20`): **`2.196.906`**;
- pixel marcati come clutter (`clutter_mask == True`): **`9.995` (`0.455%`)**;
- breakdown (sovrapposti): `flag_over75 = 1.519`, `flag_stuck40 = 6.244`, `flag_ge45 = 4.416`;
- massimi osservati: `max_rate_ge45 = 53.6%`, `max_rate_stuck40 = 12.7%`.

L'ispezione visiva di `clutter_map_overview.png` conferma la rimozione pulita delle torri di clutter alpine, dei raggi spuri su Islanda/nord Europa e di singoli dischi/raggi radar fissi senza intaccare le pianure convettive.

### 5.2 Composizione reale degli split (embargo 48 h, zero leakage RDT)

| Split | Periodo (giorni overlap) | Date distinte clip | Clip totali (quota) | `conv_pos` / `hard_neg` / `strat` / `clear` | Alpi (`all` / `pos`) | `valid_frac` media | `pos40_px` | `low_qi_px` mascherati | `clutter_px` mascherati | Anni |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **`train`** | `2022-05-01 .. 2022-08-22` (`110 gg`) | **`62`** (`223` istanti) | **800 / 800** (`100%`) | `320 / 240 / 160 / 80` | `1.0%` / **`2.5%`** | `0.7294` | `374.493` | `12.520.901` | `541.292` | `2022: 800` |
| *Embargo 1* | `2022-08-23 .. 2022-08-24` (48 h) | — | — | — | — | — | — | — | — | — |
| **`validation`** | `2022-08-25 .. 2022-09-11` (`18 gg`) | **`12`** (`63` istanti) | **180 / 180** (`100%`) | `72 / 54 / 36 / 18` | `0.6%` / **`1.4%`** | `0.6961` | `85.228` | `2.804.190` | `124.722` | `2022: 180` |
| *Embargo 2* | `2022-09-12 .. 2022-09-13` (48 h) | — | — | — | — | — | — | — | — | — |
| **`test`** | `2022-09-15 .. 2022-09-30` + `2023-09-05 .. 2023-09-10` (`22 gg`) | **`13`** (`9` in 2022 + `4` in 2023) | **180 / 180** (`100%`) | `72 / 54 / 36 / 18` | `1.7%` / **`2.8%`** | `0.7364` | `98.836` | `2.872.198` | `118.031` | **`2022: 114 · 2023: 66`** |

*(Nota sulla concentrazione sinottica: nel `test` 2023 **due sole giornate** concentrano l'**`83,75%`** dei pixel `>= 40 dBZ` (`66` clip su `4` date); nel `test` 2022 **quattro giornate** concentrano il **`94,2%`**. Inoltre, `hard_negative` e `clear_low` sono **strati di scena** e possono contenere piccole sacche locali `>= 40 dBZ` — es. mediana `6–14 px`, max `112 px` nei `hard_negative` dopo max-pooling `3×3` — quindi i falsi allarmi vanno sempre valutati a livello pixel sui soli `ord_1px == 0`.)*

### 5.3 Confronto quantitativo Prima vs Dopo (diagnostica 10 casi + Validation/Test v1)

**A) Recupero sui 10 casi diagnostici di `green100`** (`manifests/diagnostic_before_after.csv`, pixel `Z >= 40 dBZ` su 6 frame):

| Indice | Evento | `legacy_D` (`QI>0.5`, 50/40) | `new_pos40` (`QI>0.2`, post-QC) | Rapporto | `low_qi` mascherati | `clutter` mascherati |
|---:|---|---:|---:|---:|---:|---:|
| **001** | `opera_rdt_s0877_e0000016` | `2.142` | `5.272` | **`2.46×`** | `58.027` | `2.876` |
| **002** | `opera_rdt_s0877_e0005340` | `2.780` | `17.367` | **`6.25×`** | `99.343` | `4.274` |
| **003** | `opera_rdt_s0867_e0004438` | `1.932` | `5.468` | **`2.83×`** | `21.583` | `1.888` |
| **004** | `opera_rdt_s0874_e0002118` | `1.694` | `6.543` | **`3.86×`** | `69.303` | `2.085` |
| **010** | `opera_rdt_s0883_e0005091` | `2.106` | `10.823` | **`5.14×`** | `107.164` | `3.791` |
| **014** | `opera_rdt_s0877_e0002967` | `517` | `3.045` | **`5.89×`** | `39.169` | `1.032` |
| **015** | `opera_rdt_s0877_e0001776` | `845` | `6.804` | **`8.05×`** | `47.892` | `2.541` |
| **033** | `opera_rdt_s0872_e0005824` | `626` | `3.876` | **`6.19×`** | `27.732` | `567` |
| **037** | `opera_rdt_s0870_e0000679` | `265` | `1.373` | **`5.18×`** | `13.221` | `727` |
| **052** | `opera_rdt_s0869_e0002566` | `239` | `5.006` | **`20.95×`** | `65.094` | `1.948` |

**B) Separabilità parametrica zero-shot (`WV_062 - IR_108`) sull'intero Validation + Test (360 clip stratificate, `~4.8M` campioni sub-sampled):**

| Configurazione target (`Validation + Test` v1) | Prevalenza | `BTD AUROC` | `BTD AP (PR-AUC)` | `Lift` (`AP / prev`) | Campioni |
|---|---:|---:|---:|---:|---:|
| `legacy_unmasked_qi050_z40_1px` *(riferimento storico)* | `0.087%` | `0.8726` | `0.0049` | `5.69×` | `5.229.349` |
| `new_masked_qi050_z40_1px` *(solo fix maschera + clutter)* | `0.096%` | `0.9145` | `0.0192` | `20.06×` | `4.731.278` |
| **`new_masked_qi020_z40_1px` *(v1 raccomandato)*** | **`0.237%`** | **`0.9181`** | **`0.0525`** | **`22.13×`** | `4.854.432` |
| `new_masked_qi020_z35_1px` *(testa sviluppo `>= 35 dBZ`)* | `0.478%` | `0.9195` | `0.0899` | `18.84×` | `4.854.432` |
| `new_masked_qi020_z40_3px` *(testa toll. parallasse `3×3`)* | `0.559%` | `0.8928` | `0.0717` | `12.82×` | `4.854.432` |

*(Nota metodologica: il salto `0.0049 -> 0.0525` mescola tre fattori — mascheratura dei `low-QI`, variazione di soglia `QI` `0.5 -> 0.2` e variazione di prevalenza `0.087% -> 0.237%`. Per isolare l'effetto puro della mascheratura a prevalenza quasi costante va guardata la riga `new_masked_qi050_z40_1px`, dove l'AP passa comunque da `0.0049` a `0.0192` e il `Lift` da `5.69×` a `20.06×`. Con calcolo AP **tie-grouped** esatto — ora implementato in `_fast_auroc_ap` — sul medesimo sub-sampling l'AP BTD complessiva vale `0.0515` contro `0.0525` della prima stima con pareggi ordinati singolarmente.)*

**C) Verifica full-pixel (senza sub-sampling, AP tie-grouped) per periodo e dentro le nubi fredde (`IR_108 < 235 K`, solo diagnostica):**

| Split | Pixel-frame validi (tutti) | `>= 40 dBZ` | Prev. | `AP −IR108` | `AP BTD` | Pixel-frame freddi (`<235 K`) | `>= 40 dBZ` | Prev. | `AP −IR108` | `AP BTD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Validation 2022`** | `37.721.715` | `85.228` | `0,226%` | `0,0587` | **`0,0701`** | `456.671` | `21.092` | `4,62%` | `0,1774` | **`0,2072`** |
| **`Test 2022`** | `24.686.102` | `85.772` | `0,347%` | `0,0296` | **`0,0401`** | `578.134` | `17.663` | `3,06%` | `0,0822` | **`0,1115`** |
| **`Test 2023`** | `15.221.357` | `13.064` | `0,086%` | **`0,0445`** | `0,0320` | `123.085` | `3.173` | `2,58%` | **`0,1616`** | `0,1070` |

*(Lettura: anche escludendo il facile sfondo sereno con `IR_108 < 235 K`, entrambi i predittori superano nettamente la prevalenza. Nel `2023` (solo `4` giornate), `−IR108` supera `BTD`, segnalando variabilità regime/evento e confermando l'utilità di valutare sempre **sia metriche aggregate sia medie per giornata/evento**.)*

**D) Audit di disponibilità di `soft_target` (`min_coverage = 0.75`, `sigma = 5 km`) sui 1.160 NPZ v1:**

| Split | Validità radar priva di `soft_target` | `>= 40 dBZ` totali | `>= 40 dBZ` senza `soft_target` | `>= 50 dBZ` totali | `>= 50 dBZ` senza `soft_target` |
|---|---:|---:|---:|---:|---:|
| **`Train 2022`** | `1,88%` | `374.493` | **`47,0%`** | `82.349` | **`58,7%`** |
| **`Validation 2022`** | `2,12%` | `85.228` | **`57,4%`** | `21.319` | **`67,0%`** |
| **`Test 2022`** | `1,93%` | `85.772` | **`22,8%`** | `7.130` | **`41,6%`** |
| **`Test 2023`** | `1,93%` *(Test totale)* | `13.064` | **`59,6%`** | `3.344` | **`66,7%`** |

*(Azione applicata in `OperaSeviriDataset`: **`valid_mask`** non è più intersecata con la finitezza di `soft_target`, ma coincide con la validità radar piena allineata a `ord_1px != 255`. Per la sola testa smussata `soft_target` è esposta la maschera dedicata **`soft_valid_mask`**, affiancata da **`soft_local`** — smoothstep non smussata su `z_max_dbz` — disponibile sul `100%` di `valid_mask`. Per un futuro Dataset v1.1 è ora parametrizzabile `soft_min_coverage` in `build_clip_opera_targets`.)*

**Esempi visivi verificati dalla galleria v1:**
- `convective_positive` 2023 (Iberia, `39.2°N, -6.5°E`): [`test_20230908T2100_y384_x0320/f2.png`](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery/cases/test_20230908T2100_y384_x0320/f2.png) — torri isolate (`IR min = 209.9 K`), target soft nitido (`283 px`), raggio clutter rimosso, parallasse `dy=+2.7 px, dx=+0.9 px`.
- `convective_positive` 2022 extra-Alpi (Ungheria, `47.4°N, 18.1°E`): [`test_20220930T0130_y192_x0960/f2.png`](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery/cases/test_20220930T0130_y192_x0960/f2.png) — MCS esteso (`1.545 px` validi `Z>=40`), `low-QI` arancione correttamente mascherato (`8.943 px`), strie anomale `>75 dBZ` isolate.
- `hard_negative` (`36.6°N, -5.9°E`): [`test_20220924T2100_y448_x0320/f2.png`](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery/cases/test_20220924T2100_y448_x0320/f2.png) — vasta incudine fredda (`IR min = 211.0 K`, `cold_frac = 16.7%`) con `0 px` di `Z>=40` e bordo sud `nodata` mascherato in grigio scuro.
- `stratiform_moderate` (`44.5°N, -2.8°E`): [`test_20220930T2230_y256_x0448/f2.png`](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery/cases/test_20220930T2230_y256_x0448/f2.png) — ampio scudo stratiforme `15–35 dBZ` (`4.667` px validi rilevati, `7 px` `>=40`), raggio clutter in basso a destra rimosso.

### 5.4 Schema file e API `OperaSeviriDataset`

Ogni file `targets/<split>/<clip_id>.npz` contiene gli array sui 6 frame radar sincroni (`T_r = 6`, `H = W = 224`):

| Chiave | Shape / dtype | Descrizione |
|---|---|---|
| `radar_frame_indices` | `(6,) int64` | Indici `[0, 3, 6, 9, 12, 15]` sulla timeline da 16 frame SEVIRI. |
| `radar_times` | `(6,) str` | Timestamp UTC `YYYYMMDDTHHMM` dei 6 file OPERA reali. |
| `valid_mask` | `(6, 224, 224) bool` | `True` solo dove stato ∈ `{1 (undetect), 2 (detected QI>0.2)}`. |
| `status` | `(6, 224, 224) uint8` | Codici tri-stato `0..6` (Sezione 4.1). |
| `soft_target` | `(6, 224, 224) float16` | Target continuo smoothstep `[35, 50] dBZ` con gaussiana normalizzata (`NaN` fuori validità). |
| `z_max_dbz` / `z_p90_dbz` | `(6, 224, 224) float16` | Massimo e 90° percentile validi nei `3×3` sub-pixel (`-32.0` per `undetect`). |
| `qi_mean` | `(6, 224, 224) float16` | `QIND` medio sui sub-pixel rilevati (`1.0` su `undetect` valido, `0.0` su invalidi). |
| `ord_1px` / `ord_3px` | `(6, 224, 224) uint8` | Classe ordinale `{0:<35, 1:35–40, 2:40–50, 3:>=50, 255:ignore}`. |

`view_geometry.npz` contiene per l'intero dominio north-up/west-left `(763, 1762)`: `lat`, `lon`, `dp_y_px_per_km`, `dp_x_px_per_km`, `cos_zenith`, `geom_4ch` (`(4, 763, 1762) float32`), `x_wl`, `y_nu`.

Esempio d'uso in PyTorch (`src/emma_gpm/opera_dataset.py`):

```python
from pathlib import Path
from emma_gpm.opera_dataset import OperaSeviriDataset

ds_root = Path(r"E:\Datasets\Deep_convection\processed\opera_seviri_dataset_v1_20261220")
train_ds = OperaSeviriDataset(
    manifest_path=ds_root / "manifests" / "train.csv",
    seviri_root=Path(r"E:\Datasets\MSG-SEVIRI"),
    dataset_root=ds_root,
    global_mean=SSL_GLOBAL_MEAN,  # OBBLIGATORIO: scalare unico del pretraining SSL
    global_std=SSL_GLOBAL_STD,    # OBBLIGATORIO: scalare unico del pretraining SSL
    qi_threshold=0.2,             # NB: >0.2 a runtime filtra qi_mean aggregato (emette warning)
)
sample = train_ds[0]
# sample["pixel_values"]:    (16, 7, 224, 224) float32 — input encoder VideoMAE
# sample["view_geometry"]:   (4, 224, 224) float32     — SOLO decoder (mai encoder)
# sample["valid_mask"]:      (16, 224, 224) bool       — validità radar piena (== ord_1px != 255)
# sample["soft_valid_mask"]: (16, 224, 224) bool       — subset dove soft_target è finito
# sample["soft_target"]:     (16, 224, 224) float32    — indice continuo smussato [0, 1]
# sample["soft_local"]:      (16, 224, 224) float32    — smoothstep locale su z_max_dbz [0, 1]
# sample["ord_1px"]:         (16, 224, 224) int64      — {0,1,2,3} o 255 (ignore_index)
# sample["ord_3px"]:         (16, 224, 224) int64      — {0,1,2,3} o 255 (ignore_index)
```

---

## 6. Istruzioni Operative Precise per il Training su Backbone Preaddestrato (`VideoMAE-Base SSL`)

Questa sezione raccoglie le istruzioni esecutive pronte per il training downstream su GPU, **lasciando invariato il pretraining SSL** e senza modificare i manifest SSL.

### 6.1 Matrice dei modelli e controlli obbligatori

| Sigla | Backbone | Decoder & Skip | Conditioning / Input extra | Scopo scientifico |
|---|---|---|---|---|
| **`C0`** | Nessuno (`NoBackbone-RawSub4x4`) | `SubPatch` locale su pixel grezzi 7 ch | `view_geometry` (ablazione con/senza) | Limite puramente locale ad alta risoluzione. |
| **`C1`** | `VideoMAE-Base Random` | `SubPatchFPN3D` (con/senza Skip) | `view_geometry` (solo decoder) | Isola il contributo dell'architettura rispetto al pretraining SSL. |
| **`Modello A0`** *(probing puro)* | **`VideoMAE-Base SSL`** *(Leonardo `10K`/`131K`)* | `SubPatchFPN3D` **senza** Skip locale raw 7 ch | `view_geometry` `(4, 224, 224)` (solo decoder) | Misura il valore **puro** delle feature del backbone SSL congelato. |
| **`Modello A1`** *(principale completo)* | **`VideoMAE-Base SSL`** *(Leonardo `10K`/`131K`)* | `SubPatchFPN3D` **+ Skip locale 7 ch** | `view_geometry` `(4, 224, 224)` (solo decoder) | Modello canonico puro IR/WV → OPERA ad alta risoluzione sub-patch. |
| **`Modello B`** *(opzionale)* | `VideoMAE-Base SSL` | `Modello A1` + *Late Fusion* | Campi continui RDT full-domain ($D$, `cooling_15m_k`, età/area) con **`Modality Dropout 30–50%`** | Verifica se il contesto termodinamico full-domain RDT aggiunge skill oltre il solo crop 224×224. |

### 6.2 Architettura di dettaglio del `Modello A`

1. **Encoder (`VideoMAE-Base SSL`, congelato in Stage 2A):**
   - `num_channels=7`, `num_frames=16`, `tubelet_size=2`, `patch_size=16`, `norm_pix_loss=False`;
   - ordine obbligatorio dei canali: `WV_062, WV_073, IR_087, IR_097, IR_108, IR_120, IR_134`;
   - orientamento: **north-up e west-left**, nessuna augmentation geometrica (vietati flip, rotazioni, channel shuffle, color jitter);
   - **normalizzazione invariante:** usare esclusivamente lo scalare unico `(SSL_GLOBAL_MEAN, SSL_GLOBAL_STD)` calcolato sul training split del pretraining SSL. **Vietate** normalizzazioni per canale, per clip, per frame o per patch.
2. **Decoder `SubPatchFPN3D` + ramo Skip locale 7 ch:**
   - feature multi-layer dai blocchi del backbone (es. layer `[3, 7, 11]` su 12 per Base) riallineate in griglia 3D `(T/2=8, H/16=14, W/16=14)` e upsamplate progressivamente via `SubPatchFPN3D` fino a `(16, 224, 224)`;
   - **ramo skip locale** (`Conv3d` leggera a 7 canali) che cattura bordi freddi e gradienti sub-patch `1–3 px` dell'input `pixel_values` senza passare dai token `16×16`;
   - **conditioning geometrico solo nel decoder:** proiettare `view_geometry` (`(B, 4, 224, 224)`, broadcastata lungo `T=16`) tramite un MLP/1×1-Conv leggero (`4 -> 32 -> C_fuse`) e concatenarlo (o applicare modulation FiLM `gamma, beta`) **all'interno del blocco di fusione finale del decoder**, prima delle teste di uscita. Non deve mai entrare nell'encoder VideoMAE.
3. **Tre teste di uscita OPERA (condividono la mappa fusa `(B, C_fuse, 16, 224, 224)`):**
   - **Testa 1 (`soft_logits`):** `(B, 1, 16, 224, 224)` → `sigmoid(soft_logits)` predice `soft_target` in `[0, 1]`.
   - **Testa 2 (`ord1_logits`, `ord3_logits`):** ciascuna `(B, 3, 16, 224, 224)` per le 3 soglie cumulative ordinali **`>= 35 dBZ`, `>= 40 dBZ`, `>= 50 dBZ`** (ricavate da `ord_1px >= {1, 2, 3}` e `ord_3px >= {1, 2, 3}` sui soli pixel `ord != 255`).
   - **Testa 3 (`z_norm_pred`, ausiliaria):** `(B, 1, 16, 224, 224)` che predice `clip(z_max_dbz, 0.0, 65.0) / 65.0`.

### 6.3 Funzione di Loss mascherata (frame radar sincroni reali)

Sia $M_{t,y,x} \in \{0, 1\}$ il tensore **`valid_mask`** (validità radar piena, allineata a `ord_1px != 255`, che vale `0` sui 10 frame SEVIRI privi di radar e su ogni pixel `nodata`, `low-QI`, `clutter`, `anomalous`, `border_undetect`), e sia $M^{\text{soft}}_{t,y,x} \in \{0, 1\}$ il tensore **`soft_valid_mask`** (sottoinsieme di $M$ dove `soft_target` smussato ha copertura gaussiana sufficiente). Le loss si calcolano **esclusivamente** sulle rispettive maschere valide:

1. **Testa 1 — Masked Soft-BCE + Soft-Dice** ($y = \text{soft\_target}$ su **$M^{\text{soft}}$**, oppure $y = \text{soft\_local}$ su **$M$** per mantenere il `100%` dei picchi $\ge 40\text{ dBZ}$; $p = \sigma(\text{soft\_logits})$):
   $$\mathcal{L}_{\text{soft}} = 0.5 \cdot \frac{\sum M^{\text{soft}} \cdot \text{BCE}(p, y)}{\max(\sum M^{\text{soft}}, 1)} + 0.5 \cdot \left(1 - \frac{2 \sum M^{\text{soft}} \cdot p \cdot y + \varepsilon}{\sum M^{\text{soft}} \cdot (p + y) + \varepsilon}\right), \quad \varepsilon = 1.0$$
2. **Testa 2 — Masked Focal-BCE ordinale** su **$M_s = (\text{ord}_s \neq 255)$** (quindi **senza** perdere i picchi privi di `soft_target`) alle soglie $k \in \{35, 40, 50\}\text{ dBZ}$ (con $\gamma = 2.0$ e `pos_weight` opzionale cappato a `10.0`):
   $$\mathcal{L}_{\text{ord},s} = \frac{1}{3} \sum_{k=1}^{3} \frac{\sum M_s \cdot (1 - p_{t,k})^{\gamma} \cdot \text{BCE}(p_{s,k}, y_{s,k})}{\max(\sum M_s, 1)}, \quad s \in \{\text{1px}, \text{3px}\}$$
   dove $y_{s,k} = \mathbb{I}(\text{ord}_s \ge k)$.
3. **Testa 3 — Masked Huber ausiliaria** ($\delta = 0.1$, su **$M$** = `valid_mask`):
   $$\mathcal{L}_{\text{reg}} = \frac{\sum M \cdot \text{Huber}_\delta(\hat{z}, z_{\text{norm}})}{\max(\sum M, 1)}$$
4. **Loss totale:**
   $$\mathcal{L}_{\text{tot}} = 1.0\,\mathcal{L}_{\text{soft}} + 0.6\,\mathcal{L}_{\text{ord,1px}} + 0.4\,\mathcal{L}_{\text{ord,3px}} + 0.25\,\mathcal{L}_{\text{reg}}$$

*(Nota: affiancare o confrontare `soft_target` su `soft_valid_mask` contro `soft_local` su `valid_mask` consente di misurare direttamente l'impatto della selezione del `47–59%` sui picchi intensi.)*

### 6.4 Ottimizzazione in due stadi e gestione checkpoint

| Parametro | **Stage 2A (Frozen Probing)** | **Stage 2B (Unfreeze `last4` → `full`)** |
|---|---|---|
| Backbone `VideoMAE-Base SSL` | **Congelato** (`requires_grad=False`, `eval()` BN/LN) | `last4` blocchi (poi `full` se validation migliora) |
| Ottimizzatore | `AdamW(betas=(0.9, 0.999), weight_decay=0.05)` | `AdamW(betas=(0.9, 0.999), weight_decay=0.05)` |
| Learning rate | `lr_decoder = 3e-4` (`1e-3` test rapido su `C0`) | **`lr_backbone = 1e-5`** (layer decay `0.75–0.85`), **`lr_decoder = 1e-4`** |
| Scheduler | Warmup lineare `5%` → Cosine decay fino a `1e-6` | Warmup lineare `5%` → Cosine decay fino a `1e-6` |
| Precisione & Stabilità | `bf16` (AMP autocast), `grad_clip_norm = 1.0` | `bf16`, `drop_path = 0.1`, `grad_clip_norm = 1.0` |
| Batch size effettivo | `8–16` (con *gradient accumulation* se VRAM < 24 GB) | `8–16` (con *gradient checkpointing* se necessario) |
| Epoche / Early stop | `15–25` epoche; early stop su **`0.5·AP@40dBZ + 0.5·FSS(25km)`** | `10–20` epoche; early stop sulla stessa metrica val |

**Requisiti di riproducibilità e integrità (da `AGENTS.md`):**
- checkpoint atomici (scrittura `.tmp` + rename) salvando modello, optimizer, scheduler e stati RNG (`torch`, `numpy`, `random`, CUDA);
- logging strutturato di loss per testa, throughput (`clip/s`), VRAM, `seed`, commit Git, hash del manifest e percorso exact del checkpoint SSL;
- **mai** mescolare `test.csv` nella selezione iperparametri o soglie di calibrazione.

### 6.5 Ablazioni obbligatorie e criteri Go / No-Go

Prima di trarre conclusioni scientifiche (o scalare sul 2024 a 5 minuti):

1. **Ablazioni temporali obbligatorie** (sullo stesso validation/test senza ri-addestrare o ri-addestrando `Modello A`):
   - **Ordine temporale mescolato (*shuffled*):** verifica che la rete sfrutti la sequenza causale di crescita e il *lead–lag* `+15 min`;
   - **Single-frame ripetuto (`16×` frame `t`):** isola il guadagno puro della dinamica a 5 minuti rispetto alla sola radiometria statica.
2. **Ablazioni dati e geometria:**
   - `QI > 0.2` vs `QI > 0.5` (`qi_threshold=0.5` in `OperaSeviriDataset`);
   - con vs senza `view_geometry` nel decoder (quantifica il guadagno sulla parallasse);
   - target `soft` + ordinale vs vecchia Maschera D binaria `50/40`.
3. **Metriche di decisione (valutate sempre mascherate su `valid_mask == True` per ordinali/`z_max` e su `soft_valid_mask == True` per `soft_target`):**
   - **`PR-AUC (AP)`** tie-grouped e **`AUROC`** per `Z >= 35`, `>= 40` e `>= 50 dBZ`, riportati **sia globali sia condizionati dentro le nubi fredde (`IR_108 < 235 K`)**;
   - **`FSS`** alle scale `5, 15, 25, 45 km`;
   - **`CSI`** al miglior F1 di validation e **`Brier Skill Score`** (calibrazione probabilistica sulle teste ordinali, non su `soft_target` che è un indice continuo);
   - metriche aggregate **sia per pixel sia mediate per giornata/evento** (per non far dominare 2–4 giornate sinottiche estese), con breakdown per regime (`convective_positive`, `hard_negative`, `stratiform_moderate`, `clear_low`, valutando i falsi allarmi pixel-wise su `ord_1px == 0`), per anno (`2022` vs `2023`) e per area geografica (extra-Alpi vs Alpi).
4. **Criteri di successo (Go / No-Go):**
   - **Go al fine-tuning / scalatura 2024:** `Modello A0` / `A1` battono nettamente la baseline zero-shot (`BTD AP@40 = 0.0515` tie-grouped), `C0` (`NoBackbone-RawSub4x4`) e `C1` (`Random`), mostrano un calo misurabile in ablazione *single-frame*/*shuffled*, e riducono i falsi positivi sui pixel `ord_1px == 0` dentro le nubi fredde (`IR_108 < 235 K`).
   - **Step successivo naturale (Dataset v2):** una volta superato il Gate 2 su Dataset v1 (800/180/180, cadenza radar 15 min), espandere la pipeline al catalogo esteso **2022–2024** sfruttando la cadenza OPERA a **5 minuti dal 2024** per supervisione densa su tutti i 16 frame.

### 6.6 Estensione Operativa Nowcasting (`t0 + 15 min`, Task 2)

Il probing sincrono sui 6 istanti interni `[0, 3, 6, 9, 12, 15]` (**Task 1**) verifica quanto l'osservazione radar istantanea sia decodificabile dalla sequenza SEVIRI. Il **nowcasting operativo al primo composito futuro (`end_time + 15 min`, Task 2)** è un problema distinto: l'input termina a `t0 = end_time` e il modello deve prevedere sia la persistenza sia la comparsa/decadimento di celle nella scansione successiva (dove una parte dello spostamento è dovuta al moto reale — ~18 km in 15 min a 20 m/s — che il modello **deve** prevedere).

- **Disponibilità verificata dei file futuri H5 sui 1.160 clip v1:** `1.160 / 1.160` (`100%`) presenti su `E:\Datasets\Deep_convection\raw\opera\` (`343` compositi distinti `2.200×1.900`, di cui **`54` alle `00:00` UTC del giorno successivo**: `34` train, `4` val, `6` test 2022, `10` test 2023).
- **Finestra di acquisizione ODYSSEY:** va da `−10` a `+5 min` rispetto al tempo nominale, quindi il target `end_time + 15 min` copre effettivamente **`[t0 + 5, t0 + 20 min]`**.
- **Controllo *anti-stuck* offline:** in `build_clip_opera_targets` la guardia `seq_stuck` si attiva solo con `n_t >= 4` frame. Se il target futuro venisse estratto come singolo file H5 isolato, si manterrebbe la mappa climatologica *train-only* ma si perderebbe il controllo temporale *anti-stuck*; conviene quindi passare una breve coda radar storica terminante al target **solo in fase di costruzione label offline** (mai come input del modello).
