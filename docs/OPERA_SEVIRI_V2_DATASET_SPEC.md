# OPERA–SEVIRI v2 · Specifica del Dataset Continuo e Considerazioni per il Training

**22 dicembre 2026 · Documento unificato di riferimento per il passaggio al Dataset v2**

- **Sintesi e consolidamento dei documenti precedenti:**
  - [Strategia generale e Dataset v1 (`OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY.md`)](OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY.md)
  - [Analisi della copertura e aggregazione v1 (`OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY_analisi.md`)](OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY_analisi.md)
  - [Guida base al campo continuo (`OPERA_SEVIRI_CONTINUOUS_TRAINING.md`)](OPERA_SEVIRI_CONTINUOUS_TRAINING.md)
  - [Variante migliorata v1 (`OPERA_SEVIRI_CONTINUOUS_TRAINING_improved.md`)](OPERA_SEVIRI_CONTINUOUS_TRAINING_improved.md)
  - [Studio quantitativo del `QI = 0` e dei vuoti (`OPERA_SEVIRI_studio_QI_0.md`)](OPERA_SEVIRI_studio_QI_0.md)
- **Galleria unificata di verifica visiva (4 pannelli, `Integrale · Improved · Nucleo 50`):** [gallery_unified/index.html](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery_unified/index.html)
- **Riferimenti codice correnti:** [opera_dataset.py](../src/emma_gpm/opera_dataset.py), [build_opera_seviri_dataset.py](../scripts/build_opera_seviri_dataset.py), [seviri_clips.py](../src/emma_gpm/seviri_clips.py)

---

## Scopo e confini di questo documento

Questo documento consolida in un unico testo:

1. **Parte I — Specifica del Dataset v2 (Sezioni 1–5):** definisce in modo esplicito e vincolante le invarianti dei dati, la semantica degli stati radar, la gestione disaccoppiata di `QI > 0.05` (supporto **`A`**) e `QI == 0` numerico (supporto **`B`**), i metadati di confidenza separati per statistica e lo schema dei file salvati. L'obiettivo è produrre un dataset **completo e privo di assunzioni irreversibili**, così che qualsiasi ipotesi di training o di ponderazione possa essere testata *a posteriori* senza rigenerare il dataset.
2. **Parte II — Considerazioni per il Training e la Valutazione (Sezioni 6–9):** raccoglie **analisi, trade-off, rischi statistici e opzioni da valutare** sull'ambiente GPU di training. **Non impone specifiche di training rigide**, lasciando all'agente o al ricercatore sulla macchina di training la libertà di integrarle o superarle alla luce dell'architettura, dei run già eseguiti e delle metriche empiriche.

---

## Quadro empirico che motiva il Dataset v2

Le analisi quantitative condotte sul Dataset v1 e sulle gallerie hanno dimostrato cinque fatti chiave:

1. **Fallimento della maschera binaria `Nucleo 50` (`Mask D`, `QI > 0.5`, isteresi `50/40 dBZ`):** su 16–20 sistemi convettivi europei, cancella il **91,6%–92,8%** dei nuclei reali `≥ 40 dBZ` (`15.133 px` residui contro `179.095 px` nel campo continuo `QI > 0.05`), riducendo squall line e MCS a micro-isole frammentate e trattando come negativi (`0`) i nuclei convettivi da `40–49 dBZ`.
2. **Insufficienza di `QI > 0.20` e di `soft_target` con `min_coverage = 0.75`:** `OPERA DBZH` è già il **massimo della colonna verticale (`MaxZ`)**, mentre `QIND` penalizza la quota del fascio dal suolo (calibrata per la pioggia a terra). Su tutte le 360 clip `Validation + Test` a `t₀ + 15 min`, abbassare il taglio da `QI > 0.20` a `QI > 0.05` quasi raddoppia i nuclei `≥ 40 dBZ` (`63.583` vs `33.441`), raddoppia l'area precipitante `Z > 0` (`1,02M` vs `0,46M`), triplica gli inneschi osservabili (`34` vs `11`) e dimezza i falsi decadimenti ad anello (`22` vs `42`).
3. **Origine reale dei vuoti residui a `QI > 0.05` (studio su 34 clip / 238 viste radar, `10.157.868` pixel-frame attivi):**
   - `36,94%` (`342.286`) dei vuoti è mancanza reale di misura (`nodata` / nodi radar nazionali assenti, es. `robuc`/`rocra`), non recuperabile da alcun filtro o loss;
   - **`61,35%` (`568.488`)** è dovuto a echi con **`QIND` numericamente uguale a `0`** (che nel codice v1 venivano scartati dalla disuguaglianza stretta `qi > qi_min` in [opera_dataset.py](../src/emma_gpm/opera_dataset.py#L193-L194)); ammetterli porta la copertura dell'area attiva dal **90,88%** al **96,47%** e recupera strutture fisicamente coerenti come il ramo meridionale del bow echo del 18 agosto 2022 (`diag_001`, dove tutti i `40.617` sottopixel scartati avevano `QIND == 0.0`);
   - solo `1,72%` (`15.918`) è dovuto a clutter/altre esclusioni.
4. **Cautela necessaria sul `QI == 0`:** il recupero riguarda soprattutto il campo debole-moderato (`26,37%` di tutti gli echi rilevati ha `QI == 0`, ma solo il `4,60%` dei centri `40–75 dBZ`; sulle `568.488` nuove impronte `R = B \ A`, solo il **`2,05%`**, pari a `11.668` impronte, raggiunge `≥ 40 dBZ`). Inoltre, nel **`58,3%`** delle nuove impronte (`331.256`) tutti i campioni utilizzabili hanno `QI == 0`, e ammettere `QI == 0` ovunque modifica anche **`142.816` massimi già validi in `A`** (`933` passaggi sopra `40 dBZ`).
5. **Asimmetria di confidenza fra massimo e media:** in un'impronta `3×3` con 8 campioni da `20 dBZ` (`QI = 1,0`) e 1 campione da `55 dBZ` (`QI = 0,0`), il `QI` medio è `0,889`, ma il massimo `55 dBZ` dipende interamente dall'unico campione a `QI = 0`. Inoltre, in v1 [opera_dataset.py](../src/emma_gpm/opera_dataset.py#L786) memorizzava `0` nelle celle invalide, rendendo indistinguibili `QI == 0` numerico, assenza di copertura e `undetect`.

---

# PARTE I · Specifica del Dataset v2

## 1. Invarianti SEVIRI, dominio e separazione degli split

Tutte le invarianti canoniche del progetto (`AGENTS.md`) restano vincolanti e immodificabili:

- **Input satellitare SEVIRI:** forma `(T, C, H, W) = (16, 7, 224, 224)`, cadenza **5 minuti** (`75` minuti da `t₀ − 75 min` a `t₀`), tempo strettamente crescente, nessun frame mancante/interpolato/ripetuto.
- **Ordine canali obbligatorio:** `WV_062`, `WV_073`, `IR_087`, `IR_097`, `IR_108`, `IR_120`, `IR_134`.
- **Orientamento:** sempre **north-up** e **west-left**, dedotto esplicitamente dalle coordinate native Zarr (mai flip ciechi).
- **Normalizzazione:** i dati SEVIRI grezzi restano in **Kelvin**; la normalizzazione avviene a runtime usando esclusivamente la coppia scalare globale `(global_mean_k, global_std_k)` del pretraining SSL. Vietate normalizzazioni per canale, clip, frame o patch; vietate augmentazioni geometriche (flip/rotazioni) o spettrali.
- **Separazione rigorosa tra input e target (zero circolarità):** **nessun canale SEVIRI (`IR_108`, BTD, ecc.) può essere usato per filtrare, accettare o pesare gli echi radar** nella costruzione del dataset. SEVIRI può essere usato solo per ispezione visiva offline e diagnostica, mai come criterio di ammissione delle etichette.
- **Separazione tra pretraining e probing:** nessuna informazione radar o RDT entra nei manifest del pretraining VideoMAE.
- **Split temporali anti-leakage:** separazione per blocchi temporali/anni (`Train` vs `Validation` vs `Test`) senza sovrapposizione di giornate; la mappa climatologica di clutter (`clutter_map_train_only.npz`) deve essere stimata **esclusivamente sul solo split di training**.

---

## 2. Finestra temporale radar unificata (7 istanti)

Ogni clip v2 deve coprire in un unico record **7 compositi OPERA ODYSSEY** a passo 15 minuti:

```text
Indici k = 0, 1, 2, 3, 4, 5, 6
Tempi    = [t₀−75m, t₀−60m, t₀−45m, t₀−30m, t₀−15m, t₀, t₀+15m]
            |<---------- 6 istanti sincroni --------->|  |<- target futuro (+15 min)
```

- **Verifica di integrità:** una clip è ammessa solo se tutti e 7 i file H5 `DBZH_QIND` sono presenti e leggibili (i 16 frame SEVIRI coprono `[t₀−75m .. t₀]`; il 7° file radar a `t₀ + 15 min`, con acquisizioni nominali ODYSSEY in `[t₀ + 5, t₀ + 20 min]`, non entra mai in input al modello).
- **Controllo *anti-stuck* offline:** eseguito su tutti i `7` istanti (`n_t = 7 ≥ 4`) sulla griglia nativa a 2 km prima della proiezione su SEVIRI, garantendo che il frame futuro `t₀ + 15 min` benefici esattamente dello stesso controllo contro radar bloccati dei frame sincroni.
- **Vantaggio operativo:** l'indice `k = 5` (`-2`) fornisce il target sincrono a **`t₀`** e l'indice `k = 6` (`-1`) fornisce il target futuro a **`t₀ + 15 min`**, rendendo immediata la diagnostica o la supervisione congiunta sui due orizzonti senza ricaricare file H5 a runtime.

---

## 3. Classificazione nativa OPERA a 2 km (8 stati espliciti)

Prima dell'aggregazione sull'impronta SEVIRI `3×3`, ogni pixel nativo OPERA (2 km LAEA) deve essere classificato in **8 stati disgiunti (`uint8`)** con precedenza esplicita, eliminando l'ambiguità della disuguaglianza `qi > qi_min` di v1:

| Codice | Nome stato | Condizione nativa (in ordine di precedenza) | Incluso in `A` (`QI > 0.05`) | Incluso in `B` (`A ∪ QI=0`) |
|---:|---|---|:---:|:---:|
| `0` | `NODATA` | `DBZH` mancante (`-9999000`) o non finito o fuori griglia | No | No |
| `1` | `UNDETECT_VALID` | `DBZH == undetect (-8888000)`, non sul bordo cieco, non clutter | **Sì** (`0 dBZ`) | **Sì** (`0 dBZ`) |
| `2` | `DETECTED_QI_POS` | Eco fisico `[-32, 75] dBZ`, non clutter/stuck, `qi_valid` e **`QI > 0.05`** | **Sì** | **Sì** |
| `3` | `DETECTED_QI_ZERO` | Eco fisico `[-32, 75] dBZ`, non clutter/stuck, `qi_valid` e **`QI == 0.0`** *(o `0 ≤ QI ≤ 0.05` numerico valido)* | No | **Sì** |
| `4` | `CLUTTER_MASKED` | Pixel marcato in `clutter_map_train_only.npz` o dal filtro *anti-stuck* (salvo `NODATA`) | No | No |
| `5` | `ANOMALOUS_MASKED` | Eco rilevato fuori range fisico (`< −32` o `> 75 dBZ`) o non finito | No | No |
| `6` | `BORDER_UNDETECT_MASKED` | `undetect` adiacente a bordo cieco `nodata` (filtro locale v1) | No | No |
| `7` | `DETECTED_QI_INVALID` | Eco fisico `[-32, 75] dBZ`, ma **`QIND` assente, `nodata`, `undetect` o fuori `[0, 1]`** | No | No |

> [!IMPORTANT]
> **Regole vincolanti sulla precedenza:**
> 1. `CLUTTER_MASKED`, `ANOMALOUS_MASKED` e controllo *anti-stuck* hanno sempre precedenza su `DETECTED_QI_POS` e `DETECTED_QI_ZERO`: nessun pixel di clutter statico o bloccato entra mai né in `A` né in `B`.
> 2. `DETECTED_QI_ZERO` (codice `3`, qualità numericamente definita e pari a `0` o `≤ 0.05`) rimane **rigorosamente separato** da `DETECTED_QI_INVALID` (codice `7`, qualità mancante/invalida), che resta escluso anche in `B`.

---

## 4. Aggregazione su griglia SEVIRI `224×224` (doppia vista `A` e `B` + confidenza per statistica)

Per ogni pixel SEVIRI `(y, x)` si campiona la griglia `3×3` di sottopixel OPERA (`K = 9`, tramite `precompute_crop_opera_subgrid(..., subgrid=3, halo_px=20)`). Non si applica **alcuno smoothing gaussiano** sui campi continui primari (`z_max`, `z_mean`).

### 4.1 Due supporti puliti calcolati in parallelo nello stesso record

- **Supporto di riferimento `A` (alta affidabilità di base):**
  - sottopixel ammessi: `inside & ((status == 1) | (status == 2))`;
  - cella valida `valid_mask_A`: almeno `5` sottopixel su `9` (`valid_frac_A ≥ 0.5`).
- **Supporto esteso `B` (continuità con `QI == 0` numerico):**
  - sottopixel ammessi: `inside & ((status == 1) | (status == 2) | (status == 3))`;
  - cella valida `valid_mask_B`: almeno `5` sottopixel su `9` (`valid_frac_B ≥ 0.5`).
- **Insieme di recupero disgiunto `R`:** `R = valid_mask_B & (~valid_mask_A)` (derivabile direttamente senza duplicare maschere).
- **Controllo di sensibilità ad alta qualità:** opzionalmente si salva `valid_mask_qi020` (stessa logica di `A` con `QI > 0.20`) per consentire verifiche di sensibilità coerenti senza rileggere gli H5.

### 4.2 Statistiche fisiche continue (valori in dBZ mai alterati dal `QI`)

Per **entrambi** i supporti `S ∈ {A, B}`:
- **`z_max_dbz_{S}`** (`float16`, unità `dBZ`, `NaN` fuori `valid_mask_{S}`): massimo sui sottopixel ammessi in `S`, con convenzione `-32.0 dBZ` per `UNDETECT_VALID` (così che al clipping `[0, 65] dBZ` il fondo osservato valga esattamente `0.0 dBZ`). Preserva i picchi dei nuclei convettivi.
- **`z_mean_dbz_{S}`** (`float16`, unità `dBZ`, `NaN` fuori `valid_mask_{S}`): media sui sottopixel ammessi in `S` del campo positivo `clip(DBZH, 0, 75)` per i `detected` e `0.0` per gli `UNDETECT_VALID`. Misura l'energia/estensione sull'intera impronta SEVIRI (~9–15 km²), distinguendo uno speckle isolato da 2 km da un nucleo esteso `3×3`.
- **Nessuna moltiplicazione preventiva `DBZH × QI`:** il valore fisico in dBZ e l'indice di confidenza devono rimanere sempre array separati.

### 4.3 Metadati di confidenza separati per statistica (fix dell'asimmetria v1)

Per risolvere sia l'ambiguità del valore `0` su celle invalide sia l'asimmetria tra massimo e media (Sezione 3 di [OPERA_SEVIRI_studio_QI_0.md](OPERA_SEVIRI_studio_QI_0.md)):

| Array (forma `(7, 224, 224)`) | Tipo | Semantica esatta |
|---|---|---|
| `qi_at_max_A`, `qi_at_max_B` | `float16` | `QIND` del **sottopixel che realizza `z_max_dbz`** (se più sottopixel pareggiano il massimo, si prende il `QIND` massimo fra essi). Vale **`1.0`** su cella valida puramente `undetect`; vale **`NaN`** fuori `valid_mask`. |
| `qi_mean_det_A`, `qi_mean_det_B` | `float16` | Media di `QIND` sui **soli sottopixel `detected`** ammessi nel supporto. Vale **`NaN`** sia sulle celle invalide sia sulle celle puramente `undetect` (nessuna confusione con `QI == 0` numerico!). |
| `frac_qi_zero_B` | `float16` | Frazione `[0, 1]` dei sottopixel validi in `B` provenienti dallo stato `DETECTED_QI_ZERO` (`NaN` fuori `valid_mask_B`). Consente di isolare al volo le celle `only_zero` (`frac_qi_zero_B == 1.0`) o di costruire pesi `c_i` per `z_mean_B`. |
| `has_qi_pos_det_B` | `bool` | `True` se l'impronta `3×3` contiene almeno un sottopixel `DETECTED_QI_POS` (`QI > 0.05`). Distingue un recupero `R` confermato da un vicino affidabile da un recupero isolato. |
| `valid_frac_A`, `valid_frac_B` | `float16` | Frazione `[0, 1]` di sottopixel validi su `9`. |
| `is_pure_undetect_A`, `is_pure_undetect_B` | `bool` | `True` se tutti i sottopixel validi nell'impronta sono `UNDETECT_VALID` (nessun eco rilevato). |

---

## 5. Schema dei file del Dataset v2, campionamento e controlli di qualità

### 5.1 Contenuto di ciascun file `targets/<clip_id>.npz`

Tutti gli array hanno asse temporale `T_rad = 7` (`[t₀−75m .. t₀, t₀+15m]`) e spaziale `(224, 224)` in orientamento north-up / west-left:

- **Supporto di riferimento `A` (`QI > 0.05`):** `valid_mask_A` (`bool`), `z_max_dbz_A` (`float16`), `z_mean_dbz_A` (`float16`), `qi_at_max_A` (`float16`), `qi_mean_det_A` (`float16`), `valid_frac_A` (`float16`), `is_pure_undetect_A` (`bool`).
- **Supporto esteso `B` (`A ∪ QI == 0` numerico):** `valid_mask_B` (`bool`), `z_max_dbz_B` (`float16`), `z_mean_dbz_B` (`float16`), `qi_at_max_B` (`float16`), `qi_mean_det_B` (`float16`), `frac_qi_zero_B` (`float16`), `has_qi_pos_det_B` (`bool`), `valid_frac_B` (`float16`), `is_pure_undetect_B` (`bool`).
- **Controlli / diagnostica leggeri:** `valid_mask_qi020` (`bool`, per verifica di sensibilità a `QI > 0.20`), `status_center_2km` (`uint8`, codice `0..7` del sottopixel centrale `3×3` per diagnostica rapida).
- **Deprecati / esclusi dallo schema v2:** `soft_target` con `min_coverage = 0.75` e maschere binarie `Nucleo 50` (`legacy_mask_d`) **non** sono più target di training (`Nucleo 50` resta generabile on-the-fly solo negli script di confronto/figure).

### 5.2 Campionamento dei crop, copertura e file globali

- **File globali invariati nella struttura:** `protocol.json` (con versione `"dataset_version": "v2"`, soglie e hash del commit), `clutter_map_train_only.npz`, `view_geometry.npz` (`x_wl`, `y_nu`, `geom_4ch = [dp_y, dp_x, lat_norm, cos_zenith]`), `manifests/{train,validation,test}.csv`.
- **Copertura storica vs copertura istantanea:** mantenere il criterio `n_obs ≥ 20` (e copertura attiva del crop `≥ 60%`) per non escludere sistematicamente le regioni europee con radar intermittenti (un taglio al `95%` di presenza storica ridurrebbe i `nodata` istantanei dal `3,36%` allo `0,27%`, ma introdurrebbe bias geografico). Registrare però nei manifest le colonne di copertura istantanea reale sia su `A` sia su `B` a `t₀` e `t₀ + 15 min` (`valid_frac_A_t0`, `valid_frac_A_fut`, `valid_frac_B_fut`, `pos40_A_fut`, `pos40_B_fut`, `n_recovered_R_fut`).
- **Stratificazione dei regimi nei manifest:** preservare il bilanciamento tra `convective_positive`, `stratiform_moderate`, `hard_negative` (nubi alte/incudini fredde senza convezione intensa) e `clear_low`, calcolando le statistiche di regime sul supporto pulito **`A`** (in modo che la composizione dei manifest non dipenda da echi `QI == 0`).
- **Verifica automatica minima prima di congelare il Dataset v2:**
  1. zero clip con `valid_mask_A[-1].sum() == 0` o `NaN` dentro `valid_mask_A` / `valid_mask_B`;
  2. `valid_mask_A` è sempre sottoinsieme esatto di `valid_mask_B` (`(~valid_mask_B & valid_mask_A).sum() == 0`), e `valid_mask_qi020 ⊆ valid_mask_A`;
  3. su tutte le celle `is_pure_undetect_S == True`: `z_max_dbz_S == -32.0`, `z_mean_dbz_S == 0.0`, `qi_at_max_S == 1.0`, `np.isnan(qi_mean_det_S) == True`;
  4. nessun `CLUTTER_MASKED`, `ANOMALOUS_MASKED` o `DETECTED_QI_INVALID` entra mai in `A` o in `B`;
  5. audit quantitativo su `Validation + Test` che riporta la quota di `R = B \ A`, la frazione `only_zero`, il numero di massimi mutati in `A` e le transizioni (`innesco / persistenza / decadimento / quiete`).

---

# PARTE II · Considerazioni per il Training e la Valutazione *(da analizzare e valutare sulla macchina di training)*

> [!NOTE]
> Le sezioni seguenti **non sono una ricetta chiusa o obbligatoria**: rappresentano l'insieme dei rischi statistici, delle opzioni architetturali e delle domande sperimentali emerse dall'analisi dei dati v1/v2. L'agente o il team sulla macchina GPU può adattarle, semplificarle o integrarle con le scelte di probing già maturate sull'ambiente di training.

---

## 6. Utilizzo del supporto `A` rispetto al recupero `R = B \ A`

Lo schema v2 espone sia `A` sia `B`, consentendo tre strategie distinte da confrontare senza toccare i dati:

1. **Baseline pulita (`solo A`, equivalente a `λ = 0`):** supervisione esclusivamente su `valid_mask_A` (`QI > 0.05`). Evita di introdurre osservazioni prive di riscontro locale (`58,3%` di `R` è `only_zero`) e non altera i `142.816` massimi già validi in `A`.
2. **Supervisione debole disaccoppiata (`A + λ · R`):** mantiene invariati tutti i target `y^A` sulle posizioni di `A` e aggiunge con peso ridotto `λ` (es. `λ = 0,1` senza amplificazione d'intensità) le sole impronte `R = B \ A`:
   $$\mathcal{L} = \frac{\sum_{i \in A} w_i\,\ell(\hat{y}_i, y_i^A) + \sum_{i \in R} \lambda\,c_i\,\ell(\hat{y}_i, y_i^B)}{\sum_{i \in A} w_i + \sum_{i \in R} \lambda\,c_i}$$
   - **Pro:** isola l'effetto reale delle nuove impronte senza cambiare simultaneamente le etichette di `A`; `c_i ∈ [0, 1]` può essere costante (`1`) oppure modulato tramite `has_qi_pos_det_B` / `frac_qi_zero_B`.
   - **Contro:** introduce una discontinuità di definizione al bordo tra `A` e `R` (quindi è ideale come esperimento diagnostico per decidere se `R` porta vero segnale predittivo).
3. **Supporto unificato `B` con pesi differenziati per statistica:** usa `z_max_dbz_B` pesato con `qi_at_max_B` e `z_mean_dbz_B` pesato con `(qi_mean_det_B, frac_qi_zero_B)`. Ha senso promuoverlo a default solo se la variante `A + λ · R` dimostra un beneficio ripetibile sul supporto comune `A`.

---

## 7. Considerazioni critiche sulla ponderazione della loss

### 7.1 Peso di qualità `w_qi` (funzione del solo sensore)
- Pesare in funzione di `QIND` è **statisticamente imparziale** rispetto a $\mathbb{E}[Z \mid X]$, purché gli `undetect` validi mantengano peso pieno (`1,0`) e la confidenza sia coerente con la statistica (`qi_at_max` per il massimo, `qi_mean_det` / `frac_qi_zero` per la media).
- Attenzione al valore minimo di `w_qi` quando `QI == 0`: un pavimento alto (es. `0,5`) combinato con un peso d'intensità alto (`5×`) produce un peso effettivo di `2,5×` su un'eco a `QI == 0`, più del doppio di un fondo pulito (`1,0×`) — scelta da evitare.

### 7.2 Peso di intensità `w_int(Z)` (funzione del valore target) — Rischi da valutare
Moltiplicare una loss di regressione (L1/L2/Huber) per un peso crescente con $Z$ (es. fino a `5×`) **cambia il predittore ottimo di Bayes** (da $\mathbb{E}[Z \mid X]$ verso $\mathbb{E}[w(Z)Z \mid X] / \mathbb{E}[w(Z) \mid X]$):
- **Beneficio atteso:** contrasta la sfocatura (*regression-to-the-mean*) dovuta all'incertezza intrinseca SEVIRI → radar e può alzare `CSI/FSS` alle soglie alte (`40–50 dBZ`).
- **Tre rischi concreti:**
  1. **Bias positivo sistematico** (*frequency bias $> 1$*, sovrastima delle aree precipitanti su incudini fredde incerte);
  2. **Amplificazione degli outlier/clutter residui**, ancora più rischiosa se si includono echi a `QI == 0`;
  3. **Allargamento dei nuclei sotto parallasse (`2–3 px`)**, perché l'asimmetria di costo spinge il decoder a coprire un'area più ampia del core reale.
- **Indicazione operativa da valutare:** considerare **`w_int = 1` come baseline di riferimento calibrata** e trattare un'eventuale ponderazione d'intensità blanda (es. massimo `2×`) solo come **ablation controllata**, verificando sempre se l'eventuale aumento di `FSS@40/50` sia genuino o un artefatto di *overforecasting* (frequency bias).

### 7.3 Alternative calibrate (Proper Scoring Rules e loss multi-scala)
In alternativa alla regressione pesata per $Z$, vale la pena valutare due formulazioni matematicamente imparziali sullo stesso tensore di feature del decoder leggero:
- **Opzione 1 — Testa duale calibrata (Regressione imparziale + Exceedance):**
  - *Testa continua:* `(z_max, z_mean)` in `[0, 65] dBZ` con `HuberLoss` (`w_int = 1`, solo `w_qi`);
  - *Testa probabilistica:* probabilità cumulative di superamento `P(Z ≥ 15), P(Z ≥ 30), P(Z ≥ 40), P(Z ≥ 50)` allenate con `BCE` non pesata (Proper Scoring Rule). Gestisce l'incertezza SEVIRI → radar in modo naturale (predice es. `P(Z ≥ 40) = 0,35` invece di un valore medio sfocato `18 dBZ` o di un falso picco `38 dBZ`).
- **Opzione 2 — Formulazione distributiva su bin dBZ con CRPS:**
  - Un'unica testa leggera predice una distribuzione discreta su ~12–16 bin di riflettività (`0, 5, 10, ..., 60+ dBZ`) allenata con **CRPS** (Proper Scoring Rule continua), da cui derivano in modo coerente sia valore atteso sia probabilità di superamento e quantili (`q50`, `q90`).
- **Termine multi-scala contro la parallasse:** affiancare alla loss pixel-per-pixel una loss analoga dopo `AvgPool2d(2)` e `AvgPool2d(4)` (~6–12 km) riduce il *double penalty* dovuto a `2–3 px` di parallasse senza distorcere la calibrazione d'intensità.

---

## 8. Considerazioni su orizzonti, decoder e geometria di vista

- **Backbone congelato (`AGENTS.md`):** nel probing scientifico principale l'encoder `VideoMAE-Small` resta congelato con la normalizzazione globale SSL, senza skip dai pixel grezzi SEVIRI (`Modello A0`).
- **Doppio orizzonte `[t₀, t₀ + 15 min]`:** predire congiuntamente `t₀` e `t₀ + 15 min` dallo stesso decoder permette di separare in validazione la **capacità di decodifica radiometrica istantanea** (`t₀`) dalla **capacità predittiva di moto, innesco e decadimento** (`+15 min`).
- **Geometria di vista (`geom_4ch`: `dp_y, dp_x, lat_norm, cos_zenith`):** da mantenere **fuori dall'encoder SSL**; valutare come ablation controllata (`A0_pure` vs `A0_geom`) l'iniezione di `geom_4ch` nella sola testa finale del decoder per separare lo spostamento deterministico da parallasse (`2,6–3,3 px` a 12 km) dal moto fisico delle celle.
- **Inizializzazione upsampling:** se si usano blocchi `Conv3d + PixelShuffle` (es. `SubPatchFPN3D`), valutare l'inizializzazione **ICNR** per prevenire artefatti a scacchiera `2×2` nelle prime epoche.

---

## 9. Criteri di valutazione suggeriti (per confrontare in modo equo qualsiasi variante)

Qualunque scelta di loss, testa o supporto venga adottata sulla macchina di training, la valutazione dovrebbe rispettare quattro discipline:

1. **Supporto comune di confronto:** valutare **tutti** i modelli sullo stesso supporto pulito **`A`** a `t₀ + 15 min` (e ripetere la verifica di sensibilità su `valid_mask_qi020`). Eventuali metriche su `R = B \ A` vanno interpretate solo come accordo con misure incerte, non come prova di maggiore accuratezza senza riscontri esterni indipendenti (es. fulminazioni o radar locali).
2. **Metriche disaggregate (non un solo numero globale):**
   - errore in dBZ (`MAE` / `RMSE`) scomposto per fascia di intensità (`0`, `5–20`, `20–35`, `35–40`, `≥ 40 dBZ`);
   - localizzazione e discriminazione dei nuclei convettivi: **`AP@40`**, **`AP@50`**, **`FSS`** multi-scala (`3, 9, 15, 24 km`);
   - calibrazione e overforecasting: **Frequency Bias** a `20 / 35 / 40 / 50 dBZ` e, per uscite probabilistiche, **Brier Skill Score** e **Reliability Diagram**;
   - **sentinella anti-clutter:** frequenza di falsi nuclei persistenti alle stesse coordinate geografiche su giornate diverse (fondamentale per rilevare se `QI == 0` o `w_int` hanno fatto apprendere artefatti fissi);
   - stratificazione per giornata e per regione (Alpi/orografia vs pianure extra-alpine vs mare/zone di confine).
3. **Baseline di controllo obbligatorie (`AGENTS.md`):**
   - encoder `VideoMAE` preaddestrato congelato vs **encoder casuale congelato** vs **encoder RGB adattato**;
   - baseline di persistenza/avvezione dove applicabile e ablazioni temporali (ordine frame) e spettrali (sottoinsiemi di canali) per dimostrare che il guadagno deriva effettivamente dalla rappresentazione spazio-temporale multispettrale appresa in pretraining.
4. **Criterio di promozione di `QI == 0` (`A + λ·R` o `B`):** adottare la supervisione estesa solo se produce un miglioramento ripetibile sul supporto comune `A` (in particolare su `AP@40/50` e `FSS` senza degradare il Frequency Bias né aumentare falsi nuclei stazionari); in caso contrario mantenere `A` come supervisione primaria e `B` per la sola visualizzazione continua.
