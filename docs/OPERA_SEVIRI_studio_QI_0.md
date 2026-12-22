# OPERA–SEVIRI | Studio del QI = 0 e dei vuoti nel campo radar continuo

**21 dicembre 2026 · Studio esplorativo su 34 clip e 238 istanti radar della galleria v1**

## Sintesi

**Il QI può entrare nel peso della loss, ma la sua efficacia dipende da quando viene applicato.** Nella procedura attuale gli echi con QI = 0 vengono scartati prima di costruire il massimo e la media nell’impronta SEVIRI. Quando la loss riceve il target, questi echi sono già assenti. Modificare soltanto la formula dei pesi non può recuperarli.

Una seconda elaborazione degli stessi compositi, in cui il solo cambiamento è ammettere gli echi con QI numerico esattamente zero, rende calcolabile il target in **568.488 pixel-frame aggiuntivi**. Sono il 61,3% dei vuoti nella regione storicamente attiva. In 331.256 di queste impronte tutti i campioni utilizzabili hanno QI zero. La mappa diventerebbe più continua, ma per oltre metà delle nuove posizioni mancherebbe un riscontro di qualità migliore all’interno dello stesso pixel satellitare.

Il risultato sostiene l’interesse per una supervisione a confidenza differenziata. Non stabilisce quale peso meritino gli echi recuperati. Lo studio distingue il guadagno geometrico, misurato sui dati, dal possibile guadagno predittivo, che richiederebbe una verifica indipendente. Non sono stati modificati i target salvati né addestrati modelli.

## 1. Che cosa rappresenta un vuoto

OPERA MaxZ associa a ciascuna posizione una riflettività massima nella colonna e un indice di qualità. La [specifica EUMETNET sul composito di massima riflettività](https://eumetnet.eu/wp-content/uploads/2024/06/OPERA5_Report_Cirrus-vs-Odyssey_Ed-2.0.pdf) descrive la ricerca dei contributi radar e l’assegnazione della qualità associata al massimo. Un QI numerico non è, di per sé, una probabilità calibrata che il valore in dBZ sia corretto.

| Situazione | Evidenza disponibile | Significato per il campo continuo |
|---|---|---|
| DBZH `nodata` o punto esterno alla griglia | Manca una misura della riflettività | Nessun valore fisico da recuperare attraverso la loss |
| DBZH `undetect` in area attendibile | Nessun eco rilevato, spesso con QIND mancante | Fondo osservato, rappresentato da zero nel target limitato a 0–65 dBZ |
| DBZH rilevata e QIND numerico pari a zero | Esiste una misura classificata all’estremo inferiore della qualità | Oggetto di questo studio |
| DBZH rilevata e QIND assente o invalido | La qualità non è quantificabile dal campo disponibile | Categoria distinta dal QI zero numerico |
| Eco anomalo, clutter o valore bloccato | Evidenza di possibile artefatto indipendente dal QI | Escluso anche nel ricalcolo esplorativo |

Un ulteriore vuoto può comparire dopo lo smoothing, quando la copertura gaussiana è insufficiente. I conteggi qui sotto riguardano il massimo e la media **senza smoothing**. Il problema della disponibilità del target gaussiano discusso nell’[analisi della v1](OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY_analisi.md) ha un denominatore diverso.

### Copertura storica e copertura istantanea

Lo [script di campionamento](../scripts/build_opera_seviri_dataset.py) considera attiva una posizione nativa con almeno 20 osservazioni su 1.760 campionamenti del periodo di training. È un criterio di presenza storica potenziale. La soglia del 60% usata nella selezione dei crop regolari riguarda la superficie attiva dell’intero crop. Nessuna delle due condizioni garantisce che una data posizione sia osservata al prossimo passaggio.

Nelle aree attive della galleria, il 3,36% dei campioni centrali è privo di DBZH. Limitando il conteggio alle posizioni osservate almeno nel 95% dei campionamenti storici, la quota scende allo 0,27% (23.910 su 9.016.791). Una selezione così restrittiva ridurrebbe però la rappresentazione delle regioni intermittenti e potrebbe cambiare la distribuzione geografica degli eventi.

## 2. Evidenza diretta dai compositi

### Caso 004, 30 luglio 2022

Nel [fotogramma delle 14:45 UTC](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery_raw/index.html#diag_004_opera_rdt_s0874_e0002118/t16) sono visibili due meccanismi distinti. Fra le 14:30 e le 14:45 tornano osservabili 3.500 posizioni prima mancanti. Nello stesso intervallo ricompaiono nell’attributo H5 `how/nodes` i nodi romeni `robuc` e `rocra`. La coincidenza temporale e geografica è compatibile con un cambiamento dei contributi al composito. L’elenco dei nodi non identifica il radar responsabile di ciascun pixel né la causa dell’assenza.

Alle 14:45 i codici H5 di dato mancante e di mancata rilevazione sono rispettivamente −9.999.000 e −8.888.000. Il QIND numerico zero è distinto da entrambi. Nel crop si osservano livelli di QI a passi di 0,1. Fra i 16.300 centri con eco rilevato, 5.809 hanno QI zero (35,6%). Fra i 1.842 centri con 40–75 dBZ, 262 hanno QI zero (14,2%). In questo fotogramma una riduzione della soglia da 0,05 a 0,01 lascerebbe invariata la selezione.

| Vista dello stesso istante | Evidenza |
|---|---|
| [DBZH al centro del pixel](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery_raw/diag_004_opera_rdt_s0874_e0002118/dbz_6.png) | Riflettività prima del filtro locale di qualità |
| [QIND al centro del pixel](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery_raw/diag_004_opera_rdt_s0874_e0002118/qi_6.png) | Distribuzione spaziale della qualità |
| [Massimo spaziale dopo QC](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery_raw/diag_004_opera_rdt_s0874_e0002118/max_6.png) | Vuoti introdotti anche all’interno delle aree osservate |

In questo caso il centro grezzo non presenta pixel mancanti completamente circondati da osservazioni. Il target ne presenta 3.690. Sull’intera galleria i corrispondenti conteggi sono 4.236 e 374.329. Per questa diagnostica un buco è una regione mancante senza collegamento al bordo del crop tramite i quattro vicini ortogonali. I numeri contano pixel-frame interni, non il numero di buchi. La vista grezza campiona un punto, il target ne aggrega nove. Il confronto visivo incorpora quindi sia l’aggregazione sia i filtri. Il ricalcolo seguente isola il solo contributo di QI = 0.

### Campione e metodo

La [galleria](../scripts/render_opera_raw_gallery.py) comprende 10 casi diagnostici e 24 esempi selezionati da validation e test. Ogni clip contribuisce con sei compositi interni alla storia e il primo composito successivo a +15 minuti. Sono contate 238 viste radar, senza ripetere l’ultimo radar negli istanti intermedi della riproduzione SEVIRI. Un pixel-frame è una posizione sulla griglia satellitare a un istante. La stessa cella meteorologica può quindi contribuire più volte.

Per il conteggio di frequenza si usa il centro di ciascun pixel con `n_obs ≥ 20`. Per studiare gli effetti sui target si considera invece la stessa impronta 3×3 usata dalla pipeline. I nove punti non sono necessariamente nove celle radar native distinte. La validità richiede almeno cinque punti utilizzabili. Rimangono invariati geometria, controllo dei bordi, limiti fisici, climatologia del clutter e verifica dei valori bloccati sui sette frame.

- **Riferimento A.** Echi ammessi con QI > 0,05 e `undetect` validi, secondo la galleria corrente.
- **Ricalcolo B.** Stesso insieme, più i soli echi con QI valido esattamente uguale a zero che hanno superato gli altri controlli. QI mancante o fuori intervallo rimane escluso.

Il ricalcolo è stato eseguito sui dati H5, prima dell’aggregazione. I vuoti di A sono stati verificati contro le immagini della galleria. Il confronto non usa i vecchi NPZ a soglia 0,20.

| Misura nell’area attiva | Valore | Interpretazione |
|---|---:|---|
| Pixel-frame esaminati | 10.157.868 | Denominatore spaziale e temporale |
| Centri con eco rilevato | 2.243.334 | Esclusi `undetect` e `nodata` |
| Centri con eco e QI zero | 591.657 | 26,37% dei centri con eco |
| Centri con 40–75 dBZ e QI zero | 6.133 su 133.262 | 4,60% dei centri con eco intenso in questo intervallo |
| Impronte valide in A | 9.231.176 | 90,88% dell’area attiva |
| Impronte valide in B | 9.799.664 | 96,47% dell’area attiva |

La frequenza di QI zero è molto diversa fra tutti gli echi e quelli intensi. La quota del 26,37% non è una stima della frazione di nuclei convettivi persi. Anche il 4,60% riguarda il centro, mentre il massimo nell’impronta può trovarsi altrove.

### Dove si formano i 926.692 vuoti del riferimento A

| Causa operativa, in ordine di verifica | Pixel-frame | Quota |
|---|---:|---:|
| Meno di cinque punti con DBZH disponibile già prima del QC | 342.286 | 36,94% |
| Copertura grezza sufficiente e validità ripristinata ammettendo QI zero | 568.488 | 61,35% |
| Copertura grezza sufficiente ma ancora meno di cinque punti dopo B | 15.918 | 1,72% |

I gruppi sono disgiunti. L’ultimo comprende anche combinazioni di più esclusioni. I 342.286 casi con supporto insufficiente differiscono dai 341.075 centri senza misura perché il criterio riguarda l’intera impronta.

| Sottoinsieme | Nuove impronte valide in B | Di cui con massimo ≥40 dBZ | Di cui con soli campioni QI zero |
|---|---:|---:|---:|
| 10 clip diagnostiche, 70 viste | 273.812 | 8.370 | 167.141 |
| 24 clip validation/test, 168 viste | 294.676 | 3.298 | 164.115 |
| **Totale, 238 viste** | **568.488** | **11.668** | **331.256** |
| Solo +15 minuti, 34 viste incluse sopra | 84.131 | 1.533 | 49.028 |

Solo il 2,05% delle impronte rese disponibili supera o raggiunge 40 dBZ. Il vantaggio numerico riguarda soprattutto la continuità del campo debole e moderato. Ciò può essere importante per una regressione, ma non equivale a un guadagno proporzionale nel rilevamento della convezione profonda.

Su 416.995 nuove impronte (73,35%) manca un altro eco rilevato con QI > 0,05. Di queste, 331.256 sono sostenute esclusivamente da misure a QI zero e le altre 85.739 contengono anche `undetect` validi. L’esistenza di un supporto numerico sufficiente non garantisce quindi una conferma locale indipendente.

L’effetto riguarda anche le celle già supervisionate. In 142.816 impronte valide in A il massimo grezzo aumenta in B. In 933 casi passa da sotto 40 dBZ ad almeno 40 dBZ. Il totale dei superamenti passa da 221.992 a 234.593, somma dei precedenti 221.992, degli 11.668 nuovi e dei 933 cambi di classe. Una strategia che riammette QI zero ovunque modifica quindi anche etichette già disponibili.

## 3. Il QI come peso della loss

### Perché la ponderazione attuale non raggiunge questi pixel

La [guida al training continuo migliorata](OPERA_SEVIRI_CONTINUOUS_TRAINING_improved.md) contempla già una Huber pesata per qualità e intensità. Nella [classificazione nativa](../src/emma_gpm/opera_dataset.py#L190), però, un’eco è accettata soltanto se `qi > qi_min`. Anche impostando `qi_min = 0`, il confronto stretto continuerebbe a escludere lo zero. La [media del QI](../src/emma_gpm/opera_dataset.py#L782) viene poi calcolata sui soli echi sopravvissuti. Il valore 0 memorizzato per una cella aggregata invalida non permette di distinguere QI zero, assenza di copertura o altre cause.

Da qui derivano tre effetti distinti.

| Scelta | Mappa disponibile | Contributo al gradiente |
|---|---|---|
| Filtro A e peso morbido a valle | Rimangono i vuoti di A | Nessun contributo dai campioni scartati |
| Campo B e peso direttamente proporzionale al QI | La copertura aumenta | Un’impronta sostenuta solo da QI zero ha ancora peso nullo |
| Campo B e peso positivo anche per QI zero | La copertura aumenta | Anche osservazioni incerte influenzano il modello, con rischio di apprendere artefatti |

La seconda scelta può essere utile per la visualizzazione. La terza è quella che permetterebbe di verificare l’ipotesi di una supervisione debole. Il valore fisico dell’etichetta rimarrebbe distinto dalla fiducia attribuita alla misura. Moltiplicare 50 dBZ per una qualità di 0,2 produrrebbe un’etichetta di 10 dBZ, cioè un fenomeno differente. Moltiplicare la loss per 0,2 riduce invece il contributo di quell’errore all’ottimizzazione.

### Interazione con il peso di intensità

La formula già proposta usa `w_qi = 0,5 + 0,5 × qi_mean` e un peso di intensità che cresce da 1 a 5 fra 20 e 45 dBZ. Se si ammettessero gli echi a zero mantenendo invariata questa formula, si otterrebbero i seguenti pesi prima della normalizzazione e a parità di orizzonte.

| Esempio | Peso QI | Peso intensità | Prodotto |
|---|---:|---:|---:|
| Fondo `undetect` valido | 1 | 1 | 1 |
| 50 dBZ con QI medio 1 | 1 | 5 | 5 |
| 50 dBZ con QI medio 0 | 0,5 | 5 | **2,5** |

Nell’ultimo caso il coefficiente sarebbe metà di quello di un’eco intensa affidabile, ma due volte e mezzo quello del fondo. Il gradiente effettivo dipende anche dal residuo della Huber. Un peso minimo di 0,5 non equivale automaticamente a una supervisione prudente.

C’è poi un’asimmetria fra le due statistiche. In un’impronta con otto echi di 20 dBZ a QI 1 e un solo eco di 55 dBZ a QI zero, il QI medio è 0,889. Il massimo di 55 dBZ dipende interamente dal campione meno affidabile, mentre la media passa da 20 a 23,9 dBZ. Attribuire la stessa confidenza alle due uscite nasconderebbe questa differenza. Per il massimo è informativo il QI del campione che lo determina, insieme alla presenza di valori vicini comparabili. Per la media contano anche la quota di contributi a QI zero e la frazione osservata.

### Un confronto circoscritto per stimare il beneficio

Un primo confronto interpretabile potrebbe mantenere invariati tutti i target di A e aggiungere soltanto le impronte di B precedentemente escluse. Questa variante evita di cambiare contemporaneamente i 142.816 massimi già osservati. Lo svantaggio è che la definizione dell’aggregato cambia al confine fra le due popolazioni. Per questo sarebbe una prova del valore della supervisione aggiuntiva, non necessariamente la definizione definitiva del dataset.

Indicando con `A` il supporto di riferimento e con `R = B ∖ A` le sole nuove impronte, una possibile formulazione per ciascun orizzonte e statistica è

```text
L = (Σ_A wᵢ Huber(ŷᵢ − yᵢᴬ) + Σ_R λ cᵢ Huber(ŷᵢ − yᵢᴮ))
    / (Σ_A wᵢ + Σ_R λ cᵢ)
```

Qui `wᵢ` conserva la ponderazione di riferimento, `cᵢ` è un eventuale fattore di supporto fra 0 e 1 e `λ` limita il peso delle nuove osservazioni. La normalizzazione considera solo valori finiti effettivamente ammessi. Un gruppo privo di supporto non produce un aggiornamento. La formula è applicabile separatamente a massimo e media, con gli stessi pesi temporali del confronto di riferimento.

- **Riferimento.** Con `λ = 0` si ritrova la supervisione originaria a parità di normalizzazione.
- **Variante esplorativa.** Un solo valore positivo modesto, per esempio `λ = 0,1` con `cᵢ = 1`, isolerebbe l’effetto dell’aggiunta senza amplificare per intensità le nuove osservazioni. Lo 0,1 è un’ipotesi sperimentale, priva di interpretazione probabilistica. La quota effettiva di peso assegnata a R è misurabile come `Σ_R λcᵢ / (Σ_A wᵢ + Σ_R λcᵢ)`.

Un limite della variante uniforme è che un’area interamente a QI zero avrebbe la stessa fiducia di una piccola lacuna circondata da echi coerenti. La possibilità di differenziare `cᵢ` dipende dall’evidenza raccolta sul radar. In entrambe le configurazioni QI, stato e storia radar servono soltanto alla costruzione offline e alla loss. L’input resta la clip SEVIRI e il decoder riceve soltanto le rappresentazioni del backbone congelato.

## 4. Come distinguere gli echi plausibili dagli artefatti

La maggiore incertezza riguarda i 331.256 pixel-frame con soli contributi a QI zero. Un confronto di questi casi con regioni a QI positivo simili per intensità, area, posizione e periodo permetterebbe di capire se il problema è soprattutto strumentale o se coinvolge strutture meteorologiche coerenti. La griglia nativa è particolarmente utile perché conserva la forma degli echi prima del massimo 3×3.

| Evidenza osservabile | Che cosa renderebbe plausibile | Limite dell’interpretazione |
|---|---|---|
| Continuità di DBZH attraverso il confine QI zero / QI positivo | Una parte dello stesso sistema riceve qualità diversa | Anche un artefatto può essere spazialmente continuo |
| Struttura che si sposta coerentemente fra compositi adiacenti | Origine meteorologica più plausibile | Una misura a posizione fissa può cambiare per avvezione. Un temporale orografico può restare fermo |
| Raggi, anelli o picchi identici che ricorrono alle stesse coordinate in giornate diverse | Possibile contaminazione strumentale | La frequenza dipende anche dalla climatologia locale |
| Variazioni coincidenti con cambiamenti in `how/nodes` | Dipendenza dalla composizione della rete | L’elenco globale dei nodi non fornisce la provenienza di ogni singolo pixel |
| Conferma da un radar indipendente o da una rete di fulminazioni | Riscontro esterno della presenza di attività convettiva | Le fulminazioni non verificano il valore in dBZ |

Il confronto con la temperatura SEVIRI aiuta a interpretare i casi. Usarla come condizione di ammissione degli echi produrrebbe però una selezione favorevole al predittore satellitare. Anche la sola continuità visiva non basta a certificare la misura. Una galleria diagnostica informativa mostrerebbe, sulla stessa area, DBZH grezza, QI numerico zero separato da QI assente, target A, target B e le sole differenze B−A. Una distinzione fra nuove impronte e variazioni di massimi preesistenti renderebbe leggibili i due effetti.

## 5. Che cosa costituirebbe un miglioramento

Il confronto principale riguarda il primo frame futuro a +15 minuti. Entrambi i modelli potrebbero essere valutati sugli stessi pixel di A e, come verifica di sensibilità, su un sottoinsieme più selettivo ottenuto riapplicando QI > 0,20 alla griglia nativa. Il confronto con soglia più alta riguarda una popolazione diversa e rimane un controllo, non una verità indipendente.

L’errore in dBZ per fascia di intensità, l’AP a 40 e 50 dBZ e la frequenza di falsi nuclei persistenti alle stesse coordinate descrivono conseguenze diverse. Un miglioramento del solo errore medio potrebbe derivare dai molti echi deboli recuperati. Un aumento dei falsi nuclei fissi indicherebbe il rischio di aver appreso strutture strumentali. Le differenze per giornata e area geografica sono particolarmente informative perché le 34 clip sono selezionate e contengono osservazioni correlate.

I risultati su R misurerebbero accordo con le misure incerte usate per costruire la variante. Senza riscontri indipendenti non dimostrerebbero maggiore accuratezza in quelle zone. Il segnale più convincente a favore della ponderazione sarebbe un beneficio ripetibile sul supporto comune, soprattutto nei nuclei intensi, senza un aumento dei falsi allarmi. In assenza di tale beneficio, una visualizzazione più continua rimarrebbe utile per l’ispezione pur lasciando invariata la supervisione principale.

## Nota di riproducibilità

La selezione corrisponde agli identificativi delle 34 directory di [gallery_raw](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery_raw/), incrociati con [i manifest locali](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/manifests/). La geometria e la climatologia provengono da `view_geometry.npz` e `clutter_map_train_only.npz` della stessa raccolta. I riferimenti implementativi sono [lettura ODIM e classificazione](../src/emma_gpm/opera_dataset.py#L79), [proiezione 3×3](../src/emma_gpm/opera_dataset.py#L516) e [costruzione delle etichette](../src/emma_gpm/opera_dataset.py#L638).

Lo schema seguente riassume il conteggio dopo il campionamento dei nove punti. Le maschere sono booleane e i punti fuori dominio sono esclusi. La condizione sullo stato 3 conserva le precedenze del controllo qualità, compresa l’esclusione del clutter.

```python
# Ultimo asse di lunghezza 9. status è calcolato con qi_min=0.05.
accepted = inside & ((status == 1) | (status == 2))
zero = inside & (status == 3) & qi_valid & (qi == 0)
active = center_inside & (n_obs_center >= 20)
A = active & (accepted.sum(axis=-1) >= 5)
B = active & ((accepted | zero).sum(axis=-1) >= 5)
R = B & ~A
only_zero = R & ~accepted.any(axis=-1)
```

Il massimo di B usa i contributi di `accepted | zero` e la stessa convenzione di v1 per gli `undetect`. Gli aumenti del massimo sono calcolati prima della limitazione a 0–65 dBZ. I dati della galleria descrivono questa selezione e non costituiscono una stima della frequenza di QI zero sull’intero archivio europeo.
