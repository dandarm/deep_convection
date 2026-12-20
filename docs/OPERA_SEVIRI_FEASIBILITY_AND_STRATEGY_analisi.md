# OPERA–SEVIRI | Che cosa misura il target radar della convezione profonda

**20 dicembre 2026 · Analisi del preprocessing del dataset v1 · Aggiornamento del 21 dicembre 2026**

Il [documento originale](OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY.md) propone di descrivere la convezione con un campo radar continuo e di affiancargli misure puntuali di riflettività. Le due rappresentazioni sono particolarmente interessanti insieme. Una indica quanto è estesa e intensa l’attività osservata attorno a un punto, l’altra conserva la presenza di picchi anche molto localizzati.

**Il risultato più rilevante dell’analisi riguarda i casi in cui queste due misure sono disponibili.** Nel training v1 il campo continuo manca nell’1,88% dei pixel-frame radar validi. Fra quelli con almeno 40 dBZ la quota sale al 47,0%. La stessa condizione di copertura che rende più prudente una stima spaziale modifica quindi in modo sensibile il campione di echi intensi su cui quella stima può essere studiata.

Questo dato quantifica una selezione. Per stabilire se sia vantaggiosa servirebbe sapere quanto siano attendibili gli echi esclusi e quanto siano rappresentativi della convezione che interessa rilevare. Le osservazioni disponibili chiariscono il meccanismo della selezione, ma lasciano aperta la scelta fra una copertura più ampia e una stima locale più prudente.

## 1. Dalla sommità nuvolosa al segnale radar

L’obiettivo scientifico è rilevare la convezione profonda dalla sola storia recente di SEVIRI, in prospettiva anche da FCI. OPERA costituisce il riferimento osservativo provvisorio. La distinzione fra fenomeno e misura conta perché il satellite osserva soprattutto le proprietà radiative della sommità nuvolosa, mentre il composito MaxZ riporta la massima riflettività radar nella colonna, anche in quota.

Un’incudine glaciale può rimanere molto fredda quando il nucleo sottostante si è indebolito. Viceversa, una nube con sommità relativamente calda può accompagnarsi a un’eco intensa. Anche la banda brillante associata alla fusione degli idrometeori può contribuire alla riflettività. Un disaccordo fra SEVIRI e OPERA ammette dunque più spiegazioni, fra cui la struttura verticale della nube, la sua fase evolutiva e la qualità della misura. Il solo MaxZ non identifica univocamente una corrente ascensionale profonda.

La scala spaziale illustra bene la questione. Nella galleria storica il documento riporta superfici mediane di 227,7 km² per l’eco radar e di 33.797 km² per la regione RDT-CW-inspired. Un piccolo nucleo interamente contenuto nell’incudine può avere un’intersezione sull’unione (IoU) molto bassa anche con una collocazione accurata. Per questo la debole coincidenza dei contorni, presa isolatamente, dice poco sull’utilità del segnale satellitare.

## 2. Come si forma il campo continuo

### Il significato della transizione fra 35 e 50 dBZ

La maschera storica 50/40 identifica regioni connesse a un seme di almeno 50 dBZ. Questa scelta privilegia sistemi con un nucleo ben definito. Di conseguenza una regione in crescita che raggiunga 48 dBZ può restare fuori dalla maschera anche se si estende su più celle. Nel caso 5340 il documento riporta inoltre che, dopo lo smoothing e la soglia binaria, 665 dei 3.562 pixel di nucleo ≥50 dBZ risultano esclusi. È una misura dell’effetto di quella procedura in un singolo evento.

La trasformazione continua di v1 dà invece un valore anche alle intensità intermedie. Per un’eco valida di riflettività `Z` in dBZ il [codice](../src/emma_gpm/opera_dataset.py#L209) calcola `u = clip((Z − 35) / 15, 0, 1)` e quindi `s = u² (3 − 2u)`.

| Z (dBZ) | ≤35 | 37,5 | 40 | 42,5 | 45 | 47,5 | ≥50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intensità locale | 0,000 | 0,074 | 0,259 | 0,500 | 0,741 | 0,926 | 1,000 |

Un’oscillazione da 39,5 a 40,5 dBZ cambia gradualmente il valore di questa funzione. Una classificazione puntuale a 40 dBZ cambierebbe classe. Al tempo stesso, la saturazione a 50 dBZ assegna lo stesso valore a un’eco di 50 e a una di 60 dBZ. Questa compressione può essere utile se l’interesse è distinguere lo sviluppo di attività intensa dal fondo. Per descrivere quanto siano estremi i massimi rimangono informative le misure in dBZ.

Il valore 0,5 corrisponde a 42,5 dBZ prima delle medie spaziali. Dopo l’aggregazione può anche derivare dalla combinazione di echi deboli e forti. In nessuno dei due casi il numero esprime di per sé una probabilità del 50% di convezione profonda.

### Perché il filtro gaussiano considera la copertura

Il [filtro di v1](../src/emma_gpm/opera_dataset.py#L221) usa una gaussiana con σ di 5 km, pari a 2,5 celle sulla griglia radar da 2 km. Indicando con `M` la validità nativa e con `Gσ` il filtro normalizzato, il calcolo equivale a

```text
copertura = Gσ * M
numeratore = Gσ * where(M, s, 0)
campo smussato = numeratore / copertura
```

La divisione ha una motivazione precisa. Se in una regione uniforme di intensità 0,8 manca il 20% del peso della gaussiana, il numeratore vale 0,64. Dividendo per la copertura di 0,8 si recupera il valore originario. Un’assenza di misura non produce così lo stesso effetto di un’assenza di eco.

Se invece rimanesse osservata soltanto una piccola parte dell’intorno, lo stesso rapporto potrebbe dipendere quasi interamente da poche misure. La condizione di copertura minima di 0,75 limita questo rischio. Il codice restituisce un valore solo quando anche il centro è valido. Il compromesso emerge nei casi in cui il centro è osservato bene ma i dintorni lo sono meno. La soglia esprime quanta informazione di contesto si considera sufficiente per attribuire un valore spazialmente smussato.

### Due motivi diversi per cui un nucleo può apparire debole

Due impronte con massimo identico possono descrivere strutture molto diverse. Esempio illustrativo con nove misure valide in dBZ.

```text
Picco isolato       Nucleo esteso
20  22  20          45  48  46
21  55  23          47  55  49
20  22  21          43  47  45
```

Entrambe le impronte hanno massimo 55 dBZ. La frazione ≥40 dBZ è 1/9 nella prima e 9/9 nella seconda. Con pesi uguali, la media delle intensità trasformate della prima impronta è 0,111 già prima di un eventuale filtro gaussiano. Un indice basso può dunque descrivere correttamente un picco poco esteso. In questo esempio tutti i punti sono osservati e la qualità della copertura non spiega la differenza.

Un caso fisicamente diverso si presenta se gli otto punti attorno al picco sono mancanti. Qui l’estensione del nucleo è ignota. La normalizzazione può compensare il peso mancante, ma non ricostruire la struttura della nube. È questa ambiguità a motivare l’interesse per informazioni distinte su intensità, estensione e copertura.

## 3. Quanto incide la copertura nella v1

La parola «valido» ha due significati nel percorso dai dati nativi al campione letto dal modello. La [proiezione sulla griglia SEVIRI](../src/emma_gpm/opera_dataset.py#L609) considera valida una cella se almeno metà dei nove punti campionati supera i controlli radar, ossia almeno cinque punti. Il criterio del 75% riguarda invece il peso osservato nell’intorno gaussiano di ciascun punto radar nativo. Sono due aree di riferimento diverse.

Nella [costruzione del campo continuo](../src/emma_gpm/opera_dataset.py#L748) basta che almeno uno dei punti validi della cella abbia un valore smussato finito. La media comprende solo quelli che lo possiedono. Può quindi accadere che una cella abbia un massimo radar valido ma nessun valore smussato, oppure che il massimo e la media descrivano sottoinsiemi diversi della stessa impronta.

Al momento dell’audit il loader restituiva come `valid_mask` l’intersezione della validità radar con la disponibilità del campo smussato. Dal commit `2b718bc` il [loader](../src/emma_gpm/opera_dataset.py#L934) espone separatamente `valid_mask` per il radar e `soft_valid_mask` per il campo continuo. I conteggi nei file NPZ restano invariati. Le classi ordinali hanno una propria indicazione di validità, `ord_1px != 255`. Il conteggio seguente confronta i due insiemi nei 1.160 file NPZ di v1. Ogni osservazione è un pixel in uno dei sei istanti sincroni. La colonna «con soft» indica la presenza di un valore finito, qualunque sia la sua intensità.

| Split | ≥40 radar | ≥40 con soft | Senza soft | ≥50 radar | ≥50 con soft | Senza soft |
|---|---:|---:|---:|---:|---:|---:|
| Train 2022 | 374.493 | 198.546 | 47,0% | 82.349 | 33.984 | 58,7% |
| Validation 2022 | 85.228 | 36.285 | 57,4% | 21.319 | 7.032 | 67,0% |
| Test 2022 | 85.772 | 66.221 | 22,8% | 7.130 | 4.167 | 41,6% |
| Test 2023 | 13.064 | 5.280 | 59,6% | 3.344 | 1.115 | 66,7% |

Nel training, su 175.666.116 pixel-frame radar validi, 172.359.429 dispongono del campo continuo. Fra i 374.493 pixel-frame ≥40 dBZ, quelli senza valore continuo sono 175.947. La loro incidenza cambia anche fra i due periodi di test, dal 22,8% al 59,6%.

**Il 47,0% riguarda pixel-frame intensi privi del valore smussato.** Da questo conteggio non si ricava quante celle convettive distinte scompaiano. Uno stesso temporale contribuisce con numerosi pixel e istanti, e le osservazioni restano nei dati ordinali. Il conteggio inoltre non misura l’attenuazione dei picchi per i quali il filtro restituisce un valore finito.

Per una stima dell’intensità media di vicinato è coerente limitare l’analisi alle zone in cui quella media è sufficientemente documentata. Per descrivere tutti i massimi osservati la stessa restrizione modifica la popolazione di riferimento. Se una metrica viene calcolata sui pixel ordinali e un’altra sui soli valori smussati disponibili, la differenza può dipendere in parte dai casi inclusi. Questo effetto è dimostrabile dai conteggi anche senza stabilire quale scelta sia preferibile.

## 4. Qualità radar e attendibilità degli echi

### Il diverso significato di assenza di eco e assenza di misura

Nell’audit di `green100` riportato nel documento originale, tutti i 3.000.549 pixel con DBZH codificato come `undetect` presentano QIND mancante. Una soglia numerica di qualità applicata indistintamente avrebbe eliminato l’intero gruppo, compresi i casi di cielo sereno osservato. Questa è una motivazione concreta per la distinzione adottata da v1 fra `undetect`, `nodata` ed eco rilevato con QI insufficiente.

L’interpretazione di un `undetect` come negativo è particolarmente plausibile dove la copertura è buona. In un settore schermato o dove il fascio osserva solo quote elevate, l’assenza di eco offre meno informazioni sulle precipitazioni a quote inferiori. La guardia di v1 sui bordi del composito affronta una parte del problema. Il valore convenzionale di QI pari a 1 assegnato agli `undetect` validi nel file aggregato descrive la convenzione del software, senza aggiungere una misura indipendente della sensibilità radar.

### Gli echi a basso QI

Nella galleria storica il taglio QI > 0,5 esclude il 66,9% degli echi misurati ≥40 dBZ. Il gruppo con QI fra 0 e 0,2 presenta IR108 medio di 226,5 K, contro 233,1 K nella fascia fra 0,5 e 0,8. La presenza di sommità fredde rende plausibile che fra gli esclusi vi siano sistemi convettivi. La coincidenza con una nube fredda, però, non convalida la riflettività misurata sotto quella nube.

La soglia 0,2 adottata in v1 conserva più osservazioni e può ridurre le discontinuità nei sistemi estesi. Al tempo stesso ammette echi la cui qualità resta incerta. Il miglioramento dell’AP della BTD da 0,0049 a 0,0525 nel confronto storico accompagna anche un cambiamento di prevalenza, da 0,087% a 0,237%, e un diverso trattamento degli invalidi. Non è possibile attribuire l’intero miglioramento alla soglia QI. Inoltre, scegliere il filtro soltanto in base all’accordo con SEVIRI favorirebbe per costruzione le situazioni già riconoscibili dal satellite.

La mappa climatologica di v1 affronta un limite complementare del QI. Il documento descrive artefatti fissi anche con QI pari a 1. Sulla base di 880 coppie di osservazioni distribuite su 110 giorni del periodo di training, la mappa identifica 9.995 pixel, lo 0,455% di quelli attivi. Una ricorrenza molto localizzata e accompagnata da valori identici è compatibile con un artefatto. Una ricorrenza frequente in area orografica può anche riflettere condizioni meteorologiche locali. Il conteggio da solo non distingue i due contributi.

### Perché due filtri chiamati «QI > 0,5» possono dare risultati diversi

Il [loader](../src/emma_gpm/opera_dataset.py#L915) applica una soglia alla media dei QI dei sotto-pixel già accettati. Con tre echi di 55, 25 e 20 dBZ e QI rispettivamente 0,30, 0,90 e 0,90, la media è 0,70. La cella supera il filtro aggregato a 0,5 e conserva il massimo di 55 dBZ. Se si applica prima il filtro nativo, il massimo scende a 25 dBZ, a condizione che rimanga copertura sufficiente.

Il primo procedimento seleziona celle satellitari che in media hanno un QI elevato. Il secondo seleziona le singole misure radar autorizzate a determinare il massimo. Entrambi hanno un’interpretazione, ma rispondono a domande diverse. La media del QI non conserva l’associazione fra ogni riflettività e la sua qualità. Per questo il solo filtro a runtime non può ricostruire esattamente il risultato del filtro nativo, neppure per il campo smussato già calcolato.

### Che cosa aggiungerebbe una misura di confidenza

Un valore di intensità alto e una copertura parziale possono coesistere. Abbassare direttamente l’intensità in proporzione al QI renderebbe simili un’eco forte incerta e un’eco debole ben osservata. Da qui nasce l’ipotesi di descrivere separatamente il valore osservato e la fiducia nella sua rappresentatività.

QI medio degli echi, frazione valida dell’impronta, copertura gaussiana e distanza dai bordi descrivono aspetti diversi. Alcuni possono dipendere dalla stessa causa e una combinazione automatica rischierebbe di penalizzarla due volte. Un campo unico di confidenza resta quindi un’ipotesi. La distinzione fra validità radar e disponibilità del campo smussato è già osservabile in v1 e ha un significato anche senza costruire un nuovo indice.

## 5. Che cosa emerge dal confronto con SEVIRI

Il campione SEVIRI comprende 16 frame ogni 5 minuti, per 75 minuti fra la prima e l’ultima osservazione. Ogni frame contiene 224 × 224 pixel nei canali `WV_062, WV_073, IR_087, IR_097, IR_108, IR_120, IR_134`. L’orientamento deriva dalle coordinate, con nord in alto e ovest a sinistra. La trasformazione globale condivisa del pretraining preserva, a meno di un fattore di scala comune, le differenze fra canali. Le temperature della diagnostica qui sotto sono in kelvin.

La galleria `green100` è informativa per lo studio di casi difficili, proprio perché privilegia le grandi intersezioni fra radar e RDT-CW-inspired. Contiene 36 casi nel box alpino, 65 con almeno una posizione ≥40 dBZ persistente per tutti i sei frame e 27 con valori oltre 95 dBZ. Sul campione selezionato, a QI > 0,2, il documento riporta Average Precision (AP) di 0,259 per la differenza WV–IR e 0,266 per la regressione Ridge a due canali. Estendendo il target a 5×5 pixel l’AP della Ridge sale a 0,502 e la prevalenza passa dal 5,32% al 15,92%. In questo secondo caso anche un nucleo vicino rende positiva la posizione esaminata. Il risultato misura quindi una localizzazione meno precisa ma potenzialmente utile a scala regionale.

### Ricalcolo su tutte le 360 clip di validation e test

Sono stati letti i 16 frame a sette canali di ogni clip, verificandone forma e valori finiti. Per ciascuno dei sei istanti radar sono stati confrontati `−IR_108` e `WV_062 − IR_108` (BTD) con `ord_1px ≥ 2` dove `ord_1px != 255`. Il calcolo usa tutti i pixel validi, senza sottocampionamento spaziale. L’Average Precision (AP) raggruppa i punteggi uguali e somma la precisione pesata per gli incrementi di richiamo.

| Split | Pixel-frame validi | ≥40 dBZ | Prevalenza | AP −IR108 | AP BTD |
|---|---:|---:|---:|---:|---:|
| Validation 2022 | 37.721.715 | 85.228 | 0,226% | 0,0587 | **0,0701** |
| Test 2022 | 24.686.102 | 85.772 | 0,347% | 0,0296 | **0,0401** |
| Test 2023 | 15.221.357 | 13.064 | 0,086% | **0,0445** | 0,0320 |

Per ridurre il contributo dei facili negativi di cielo sereno, la stessa misura è stata ripetuta all’interno delle nubi fredde. Il taglio `IR_108 < 235 K` serve esclusivamente a questa diagnostica. Non definisce la convezione, non filtra il training e non entra nel QC radar.

| Split | Pixel-frame freddi | ≥40 dBZ | Prevalenza | AP −IR108 | AP BTD |
|---|---:|---:|---:|---:|---:|
| Validation 2022 | 456.671 | 21.092 | 4,62% | 0,1774 | **0,2072** |
| Test 2022 | 578.134 | 17.663 | 3,06% | 0,0822 | **0,1115** |
| Test 2023 | 123.085 | 3.173 | 2,58% | **0,1616** | 0,1070 |

La differenza WV–IR ordina meglio gli echi intensi rispetto al solo IR108 nei due gruppi del 2022. Nel 2023 l’ordine si inverte, anche fra le nubi fredde. In tutti i gruppi l’AP di entrambi gli indicatori supera la prevalenza. L’associazione persiste dunque quando una parte importante del fondo sereno è già stata esclusa. All’interno della fascia sotto 235 K rimane tuttavia una variabilità termica considerevole. Il confronto non isola il contributo del vapore acqueo a temperatura IR costante.

Con il sottocampionamento spaziale originale ogni quattro pixel su entrambi gli assi, l’AP BTD complessiva ricalcolata è 0,0515 contro 0,0525 nel documento. Una differenza metodologica riguarda i pareggi, che lo script originale ordinava singolarmente. Dal commit `2b718bc` anche lo script del progetto raggruppa i pareggi. La discrepanza è piccola rispetto alle differenze fra periodi. Tutte queste misure riguardano il radar sincrono e il massimo puntuale. La loro portata è più limitata per il campo continuo futuro, che richiede anche di anticipare l’evoluzione della nube.

## 6. Cosa cambia al primo frame successivo

Il documento originale considera i sei istanti radar interni alla clip, agli indici `[0, 3, 6, 9, 12, 15]`. È una configurazione adatta a studiare la ricostruzione dell’evoluzione osservata. La domanda operativa qui considerata è diversa. L’ultimo slot satellitare, indicato con `t0`, conclude l’informazione disponibile. Il riferimento è il primo composito successivo, a +15 minuti per i dati esaminati o a +5 minuti quando la cadenza lo permette.

Una cella visibile a quell’istante può essere già attiva a `t0` oppure essersi sviluppata nel frattempo. Una cella presente a `t0` e già dissipata al prossimo frame può sfuggire a questa definizione. L’osservazione futura descrive quindi la persistenza e la comparsa di attività alla prossima scansione, con un limite per gli episodi più brevi.

Sui manifest di [v1](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/manifests/) è stato calcolato `end_time + 15 min` in UTC. Sono stati aperti gli H5 distinti del corrispondente [archivio OPERA](file:///E:/Datasets/Deep_convection/raw/opera/), verificando tempo nominale, estremi di acquisizione e dimensioni delle due matrici.

| Split | Clip con file atteso | Compositi distinti | Target alle 00:00 del giorno dopo |
|---|---:|---:|---:|
| Train 2022 | 800 / 800 | 223 | 34 |
| Validation 2022 | 180 / 180 | 63 | 4 |
| Test 2022 | 114 / 114 | 39 | 6 |
| Test 2023 | 66 / 66 | 18 | 10 |
| **Totale** | **1.160 / 1.160** | **343** | **54** |

Tutti i 343 file hanno timestamp nominale atteso e matrici di 2.200 × 1.900 elementi. La finestra ODYSSEY va da 10 minuti prima a 5 minuti dopo il tempo nominale, quindi **da +5 a +20 minuti rispetto a t0**. Ad esempio, per una clip che termina alle 23:45 il file delle 00:00 del giorno successivo raccoglie osservazioni fra le 23:50 e le 00:05. La [specifica EUMETNET](https://eumetnet.eu/wp-content/uploads/2024/06/OPERA5_Report_Cirrus-vs-Odyssey_Ed-2.0.pdf) descrive le finestre di acquisizione dei compositi.

La corrispondenza dei file è completa, comprese le 54 clip il cui target cade il giorno seguente. La verifica ha riguardato i metadati e le dimensioni delle matrici. La quota di area effettivamente osservabile in ciascun crop futuro resta da misurare. Anche l’anticipo rispetto alla disponibilità reale dell’ultima immagine dipende dai tempi di acquisizione e distribuzione di SEVIRI.

Una differenza fra l’elaborazione di un singolo fotogramma e quella della sequenza riguarda il [controllo degli echi bloccati](../src/emma_gpm/opera_dataset.py#L682). Il codice lo esegue soltanto con almeno quattro frame. Un’elaborazione isolata dell’H5 futuro conserverebbe la mappa climatologica ma perderebbe questo controllo temporale. Una breve storia radar terminante al target permetterebbe di valutare la persistenza dell’eco senza fornire radar al modello. L’effetto di questa scelta sui nuovi casi non è ancora quantificato.

### Parallasse, moto e tempo di scansione

Nella galleria storica il massimo della correlazione fra BTD ed eco intenso si trova circa due pixel a sud e uno a ovest, con correlazione da 0,1913 a 0,2037. La direzione è compatibile con una componente di parallasse. Il miglioramento assoluto è modesto e uno spostamento unico non descrive ogni nube.

Nei 35 eventi privi della persistenza fissa selezionata nell’audit, la correlazione fra raffreddamento a 15 minuti ed eco intenso vale −0,0517 a −30 minuti, −0,0468 a −15, 0,0218 a zero, 0,0618 a +15 e 0,0539 a +30. La BTD raggiunge invece il massimo sincrono di 0,1680. Il risultato suggerisce una possibile anticipazione, ma è debole e condizionato dalla selezione. Non dimostra un ritardo causale dovuto alla caduta delle idrometeore.

A 20 m/s una cella percorre 18 km in 15 minuti. Parallasse, avvezione, inclinazione dell’updraft, trasporto dell’incudine, shear e tempi di scansione possono produrre scostamenti comparabili. Sul target futuro una parte dello spostamento è precisamente ciò che il modello deve prevedere.

La geometria di vista offre una spiegazione verificabile di parte dello scostamento, perché la parallasse dipende dalla posizione rispetto al satellite e dall’altezza della nube. Il moto della cella, invece, può avere direzione diversa anche fra due eventi nella stessa località. Uno spostamento fisso che migliori la correlazione media potrebbe peggiorare singoli eventi o assorbire parte del moto che interessa prevedere. Analogamente, lo smoothing rende meno sensibile il confronto a piccoli errori di posizione, ma può attenuare un picco reale. Le sole correlazioni disponibili non identificano una correzione geometrica o una scala di smoothing ottimale.

## 7. Quanto pesano le scelte di campionamento

### Giorni, eventi e pixel

I manifest contengono molte viste di pochi istanti meteorologici. Le giornate di inizio distinte risultano 62 per il training e 13 per il test, rispetto a 63 e 14 riportate nel documento. I giorni disponibili per la climatologia e quelli effettivamente rappresentati dalle clip sono conteggi diversi.

| Split | Clip | Date di inizio | Istanti iniziali | Clip con centro alpino |
|---|---:|---:|---:|---:|
| Train 2022 | 800 | 62 | 223 | 8 |
| Validation 2022 | 180 | 12 | 63 | 1 |
| Test 2022 | 114 | 9 | 39 | 2 |
| Test 2023 | 66 | 4 | 18 | 1 |

Nel test 2023 i conteggi sincroni ≥40 dBZ sono 2.082, 4.621, 6.320 e 41 dal 7 al 10 settembre. Due giornate raccolgono l’83,75% dei positivi. Nel test 2022 quattro giornate ne raccolgono il 94,2%. La validation e 114 clip di test condividono l’anno 2022 con il training. La separazione è temporale, solo una parte del test riguarda un altro anno.

La concentrazione è rilevante per interpretare il confronto radiometrico. Nel 2023 un singolo sistema esteso può contribuire all’AP con molti più pixel di diversi temporali isolati. Anche due crop distinti allo stesso istante possono osservare parti della stessa perturbazione. Una metrica aggregata descrive il risultato sul totale delle osservazioni. Una media per giornata darebbe invece lo stesso peso a giornate di attività molto diversa. Con sole quattro date nel gruppo 2023 è difficile distinguere un effetto dell’anno dalle caratteristiche dei singoli eventi.

### I negativi difficili come categoria di campionamento

Le quote 40/30/20/10 di v1 aumentano la disponibilità di esempi rari e di scene fredde senza convezione diffusa. Poiché la selezione usa sia informazioni satellitari sia radar, le frequenze così ottenute dipendono anche dal disegno del campione. Una probabilità stimata su questa distribuzione potrebbe essere diversa da quella osservata su un periodo continuo.

Lo [script di costruzione](../scripts/build_opera_seviri_dataset.py#L547) ricontrolla il minimo esatto dei positivi dopo lo screening. Per le altre classi resta l’assegnazione preliminare. Le soglie dei negativi difficili ammettono già una piccola attività residua.

| Regime di training v1 | Clip | Con almeno un pixel-frame ≥40 dBZ | Massimo per clip |
|---|---:|---:|---:|
| `convective_positive` | 320 | 320 | 8.410 |
| `hard_negative` | 240 | 178 | 89 |
| `stratiform_moderate` | 160 | 159 | 127 |
| `clear_low` | 80 | 5 | 11 |

Nel test 2023, 23 dei 24 casi classificati come negativi difficili contengono almeno un superamento. In validation una clip di questo gruppo arriva a 112 pixel-frame ≥40 dBZ. Il termine «negativo» può descrivere ragionevolmente una scena dominata da incudine passiva anche se una piccola regione contiene attività residua. Il problema interpretativo nascerebbe considerando automaticamente un falso allarme ogni segnalazione all’interno di quella scena. Le etichette puntuali di v1 consentono già di distinguere le due situazioni.

Il passaggio al primo frame futuro rende particolarmente interessante la distinzione fra stato iniziale ed evoluzione. Una clip quasi priva di echi intensi nella storia può diventare un esempio di sviluppo al tempo successivo. Simmetricamente, una clip selezionata per un nucleo intenso può descriverne il decadimento. Le categorie seguenti illustrano possibili letture della stessa sequenza, senza presupporre nuove quote di campionamento.

| Regime | Storia radar | Frame futuro |
|---|---|---|
| Possibile innesco | Eco assente o debole | Comparsa di un nucleo intenso |
| Persistenza | Nucleo intenso | Nucleo ancora intenso, anche spostato |
| Decadimento | Nucleo intenso | Indebolimento o scomparsa |
| Incudine passiva | Nube fredda, eco assente o debole | Nessun nucleo intenso osservato |
| Stratiforme | Precipitazione moderata diffusa | Precipitazione moderata diffusa |
| Sereno o nubi basse | Assenza di eco e di nube fredda significativa | Assenza di eco |

Queste interpretazioni dipendono dalla continuità della copertura e dalla possibilità di seguire il moto. L’entrata di una cella dal bordo può apparire come un innesco, e l’uscita come un decadimento. Il confronto con il radar passato avrebbe qui una funzione descrittiva, distinta dall’informazione satellitare disponibile per la previsione.

## 8. Interpretazione complessiva

La motivazione più forte a favore del target continuo originale è la gradualità con cui rappresenta la transizione dagli echi moderati a quelli intensi. Il massimo radar, la frazione di area sopra soglia e il campo smussato descrivono proprietà complementari. La loro utilità relativa dipende da quanto interessa rilevare un picco compatto rispetto a localizzare una regione convettiva estesa.

L’osservazione che incide maggiormente sull’interpretazione della v1 è la diversa disponibilità di queste misure. Una regione può avere un picco documentato e al tempo stesso informazioni insufficienti sull’estensione dell’eco. La decisione di escluderla da una media spaziale ha una motivazione statistica. La stessa esclusione, estesa alla verifica dei picchi puntuali, cambierebbe sensibilmente il fenomeno osservato.

Una lettura affiancata di DBZH nativa, QIND, stati di esclusione, copertura e intensità prima e dopo la gaussiana potrebbe distinguere tre situazioni che oggi appaiono simili in una mappa finale. Un nucleo può essere assente perché escluso dal controllo qualità, perché manca il supporto spaziale per la media oppure perché il suo contributo viene attenuato da echi deboli validi. I conteggi presentati quantificano la seconda situazione fra le celle già valide. Il peso relativo delle altre due rimane aperto. Anche l’eventuale disponibilità di un campo continuo locale accanto a quello smussato avrebbe soprattutto questo valore diagnostico.

Per il successivo confronto fra VideoMAE congelato, con decoder alimentato esclusivamente dalle feature dell’encoder, e una CNN indipendente sullo stesso cubo SEVIRI, la distinzione è sostanziale. Un vantaggio sui campi estesi potrebbe coesistere con una minore sensibilità ai picchi isolati. Le misure sincrone documentano un’associazione fra satellite e radar che rende plausibile il compito. Non stabiliscono ancora quanto di tale informazione resti disponibile al primo frame futuro, né quale rappresentazione del target favorisca il rilevamento della convezione profonda.

## Riferimenti per la riproduzione

- [Strategia originale e audit green100](OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY.md), [roadmap OPERA](ROADMAP_CLOUD_PRODUCTS_TO_OPERA.md) e [decoder sub-patch](SUBPATCH_3D_DECODER.md).
- [Costruzione del dataset](../scripts/build_opera_seviri_dataset.py), [QC e loader](../src/emma_gpm/opera_dataset.py), [lettura SEVIRI](../src/emma_gpm/seviri_clips.py) e [test OPERA](../tests/test_opera_dataset.py).
- [Protocollo v1](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/protocol.json), [riepilogo v1](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/dataset_summary.json) e [percorsi degli archivi](PATHS.md). I collegamenti al disco E richiedono l’archivio locale.
