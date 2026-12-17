# Training SSL: snapshot per ambiente

Queste raccolte contengono figure selezionate e dati numerici versionati per
consultare i training anche su macchine prive dei dataset e dei checkpoint.
Il nome dell'ambiente identifica il luogo dell'export; la provenienza dei
singoli training e la popolazione di validation restano distinte.

| Ambiente | Snapshot | Contenuto |
|---|---|---|
| ewc | [2026-12-09: loss SSL](ewc/2026-12-09_ssl/README.md) | MVM, Future, Joint, Residual; Small/Base; griglia storica e report Leonardo |

Le immagini di questa raccolta sono versionate su richiesta esplicita.
I risultati ordinari sotto `results/`, i notebook eseguiti, i checkpoint e i
prodotti satellitari rimangono esclusi da Git. Per aggiungere altri snapshot,
usare una nuova directory datata sotto il relativo ambiente e conservarne
CSV, inventario dei run e checksum insieme alle figure.
