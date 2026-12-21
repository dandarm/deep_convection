# Da VideoMAE preaddestrato al campo continuo OPERA (`t₀` e `t₀ + 15 min`) — Versione migliorata

**21 dicembre 2026 · Integrazione delle correzioni fisiche, di perdita pesata e multi-orizzonte rispetto a [`OPERA_SEVIRI_CONTINUOUS_TRAINING.md`](OPERA_SEVIRI_CONTINUOUS_TRAINING.md)**

- **Documenti collegati:**
  - [Guida base campo continuo (`OPERA_SEVIRI_CONTINUOUS_TRAINING.md`)](OPERA_SEVIRI_CONTINUOUS_TRAINING.md)
  - [Strategia generale e Dataset v1 (`OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY.md`)](OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY.md)
  - [Analisi degli effetti di copertura (`OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY_analisi.md`)](OPERA_SEVIRI_FEASIBILITY_AND_STRATEGY_analisi.md)
  - [Nuova galleria di 24 esempi freschi del campo continuo (`t₀` e `t₀ + 15 min`)](file:///E:/Datasets/Deep_convection/processed/opera_seviri_dataset_v1_20261220/gallery_continuous/index.html)

---

## 1. Cosa integrava già la guida base e quali sei correzioni mancavano

Il documento [`OPERA_SEVIRI_CONTINUOUS_TRAINING.md`](OPERA_SEVIRI_CONTINUOUS_TRAINING.md) risolveva già quattro punti importanti emersi dall'analisi di v1:
1. abbandonava `soft_target` con `min_coverage = 0,75` (che escludeva il `47–67%` dei nuclei `≥ 40/50 dBZ`) passando direttamente alla riflettività continua in dBZ sul supporto `valid_mask` pieno;
2. passava una coda di 6 file H5 terminante a `t₀ + 15 min` per mantenere attivo il controllo offline *anti-stuck* (`n_t ≥ 4`) senza mai fornire radar in input al modello;
3. manteneva congelato l'encoder `VideoMAE` con normalizzazione globale unica `(global_mean_k, global_std_k)` del pretraining SSL e orientamento north-up / west-left;
4. usava `SubPatchFPN3D` sui blocchi `(3, 6, 9, 12)` senza skip dai pixel grezzi (`Modello A0`), affiancando metriche per giornata, `AP@40/50` e `FSS`.

Restavano però **sei limiti fisici e algoritmici concreti**, risolti in questa versione `_improved`:

| # | Limite nella guida base | Correzione integrata in `_improved` | Motivazione fisica e quantitativa |
|---:|---|---|---|
| **1** | **Taglio rigido `qi_min = 0,20`**, che scava ancora buchi ad anello dentro i sistemi convettivi continui | **`qi_min = 0,05` + peso morbido `w_qi = 0,5 + 0,5 · qi_mean`** (`1,0` sugli `undetect` validi); doppia maschera di validazione `QI > 0,05` e `QI > 0,20` | `OPERA DBZH` è già il **massimo della colonna verticale (`MaxZ`)**, mentre `QIND` penalizza la quota del fascio dal suolo (pensata per la pioggia a terra). Nella fascia `0,05 < QI ≤ 0,20` gli echi `≥ 40 dBZ` hanno `IR_108` mediano **`242,0 K`** (più freddo e pulito di `QI > 0,5`, `248,5 K`). |
| **2** | **`HuberLoss` non pesata** su box da ~1.000 km dove `> 92%` dei pixel validi vale `0 dBZ` (`undetect`) | **Peso continuo d'intensità `w_int(Z) = 1 + 4 · clip((Z − 20)/25, 0, 1)²`** moltiplicato per `w_qi` | Senza peso d'intensità il gradiente è dominato dal fondo a zero e schiaccia i picchi rari (`40–60 dBZ`, `< 0,5%` della scena) verso `15–25 dBZ`. Il peso sale dolcemente da `1×` (`≤ 20 dBZ`) a `5×` (`≥ 45 dBZ`) senza soglie binarie. |
| **3** | **Solo `z_max_dbz`**, che assegna lo stesso valore a uno speckle isolato da 2 km e a un nucleo esteso `3×3` | **Target continuo a 2 canali `(z_max_dbz, z_mean_dbz)`** in `[0, 65] dBZ` (ora esposto nativamente da `build_clip_opera_targets`) | `z_max_dbz` cattura l'intensità di picco del core; `z_mean_dbz` (media su `[0, 75] dBZ` dei sotto-pixel validi, `0` su `undetect`) misura l'estensione/energia sull'intera impronta SEVIRI. |
| **4** | **Solo orizzonte futuro `t₀ + 15 min`**, che mescola errore di decodifica radiometrica ed errore di avvezione | **Uscita congiunta a due orizzonti `[t₀, t₀ + 15 min]`** `(B, 2, 2, 224, 224)` dallo stesso tensore FPN `(B, 48, 16, 112, 112)` | Permette di separare in ogni epoca quanto l'encoder SSL sa **localizzare la convezione a `t₀`** (diagnosi sincrona) rispetto a quanto riesce ad **anticiparne moto, innesco e decadimento a `+15 min`**. |
| **5** | **`Conv3d + PixelShuffle(2)` senza init ICNR** e nessuna opzione per la parallasse di vista | **Inizializzazione `_icnr_init_conv3d(..., factor=4)`** sulle teste sub-patch + flag opzionale **`USE_VIEW_GEOM=0/1`** (solo decoder) | Evita gli artefatti a scacchiera `2×2` all'avvio del training; `USE_VIEW_GEOM=1` inietta `geom_4ch` (`dp_y, dp_x, lat_norm, cos_zenith`) **solo nella testa finale del decoder** per separare la parallasse deterministica (`2,6–3,3 px` a 12 km) dal moto reale della cella (`A0_pure` vs `A0_geom`). |
| **6** | **Distribuzione del target futuro `t₀ + 15 min` non ancora misurata** | **Audit completo misurato sulle 360 clip di `Validation + Test`** (Sezione 2) | Quantifica copertura reale, assenza di clip vuote (`0 / 360`) e impatto di `QI > 0,05` vs `QI > 0,20` sulle transizioni di innesco/decadimento. |

---

## 2. Verifica quantitativa del target continuo futuro `t₀ + 15 min` (360 clip Val + Test)

La tabella seguente misura direttamente sui file H5 ODYSSEY a `end_time + 15 min` (finestra effettiva di acquisizione `[t₀ + 5, t₀ + 20 min]`) la copertura e la distribuzione di `z_max_dbz` su tutte le **360 clip** di `Validation` (180) + `Test` (180), confrontando `qi_min = 0,20` con `qi_min = 0,05` (sempre dopo mappa climatologica di clutter *train-only*, taglio `> 75 dBZ` e copertura sub-pixel `≥ 0,5`):

| Soglia `qi_min` a `t₀ + 15 min` | Clip senza pixel validi | Copertura valida media | Pixel `Z > 0 dBZ` | Pixel `Z ≥ 35 dBZ` | Pixel `Z ≥ 40 dBZ` | Pixel `Z ≥ 50 dBZ` | Transizioni (`innesco / persistenza / decadimento / quiete`)* |
|---|---:|---:|---:|---:|---:|---:|---|
| `qi_min = 0,20` *(guida base)* | `0 / 360` | `71,60%` (`12,93M`) | `463.893` (`3,59%`) | `66.782` (`0,516%`) | `33.441` (`0,259%`) | `5.762` (`0,045%`) | `11 / 170 / 42 / 137` |
| **`qi_min = 0,05` *(`_improved`)*** | **`0 / 360`** | **`74,51%` (`13,46M`)** | **`1.022.722` (`7,60%`)** | **`131.564` (`0,977%`)** | **`63.583` (`0,472%`)** | **`10.295` (`0,077%`)** | **`34 / 190 / 22 / 114`** |

*\*Definite confrontando storia `pos40_px ≥ 30` sui 6 frame sincroni contro futuro `p40 ≥ 10` a `t₀ + 15 min`.*

**Risultato fisico cruciale:** abbassare la soglia di esclusione da `0,20` a `0,05` (mantenendo invariato il QC di clutter e pesando la loss con `w_qi`) **raddoppia il campo continuo precipitante (`+120%` su `Z > 0`, `+90%` su `Z ≥ 40 dBZ`)**, **triplica gli episodi di innesco osservabili (`34` vs `11`)** e **dimezza i falsi decadimenti (`22` vs `42`)** che a `QI > 0,20` erano causati semplicemente dall'ingresso della cella in un anello di distanza radar con `0,05 < QI ≤ 0,20`.

---

## 3. Passo eseguibile autonomo (`t₀` + `t₀ + 15 min`, loss continua pesata, ICNR)

Come nella guida base, il blocco Python seguente è interamente autonomo una volta definite `VIDEOMAE_SOURCE`, `SSL_STATS`, `OPERA_DATASET`, `SEVIRI_ROOT`, `OPERA_ROOT` (e opzionalmente `USE_VIEW_GEOM=1` per attivare il conditioning di parallasse nel solo decoder). Su Linux:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
awk '/^```python$/{p=1; next} /^```$/{p=0} p' docs/OPERA_SEVIRI_CONTINUOUS_TRAINING_improved.md | python -
```

I **7 file radar** passati a `build_clip_opera_targets` coprono `[t₀ − 75m, ..., t₀, t₀ + 15m]`: i primi 5 servono al controllo temporale *anti-stuck* (`n_t = 7 ≥ 4`), l'indice `-2` fornisce il target sincrono a **`t₀`** e l'indice `-1` fornisce il target futuro a **`t₀ + 15 min`**.

```python
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch import nn
from torch.nn import functional as F
from emma_gpm.opera_dataset import build_clip_opera_targets, precompute_crop_opera_subgrid
from emma_gpm.seviri_clips import SeviriZarrClipReader
from emma_gpm.subpatch_probe import SubPatchFPN3D, _icnr_init_conv3d
from emma_gpm.three_head_model import make_encoder

torch.manual_seed(42)
torch.set_num_threads(4)
use_view_geom = os.environ.get("USE_VIEW_GEOM", "0") == "1"

root = Path(os.environ["OPERA_DATASET"])
source = Path(os.environ["VIDEOMAE_SOURCE"])
protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
stats = json.loads(Path(os.environ["SSL_STATS"]).read_text(encoding="utf-8"))
assert stats["channels"] == protocol["channels"]

row = pd.read_csv(root / "manifests/train.csv").iloc[0]
start, t0 = pd.Timestamp(row.start_time), pd.Timestamp(row.end_time)
assert t0 - start == pd.Timedelta(minutes=75)
future = t0 + pd.Timedelta(minutes=15)

seviri = Path(os.environ["SEVIRI_ROOT"])
reader = SeviriZarrClipReader(seviri, num_frames=16, cadence_minutes=5, crop_size=224)
try:
    clip = reader.load(
        row.start_time,
        origin_y=int(row.origin_y_native),
        origin_x=int(row.origin_x_native),
        global_mean=stats["global_mean_k"],
        global_std=stats["global_std_k"],
    )
finally:
    reader.close()
assert clip.shape == (16, 7, 224, 224) and np.isfinite(clip).all()

with xr.open_zarr(seviri / start.strftime("%Y/%Y%m%d.zarr"), consolidated=True) as day:
    wkt = str(day.attrs["projection_wkt"])
x, y = int(row.x_wl0), int(row.y_nu0)
with np.load(root / "view_geometry.npz") as g:
    grid = precompute_crop_opera_subgrid(
        g["x_wl"][x : x + 224], g["y_nu"][y : y + 224], wkt, subgrid=3, halo_px=20
    )
    geom_crop = torch.from_numpy(np.asarray(g["geom_4ch"][:, y : y + 224, x : x + 224], dtype=np.float32))[None]

# 7-step radar window [t0-75m .. t0, t0+15m]: enables anti-stuck QC and extracts both t0 (-2) and t0+15m (-1)
times = pd.date_range(start=start, end=future, freq="15min")
assert len(times) == 7
paths = [
    Path(os.environ["OPERA_ROOT"]) / t.strftime("%Y/%m/%d/OPERA/COMP/OPERA@%Y%m%dT%H%M@0@DBZH_QIND.h5")
    for t in times
]
assert all(p.is_file() for p in paths), paths
with np.load(root / "clutter_map_train_only.npz") as c:
    radar = build_clip_opera_targets(
        paths, grid, clutter_mask_full=c["clutter_mask"], qi_min=0.05, valid_frac_min=0.5
    )

# Dual-horizon [t0, t0+15m] x dual-statistic [z_max_dbz, z_mean_dbz] continuous targets in [0, 1] (0..65 dBZ)
z_max_pair = torch.from_numpy(radar["z_max_dbz"][-2:].astype(np.float32))[None]    # (1, 2, 224, 224)
z_mean_pair = torch.from_numpy(radar["z_mean_dbz"][-2:].astype(np.float32))[None]  # (1, 2, 224, 224)
qi_pair = torch.from_numpy(radar["qi_mean"][-2:].astype(np.float32))[None]         # (1, 2, 224, 224)
valid_pair = (
    torch.from_numpy(radar["valid_mask"][-2:])[None]
    & torch.isfinite(z_max_pair)
    & torch.isfinite(z_mean_pair)
)
assert valid_pair.any()

target = torch.stack(
    [
        torch.nan_to_num(z_max_pair, nan=0.0).clamp(0.0, 65.0) / 65.0,
        torch.nan_to_num(z_mean_pair, nan=0.0).clamp(0.0, 65.0) / 65.0,
    ],
    dim=2,
)  # (B=1, H_t=2 [t0, t0+15m], C_z=2 [z_max, z_mean], 224, 224)

# Smooth quality x intensity weights (no hard threshold holes, prevents zero-collapse on 92% clear pixels)
w_qi = 0.5 + 0.5 * torch.nan_to_num(qi_pair, nan=0.0).clamp(0.0, 1.0)
w_int = 1.0 + 4.0 * ((torch.nan_to_num(z_max_pair, nan=0.0) - 20.0) / 25.0).clamp(0.0, 1.0).pow(2)
pixel_weight = (w_qi * w_int).unsqueeze(2).expand_as(target)


class ContinuousDualHorizonProbe(nn.Module):
    """Frozen-feature SubPatchFPN3D + ICNR PixelShuffle heads for t0 and t0+15m continuous DBZH."""

    def __init__(self, hidden_size: int, out_channels: int = 48, use_geom: bool = False):
        super().__init__()
        self.fpn = SubPatchFPN3D(hidden_size, out_channels=out_channels)
        self.use_geom = use_geom
        in_ch = out_channels + (8 if use_geom else 0)
        if use_geom:
            self.geom_proj = nn.Sequential(
                nn.Conv2d(4, 8, kernel_size=3, padding=1, stride=2, bias=False),
                nn.GroupNorm(4, 8),
                nn.GELU(),
            )
        # Synchronous t0 head uses the last 4 decoded frames (20 min ending at t0);
        # Future t0+15m head integrates all 16 decoded frames (75 min trajectory).
        self.head_t0 = nn.Conv3d(in_ch, 2 * 4, kernel_size=(4, 1, 1))
        self.head_fut = nn.Conv3d(in_ch, 2 * 4, kernel_size=(16, 1, 1))
        _icnr_init_conv3d(self.head_t0, factor=4)
        _icnr_init_conv3d(self.head_fut, factor=4)
        self.ps = nn.PixelShuffle(2)

    def forward(self, features: list[torch.Tensor], view_geom: torch.Tensor | None = None) -> torch.Tensor:
        x = self.fpn(features)  # (B, 48, 16, 112, 112)
        if self.use_geom:
            if view_geom is None:
                raise ValueError("view_geom required when use_geom=True")
            g = self.geom_proj(view_geom).unsqueeze(2).expand(-1, -1, x.shape[2], -1, -1)
            x = torch.cat([x, g], dim=1)
        p_t0 = self.ps(self.head_t0(x[:, :, -4:]).squeeze(2))  # (B, 2, 224, 224)
        p_fut = self.ps(self.head_fut(x).squeeze(2))            # (B, 2, 224, 224)
        return torch.stack([p_t0, p_fut], dim=1)                # (B, 2, 2, 224, 224)


encoder, provenance = make_encoder(str(source), kind="pretrained")
encoder.requires_grad_(False).eval()
cfg = encoder.config
assert (cfg.num_channels, cfg.num_frames, cfg.tubelet_size, cfg.patch_size) == (7, 16, 2, 16)
with torch.no_grad():
    states = encoder(torch.as_tensor(clip, dtype=torch.float32)[None], output_hidden_states=True).hidden_states
    features = [
        states[i].reshape(1, 8, 14, 14, cfg.hidden_size).permute(0, 4, 1, 2, 3).contiguous()
        for i in (3, 6, 9, 12)
    ]

decoder = ContinuousDualHorizonProbe(cfg.hidden_size, out_channels=48, use_geom=use_view_geom)
optimizer = torch.optim.AdamW(decoder.parameters(), lr=3e-4, weight_decay=0.05)
optimizer.zero_grad(set_to_none=True)

pred = decoder(features, view_geom=geom_crop if use_view_geom else None)
assert pred.shape == target.shape == (1, 2, 2, 224, 224)

mask4 = valid_pair.unsqueeze(2).expand_as(target)
# Weight future t0+15m horizon 0.6 and synchronous t0 auxiliary horizon 0.4
h_weights = torch.tensor([0.4, 0.6], dtype=pred.dtype, device=pred.device).view(1, 2, 1, 1, 1)
w_tot = (pixel_weight * h_weights)[mask4]
raw_huber = F.huber_loss(pred[mask4], target[mask4], reduction="none", delta=5.0 / 65.0)
loss = (raw_huber * w_tot).sum() / w_tot.sum().clamp_min(1e-6)
assert torch.isfinite(loss)

loss.backward()
assert all(p.grad is None for p in encoder.parameters())
norm = nn.utils.clip_grad_norm_(decoder.parameters(), 1.0, error_if_nonfinite=True)
assert norm > 0
optimizer.step()
print(
    row.clip_id,
    f"future={future}",
    f"use_geom={use_view_geom}",
    f"valid_fut={int(valid_pair[0, 1].sum())}",
    f"p40_t0={int((valid_pair[0, 0] & (z_max_pair[0, 0] >= 40)).sum())}",
    f"p40_fut={int((valid_pair[0, 1] & (z_max_pair[0, 1] >= 40)).sum())}",
    f"loss={loss.item():.5f}",
)
```

> **Nota tecnica sull'autograd di PyTorch con maschere e `NaN`:** indicizzare sempre `pred[mask4]` e `target[mask4]` **prima** di chiamare `F.huber_loss(..., reduction="none")` (e sanificare con `nan_to_num` i tensori usati nei pesi). Se si calcolasse `F.huber_loss(pred, target)` sull'intero tensore contenente `NaN` nelle celle non valide per poi mascherare dopo, il passo `backward()` propagherebbe `0 * NaN = NaN` nei gradienti del decoder.

---

## 4. Protocollo multi-epoca, materializzazione offline e verifica

1. **Materializzazione offline dei target continui (`v1_continuous_plus15m`):**
   - Precalcolare una sola volta per tutte le `1.160` clip (`800` train / `180` val / `180` test) un file `.npz` leggero con gli ultimi due step della finestra da 7 compositi (`[-2]` = `t₀`, `[-1]` = `t₀ + 15 min`) a `qi_min = 0,05`: `z_max_dbz` `(2, 224, 224) float16`, `z_mean_dbz` `(2, 224, 224) float16`, `qi_mean` `(2, 224, 224) float16`, `valid_mask` `(2, 224, 224) bool`, `status` `(2, 224, 224) uint8`.
   - Poiché `qi_mean` e `status` sono salvati, la validazione può riportare in un solo passaggio le metriche sia sul **campo continuo completo (`QI > 0,05`)** sia sul **sottoinsieme ad alta confidenza (`qi_mean > 0,20` o `> 0,50`)**.
2. **Controlli scientifici minimi nel ciclo completo:**
   - **`A0_pure` (`USE_VIEW_GEOM=0`) vs `A0_geom` (`USE_VIEW_GEOM=1`)** con encoder congelato, più controllo `Random` (`make_encoder(..., kind="random")`) e baseline CNN locale `C0` sullo stesso cubo `16×7×224×224`.
   - **Baseline fisiche obbligatorie a `t₀ + 15 min`:** (i) predittore radiometrico statico `−IR_108(t₀)` e `BTD(t₀)` valutati direttamente contro `z_max_dbz(t₀ + 15 min)` per `AP@40/50`; (ii) confronto interno `skill(t₀)` vs `skill(t₀ + 15 min)` prodotto dalle due teste del medesimo modello per quantificare la perdita dovuta ai 15 minuti di evoluzione/avvezione.
   - **Metriche stratificate per intensità e per giornata:**
     - `MAE` / `RMSE` in dBZ separatamente nelle fasce `[0–15)`, `[15–35)`, `[35–45)`, `≥ 45 dBZ` (verifica diretta che il peso `w_int` eviti la sottostima dei nuclei intensi);
     - `AP` tie-grouped e `FSS` (`5, 15, 25 km`) alle soglie derivate `z_max_dbz ≥ 35, 40, 50 dBZ` sia globali, sia dentro le nubi fredde (`IR_108(t₀) < 235 K`), sia **mediate per giornata**;
     - verifica specifica sulle **`34` clip di innesco** (`hist < 30 px` → `fut ≥ 10 px` a `≥ 40 dBZ`) e sulle **`22` clip di decadimento** identificate in Sezione 2.
3. **Prospettiva verso la colonna verticale 3D completa:**
   - Ricordare sempre nell'interpretazione fisica che `OPERA DBZH` è già il **`MaxZ` dell'intera colonna verticale** (e dal 2024 la linea operativa **CIRRUS** lo fornisce a **`1 km / 5 min`**, sincronizzabile su tutti i 16 frame SEVIRI). Per disambiguare la quota dell'eco (es. *bright band* bassa vs nucleo di graupel a `7–11 km`), il passo successivo naturale è affiancare una testa ausiliaria sui profili verticali 3D `GPM DPR` (`2A.GPM.DPR`, 176 livelli da 125 m) o sui volumi polari nazionali 3D (`DWD` / `MeteoSwiss`).
