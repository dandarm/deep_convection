#!/usr/bin/env python3
"""Generate a publication-grade plot of the Leonardo VideoMAE-Base 250-epoch pretraining loss."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "leonardo_checkpoints" / "ddp_spaced_iou020_base_future_250_20261110" / "training" / "loss_epochs.csv"
OUT_PATH1 = ROOT / "results" / "leonardo_checkpoints" / "ddp_spaced_iou020_base_future_250_20261110" / "training" / "pretraining_loss_250ep.png"
OUT_PATH2 = ROOT / "results" / "local_probe_loki" / "pretraining_loss_250ep.png"

df = pd.read_csv(CSV_PATH)

epochs = df['epoch'].values
train_loss = df['train_loss'].values
val_loss = df['validation_score'].values
val_rmse = df['validation_rmse_k'].values

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

# --- Subplot 1: MSE Loss (Train vs Val) ---
ax1.plot(epochs, train_loss, label='Train MSE Loss', color='#2563eb', linewidth=2, alpha=0.9)
ax1.plot(epochs, val_loss, label='Validation MSE Loss', color='#ea580c', linewidth=2, linestyle='--', alpha=0.9)
ax1.set_title('VideoMAE-Base Pretraining Loss (7 Canali SEVIRI)', fontsize=12, fontweight='bold', pad=10)
ax1.set_xlabel('Epoca di Pretraining', fontsize=11)
ax1.set_ylabel('Mean Squared Error (Normalizzato)', fontsize=11)
ax1.set_yscale('log')
ax1.grid(True, which="both", ls="-", alpha=0.25)
ax1.legend(fontsize=10, loc='upper right')

# Inset zoom on epochs 20 to 250
axins = ax1.inset_axes([0.38, 0.38, 0.55, 0.45])
axins.plot(epochs[19:], train_loss[19:], color='#2563eb', linewidth=1.5, alpha=0.85)
axins.plot(epochs[19:], val_loss[19:], color='#ea580c', linewidth=1.5, linestyle='--', alpha=0.85)
axins.set_title('Dettaglio Epoche 20–250 (scala lineare)', fontsize=8.5, pad=3)
axins.grid(True, linestyle=':', alpha=0.3)
axins.tick_params(labelsize=8)

# Annotazione epoche chiave
ax1.annotate(f'Ep 1: {train_loss[0]:.3f}', xy=(1, train_loss[0]), xytext=(12, train_loss[0]*0.5),
             arrowprops=dict(arrowstyle='->', color='#2563eb', lw=1.2), fontsize=9)
ax1.annotate(f'Ep 250: {train_loss[-1]:.4f}', xy=(250, train_loss[-1]), xytext=(170, train_loss[-1]*2.5),
             arrowprops=dict(arrowstyle='->', color='#2563eb', lw=1.2), fontsize=9)

# --- Subplot 2: Validation RMSE in Kelvin ---
ax2.plot(epochs, val_rmse, label='Validation RMSE (K)', color='#059669', linewidth=2.2)
min_rmse = np.min(val_rmse)
min_ep = epochs[np.argmin(val_rmse)]
ax2.axhline(min_rmse, color='#dc2626', linestyle=':', linewidth=1.4, label=f'Minimo: {min_rmse:.2f} K (Ep {min_ep})')

ax2.set_title('Errore Fisico di Validazione su SEVIRI (Kelvin)', fontsize=12, fontweight='bold', pad=10)
ax2.set_xlabel('Epoca di Pretraining', fontsize=11)
ax2.set_ylabel('RMSE di Temperatura di Brillanza (K)', fontsize=11)
ax2.grid(True, which="both", ls="-", alpha=0.25)
ax2.legend(fontsize=10, loc='upper right')

ax2.annotate(f'Ep 1: {val_rmse[0]:.1f} K', xy=(1, val_rmse[0]), xytext=(20, val_rmse[0]-1.5),
             arrowprops=dict(arrowstyle='->', color='#059669', lw=1.2), fontsize=9)
ax2.annotate(f'Best: {min_rmse:.2f} K (Ep {min_ep})', xy=(min_ep, min_rmse), xytext=(min_ep-80, min_rmse+3.0),
             arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.2), fontsize=9.5, fontweight='bold')

fig.suptitle('Pretraining Self-Supervised VideoMAE-Base su Cineca Leonardo (4x A100 DDP, 250 Epoche)\nArchitettura: 12 layer, D=768, 7 canali SEVIRI (From Scratch) · Obiettivo: Future Prediction',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()

fig.savefig(OUT_PATH1, bbox_inches='tight')
fig.savefig(OUT_PATH2, bbox_inches='tight')
plt.close(fig)

print(f"Grafico salvato con successo in:\n  - {OUT_PATH1}\n  - {OUT_PATH2}")
