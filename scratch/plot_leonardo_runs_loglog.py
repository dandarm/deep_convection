#!/usr/bin/env python3
"""Generate a standalone Log-Log comparison plot for the Leonardo VideoMAE-Base pretraining runs:
1. ddp_base_future_150_20261104 (131,072 clips, 150 epochs, calendar holdout validation)
2. ddp_spaced_iou020_base_future_250_20261110 (9,900 clips, 250 epochs, homogeneous validation)
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_131K = ROOT / "results" / "leonardo_checkpoints" / "ddp_base_future_150_20261104" / "loss_epochs.csv"
CSV_9K = ROOT / "results" / "leonardo_checkpoints" / "ddp_spaced_iou020_base_future_250_20261110" / "training" / "loss_epochs.csv"

OUT1 = ROOT / "results" / "leonardo_checkpoints" / "comparison_pretraining_losses_loglog.png"
OUT2 = ROOT / "results" / "local_probe_loki" / "comparison_pretraining_losses_loglog.png"

df_131k = pd.read_csv(CSV_131K)
df_9k = pd.read_csv(CSV_9K)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

# --- Subplot 1: Log-Log Loss (Epochs Log vs Loss Log) ---
# 131k Model
ax1.plot(df_131k['epoch'], df_131k['train_loss'], label='131k clip · Train Loss', color='#2563eb', linewidth=2.2, alpha=0.9)
ax1.plot(df_131k['epoch'], df_131k['validation_score'], label='131k clip · Val Loss (Calendar Holdout)', color='#38bdf8', linewidth=2.0, linestyle='--', alpha=0.9)

# 9.9k Model
ax1.plot(df_9k['epoch'], df_9k['train_loss'], label='9.9k clip · Train Loss', color='#059669', linewidth=2.2, alpha=0.9)
ax1.plot(df_9k['epoch'], df_9k['validation_score'], label='9.9k clip · Val Loss (Validation Omogenea)', color='#f97316', linewidth=2.0, linestyle='--', alpha=0.9)

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_title('Confronto Loss di Pretraining in Scala Log-Log\n(MSE Normalizzato a 7 Canali vs Epoche)', fontsize=12, fontweight='bold', pad=10)
ax1.set_xlabel('Epoca di Pretraining (Scala Log)', fontsize=11)
ax1.set_ylabel('Loss MSE (Scala Log)', fontsize=11)
ax1.grid(True, which="both", ls="-", alpha=0.25)
ax1.legend(fontsize=9.5, loc='upper right', framealpha=0.95)

# Annotations
ax1.annotate(f'131k Ep 150: {df_131k["train_loss"].iloc[-1]:.4f}', xy=(150, df_131k['train_loss'].iloc[-1]),
             xytext=(55, 0.012), arrowprops=dict(arrowstyle='->', color='#2563eb', lw=1.2), fontsize=8.5)
ax1.annotate(f'9.9k Ep 250: {df_9k["train_loss"].iloc[-1]:.4f}', xy=(250, df_9k['train_loss'].iloc[-1]),
             xytext=(90, 0.045), arrowprops=dict(arrowstyle='->', color='#059669', lw=1.2), fontsize=8.5)

# --- Subplot 2: Validation RMSE in Kelvin (Log-X scale) ---
ax2.plot(df_131k['epoch'], df_131k['validation_rmse_k'], label='131k clip (Calendar Holdout)', color='#0284c7', linewidth=2.4)
ax2.plot(df_9k['epoch'], df_9k['validation_rmse_k'], label='9.9k clip (Validation Omogenea)', color='#ea580c', linewidth=2.4)

min_rmse_131 = df_131k['validation_rmse_k'].min()
min_rmse_9k = df_9k['validation_rmse_k'].min()

ax2.axhline(min_rmse_131, color='#0284c7', linestyle=':', linewidth=1.3, alpha=0.7, label=f'Best 131k: {min_rmse_131:.2f} K (Ep {df_131k["validation_rmse_k"].idxmin()+1})')
ax2.axhline(min_rmse_9k, color='#ea580c', linestyle=':', linewidth=1.3, alpha=0.7, label=f'Best 9.9k: {min_rmse_9k:.2f} K (Ep {df_9k["validation_rmse_k"].idxmin()+1})')

ax2.set_xscale('log')
ax2.set_title('Errore Fisico di Validazione (RMSE Kelvin) in Scala Log-X\nEvidenza del Domain Shift tra Calendar e Spaced Split', fontsize=12, fontweight='bold', pad=10)
ax2.set_xlabel('Epoca di Pretraining (Scala Log)', fontsize=11)
ax2.set_ylabel('RMSE Temperatura di Brillanza (Kelvin)', fontsize=11)
ax2.grid(True, which="both", ls="-", alpha=0.25)
ax2.legend(fontsize=9.5, loc='upper right', framealpha=0.95)

# Callout on domain shift difference
ax2.annotate(f'Gap Domain Shift: +0.89 K\n(Mese non presente nel train)', xy=(100, 3.70), xytext=(20, 5.5),
             arrowprops=dict(arrowstyle='->', color='#0284c7', lw=1.3), fontsize=9, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#e0f2fe', edgecolor='#0284c7', alpha=0.9))

fig.suptitle('Confronto dei Modelli VideoMAE-Base Preaddestrati su Cineca Leonardo (4x A100 DDP)\nImpatto del Dataset Size (131.072 vs 9.900 clip) e della Distribuzione del Validation Set',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()

fig.savefig(OUT1, bbox_inches='tight')
fig.savefig(OUT2, bbox_inches='tight')
plt.close(fig)

print(f"Log-log comparison plot saved successfully to:\n  - {OUT1}\n  - {OUT2}")
