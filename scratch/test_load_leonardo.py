import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path("src").resolve()))

from emma_gpm.three_head_model import make_encoder

source_path = Path("results/leonardo_checkpoints/ddp_spaced_iou020_base_future_250_20261110/training")
print(f"Testing make_encoder with source: {source_path.resolve()}")

encoder, prov = make_encoder(str(source_path), kind="pretrained")
print("Provenance:")
for k, v in prov.items():
    print(f"  {k}: {v}")

print("Encoder config:")
print(f"  hidden_size: {encoder.config.hidden_size}")
print(f"  num_hidden_layers: {encoder.config.num_hidden_layers}")
print(f"  num_attention_heads: {encoder.config.num_attention_heads}")
print(f"  num_channels: {encoder.config.num_channels}")
print(f"  num_frames: {encoder.config.num_frames}")

x = torch.randn(1, 16, 7, 224, 224)
print(f"Input shape: {x.shape}")
with torch.no_grad():
    out = encoder(x, output_hidden_states=True)

print("Output last_hidden_state shape:", out.last_hidden_state.shape)
print("Number of hidden states:", len(out.hidden_states))
for i, h in enumerate(out.hidden_states):
    print(f"  Layer {i}: {h.shape}")

print("ALL CHECKS PASSED SUCCESSFULLY!")
