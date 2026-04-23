"""
ONNX export and STM32CubeAI validation bundle generator.

Loads the best checkpoint produced by train.py and writes:
  models/keyword_v2.onnx        - raw export
  models/keyword_v2_fixed.onnx  - Reshape-patched for STM32CubeAI
  validation/xcube_val_bundle_onehot_fulltest.npz  - CubeAI validation inputs/outputs

Usage:
    python src/export.py

Notes on compatibility:
  - Exported with opset 13 via the legacy TorchScript exporter (dynamo=False).
    STM32CubeAI X-CUBE-AI supports opset up to ~13; the new PyTorch 2.x dynamo
    exporter silently upgrades to opset 18, which breaks CubeAI inference.
  - Validation inputs are saved as (N, C, H, W) = (N, 3, 13, 98) to match the
    ONNX model's expected input shape exactly. For single-channel models the
    layout is identical whether channels-first or channels-last, but with 3
    channels the memory ordering matters and must match.
"""

import io, sys
# Force UTF-8 so that ONNX exporter progress messages (which contain emoji)
# don't crash on Windows cp1252 terminals.
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import onnx

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOTEBOOKS   = Path(__file__).parent.parent
MODEL_DIR   = NOTEBOOKS / "models"
CACHE_DIR   = NOTEBOOKS / "cache"
VAL_DIR     = NOTEBOOKS / "validation"

MODEL_DIR.mkdir(exist_ok=True)
VAL_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Model definition (must match train.py exactly)
# ---------------------------------------------------------------------------
IN_CHANNELS = 3
NUM_CLASSES  = 6
CLASS_NAMES  = ["up", "down", "left", "right", "unknown", "silence"]
N_MFCC       = 13
TIME_FRAMES  = 98


class KeywordCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),          nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1),          nn.BatchNorm2d(48), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48, 32), nn.ReLU(),
            nn.Linear(32, NUM_CLASSES),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# ---------------------------------------------------------------------------
# Load checkpoint
# ---------------------------------------------------------------------------
model = KeywordCNN()
ckpt  = MODEL_DIR / "keyword_v2_best.pt"
model.load_state_dict(torch.load(ckpt, map_location="cpu"))
model.eval()
print(f"Loaded {ckpt.name}  ({sum(p.numel() for p in model.parameters()):,} parameters)")

# ---------------------------------------------------------------------------
# Size report (mirrors the output from train.py for quick reference)
# ---------------------------------------------------------------------------
dummy    = torch.zeros(1, IN_CHANNELS, N_MFCC, TIME_FRAMES)
max_b    = 0; max_name = ""
hooks    = []

def hk(name):
    def fn(m, i, o):
        global max_b, max_name
        if hasattr(o, "numel") and (b := o.numel() * 4) > max_b:
            max_b, max_name = b, name
    return fn

for n, m in model.named_modules():
    if n: hooks.append(m.register_forward_hook(hk(n)))

with torch.no_grad():
    out = model(dummy)
for h in hooks: h.remove()

p   = sum(x.numel() for x in model.parameters())
ram = dummy.numel() * 4 + max_b + out.numel() * 4
print(f"\n=== size analysis ===")
print(f"  Parameters       : {p:,}")
print(f"  Weights (fp32)   : {p*4/1024:.1f} KB")
print(f"  Weights (int8)   : {p/1024:.1f} KB")
print(f"  Input buffer     : {dummy.numel()*4/1024:.1f} KB")
print(f"  Largest activ.   : {max_name}  ({max_b/1024:.1f} KB)")
print(f"  Rough RAM        : {ram/1024:.1f} KB")
print(f"  Approx MCU (/ 2) : {ram/2/1024:.1f} KB")

# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------
raw_path   = MODEL_DIR / "keyword_v2.onnx"
fixed_path = MODEL_DIR / "keyword_v2_fixed.onnx"

# dynamo=False forces the legacy TorchScript-based exporter which honours
# opset_version=13. The new dynamo exporter (default in PyTorch 2.x) silently
# upgrades to opset 18, which STM32CubeAI X-CUBE-AI does not support.
torch.onnx.export(
    model, dummy, str(raw_path),
    input_names=["input"], output_names=["output"],
    opset_version=13,
    dynamo=False,
    verbose=False,
)
print(f"\nONNX raw   : {raw_path.stat().st_size/1024:.1f} KB")

# Some older runtimes reject Reshape nodes with allowzero != 0.
onnx_mdl = onnx.load(str(raw_path))
patched  = 0
for node in onnx_mdl.graph.node:
    if node.op_type == "Reshape":
        for attr in node.attribute:
            if attr.name == "allowzero" and attr.i != 0:
                attr.i = 0; patched += 1
onnx.save(onnx_mdl, str(fixed_path))
print(f"ONNX fixed : {fixed_path.stat().st_size/1024:.1f} KB  ({patched} Reshape node(s) patched)")

# ---------------------------------------------------------------------------
# STM32CubeAI validation bundle
# ---------------------------------------------------------------------------
# CubeAI compares NPZ inputs against the ONNX model's declared input shape.
# Input shape in ONNX: (1, 3, 13, 98) → per-sample shape (3, 13, 98).
# We save the bundle as (N, 3, 13, 98) so CubeAI can feed each sample directly
# without any transposition — avoiding the format mismatch that caused all
# samples to be predicted as silence when saved as (N, 13, 98, 3).
cache  = np.load(CACHE_DIR / "test.npz")
feats  = cache["feats"].astype(np.float32)    # (N, 3, 13, 98)  channels-first
labels = cache["labels"].astype(np.int64)     # (N,)

Y_onehot = np.zeros((len(labels), NUM_CLASSES), dtype=np.float32)
Y_onehot[np.arange(len(labels)), labels] = 1.0

np.savez(VAL_DIR / "xcube_val_bundle_onehot_fulltest.npz",
         inputs=feats, outputs=Y_onehot)
print(f"\nValidation bundle: inputs {feats.shape}, outputs {Y_onehot.shape}")
print(f"Saved -> {VAL_DIR}")
print("\nDone.")
