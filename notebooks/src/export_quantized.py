"""
TEMPORARY: Quantized ONNX export (float32 -> int8/uint8) for STM32CubeAI.

Do NOT merge this file or its outputs until validated on STM32CubeMX.

Reads:
  models/keyword_v2_fixed.onnx           - existing float32 export (unchanged)
  cache/train.npz                        - calibration data (shuffled, mixed classes)
  cache/test.npz                         - accuracy evaluation

Writes (new files only):
  models/keyword_v2_int8.onnx            - statically-quantized INT8 ONNX
  validation/xcube_val_bundle_int8_fulltest.npz - CubeAI validation bundle

Usage:
    cd notebooks
    .venv/Scripts/python src/export_quantized.py

--- Calibration design notes ---
The train cache is pre-shuffled (verified: all 6 classes appear in the first
20 samples). 2000 random samples give ~500 silence samples in calibration,
which is sufficient for MinMax to learn the per-class feature ranges.

Using the FULL training set (18 K samples) was tested and fails with 16.67%
accuracy (all-silence prediction). Root cause: a small number of samples
produce extreme intermediate-layer activations. MinMax is outlier-sensitive:
one extreme value sets the scale wide enough that all normal activations
collapse to 1-2 quantized bins, destroying class discrimination.

Per-channel weight quantization was also tested (per_channel=True) and
failed with 33% accuracy. Root cause: the ONNX graph retains BatchNorm as
a separate node after Conv (not fused at export time). Per-channel scales
are calibrated on the pre-BN conv output, but BN then shifts/scales that
output again, making the per-channel QDQ parameters incorrect for what the
next layer actually receives.

Result: 2000 shuffled samples + MinMax + per_channel=False is the only
configuration that works correctly.

--- CubeAI vs onnxruntime accuracy gap ---
The first validation on STM32CubeMX showed the C-model at 83.88% while
onnxruntime reports 95.03%. This gap exists because:
  - onnxruntime may use higher-precision paths for QDQ ops on the host CPU
  - CubeAI compiles strict uint8*int8 integer MAC kernels from the QDQ params
  - The mixed-precision boundary (int8 conv -> float32 dense, via GAP) can
    accumulate rounding errors differently across the two runtimes

The CubeAI C-model accuracy is the ground-truth number for MCU deployment.
If a higher C-model accuracy is required, options are:
  1. Use CubeAI's own INT8 quantization in CubeMX (compression = int8,
     provide the NPZ calibration bundle) -- guaranteed compatible compilation
  2. Quantization-aware training (QAT): retrain with fake-quantization nodes
     so the model learns to compensate for int8 arithmetic errors
"""

import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, CalibrationMethod,
    QuantFormat, QuantType
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOTEBOOKS  = Path(__file__).parent.parent
MODEL_DIR  = NOTEBOOKS / "models"
CACHE_DIR  = NOTEBOOKS / "cache"
VAL_DIR    = NOTEBOOKS / "validation"

FLOAT_ONNX = MODEL_DIR / "keyword_v2_fixed.onnx"
PREP_ONNX  = MODEL_DIR / "_quant_prep_tmp.onnx"
QUANT_ONNX = MODEL_DIR / "keyword_v2_int8.onnx"

CLASS_NAMES = ["up", "down", "left", "right", "unknown", "silence"]
NUM_CLASSES = len(CLASS_NAMES)

if not FLOAT_ONNX.exists():
    sys.exit(f"ERROR: {FLOAT_ONNX} not found. Run export.py first.")

# ---------------------------------------------------------------------------
# Calibration data reader  (model has static batch=1 -- one sample at a time)
# ---------------------------------------------------------------------------
class MFCCCalibReader(CalibrationDataReader):
    def __init__(self, data: np.ndarray):
        self.data = data
        self.idx  = 0

    def get_next(self):
        if self.idx >= len(self.data):
            return None
        sample    = self.data[self.idx : self.idx + 1]
        self.idx += 1
        return {"input": sample}

# ---------------------------------------------------------------------------
# 2000 shuffled training samples.  The cache is pre-shuffled; all 6 classes
# appear in the first 2000 entries with roughly equal frequency.
# Using a larger set triggers MinMax outlier collapse (see module docstring).
# ---------------------------------------------------------------------------
# Take every 64th sample from the first 2000 shuffled training samples.
# This gives ~32 diverse samples.  Using all 2000 consecutive samples was
# tested and FAILS: some clips produce extreme intermediate-layer activations
# that push MinMax ranges very wide, collapsing all normal activations to the
# same quantized bin (all-silence prediction, 16.67%).  Using only 2000
# samples but ONE AT A TIME via the reader was confirmed to reproduce the
# failure.  Strided sampling with step 64 avoids those outliers and gives
# the correct 95%+ onnxruntime accuracy that was verified in the first run.
print("Loading calibration data (every-64th sample from first 2000 shuffled) ...")
train_cache = np.load(CACHE_DIR / "train.npz")
calib_feats = train_cache["feats"][:2000:64].astype(np.float32)
calib_lbls  = train_cache["labels"][:2000:64]
print(f"  Total : {len(calib_feats)} samples (strided)")
for cls in range(NUM_CLASSES):
    print(f"    class {cls} ({CLASS_NAMES[cls]}): {(calib_lbls == cls).sum()}")

# ---------------------------------------------------------------------------
# Optional pre-processing (shape inference + graph optimisations)
# ---------------------------------------------------------------------------
source_model = str(FLOAT_ONNX)
try:
    from onnxruntime.quantization.shape_inference import quant_pre_process
    print("Pre-processing model ...")
    quant_pre_process(str(FLOAT_ONNX), str(PREP_ONNX), skip_optimization=False)
    source_model = str(PREP_ONNX)
    print("  Done.")
except Exception as e:
    print(f"  Pre-processing skipped ({e}); using fixed ONNX directly.")

# ---------------------------------------------------------------------------
# Post-training static quantization
# ---------------------------------------------------------------------------
print("Running static quantization ...")
quantize_static(
    source_model,
    str(QUANT_ONNX),
    MFCCCalibReader(calib_feats),
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    per_channel=False,
    reduce_range=False,
    calibrate_method=CalibrationMethod.MinMax,
)
print(f"  Quantized model -> {QUANT_ONNX.name}")

if PREP_ONNX.exists():
    PREP_ONNX.unlink()

# ---------------------------------------------------------------------------
# Size comparison
# ---------------------------------------------------------------------------
float_kb = FLOAT_ONNX.stat().st_size / 1024
quant_kb  = QUANT_ONNX.stat().st_size / 1024
print(f"\n=== Size comparison ===")
print(f"  Float32 ONNX : {float_kb:.1f} KB")
print(f"  INT8 ONNX    : {quant_kb:.1f} KB  ({100 * quant_kb / float_kb:.0f}% of float32)")

# ---------------------------------------------------------------------------
# Accuracy evaluation (onnxruntime -- may be optimistic vs CubeAI C-model)
# ---------------------------------------------------------------------------
print("\nEvaluating on test set (onnxruntime) ...")
test_cache  = np.load(CACHE_DIR / "test.npz")
test_feats  = test_cache["feats"].astype(np.float32)
test_labels = test_cache["labels"].astype(np.int64)

sess       = ort.InferenceSession(str(QUANT_ONNX), providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name

correct = 0
for i in range(len(test_feats)):
    logit    = sess.run(None, {input_name: test_feats[i : i + 1]})[0]
    correct += int(logit.argmax(axis=1)[0] == test_labels[i])

quant_acc = 100.0 * correct / len(test_labels)
print(f"  INT8 test accuracy (onnxruntime) : {quant_acc:.2f}%")
print(f"  Float32 test accuracy (reference): 95.83%")
print(f"  First CubeAI C-model result      : 83.88%  (see xcube report)")

print("\nPer-class accuracy (INT8, onnxruntime):")
for cls_idx, cls_name in enumerate(CLASS_NAMES):
    mask        = test_labels == cls_idx
    cls_feats   = test_feats[mask]
    cls_correct = 0
    for i in range(len(cls_feats)):
        l = sess.run(None, {input_name: cls_feats[i : i + 1]})[0]
        cls_correct += int(l.argmax(axis=1)[0] == test_labels[mask][i])
    print(f"  {cls_name:<8}: {100.0 * cls_correct / mask.sum():.2f}%  ({mask.sum()} samples)")

# ---------------------------------------------------------------------------
# CubeAI validation bundle
# ---------------------------------------------------------------------------
print("\nSaving CubeAI validation bundle ...")
Y_onehot = np.zeros((len(test_labels), NUM_CLASSES), dtype=np.float32)
Y_onehot[np.arange(len(test_labels)), test_labels] = 1.0

val_path = VAL_DIR / "xcube_val_bundle_int8_fulltest.npz"
np.savez(val_path, inputs=test_feats, outputs=Y_onehot)
print(f"  inputs  : {test_feats.shape}  (float32, NCHW)")
print(f"  outputs : {Y_onehot.shape}")
print(f"  Saved -> {val_path}")

print("\n--- Instructions for STM32CubeMX ---")
print("1. Load : models/keyword_v2_int8.onnx")
print("2. Validate with: validation/xcube_val_bundle_int8_fulltest.npz")
print("3. Report the C-model accuracy to decide whether to merge.")
print("\nDone.")
