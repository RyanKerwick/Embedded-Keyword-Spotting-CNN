# Keyword Recognition CNN

A small convolutional neural network that classifies 1-second audio clips into six classes for on-device keyword spotting.

**Target keywords:** `up` | `down` | `left` | `right` | `unknown` | `silence`  
**Dataset:** [Google Speech Commands v0.02](https://arxiv.org/abs/1804.03209) — ~105K clips, 16 kHz mono WAV  
**Deployment target:** STM32 microcontroller via STM32CubeAI (X-CUBE-AI)

---

## Report

The full written report is at **[report/ML_Personal_Project_Report.pdf](report/ML_Personal_Project_Report.pdf)**.

LaTeX source, bibliography, and generated figures live in [report/](report/).

---

## Code Pipeline

The complete model training and evaluation pipeline is the notebook at:

**[notebooks/reference/model_notebook.ipynb](notebooks/reference/model_notebook.ipynb)**

For deployment, the pipeline is split into three scripts in [notebooks/src/](notebooks/src/):

| Script | Purpose |
|--------|---------|
| `src/train.py` | Train the CNN, save checkpoint to `models/keyword_v2_best.pt` |
| `src/export.py` | Export float32 ONNX + CubeAI validation bundle |
| `src/export_quantized.py` | Post-training INT8 static quantization + INT8 validation bundle |

---

## Results

### Float32 model

| Metric | Value |
|--------|-------|
| Validation accuracy | **96.10%** |
| Test accuracy | **95.83%** |
| Model parameters | 20,918 |
| Weights (float32) | 81.7 KB |
| Approx. MCU footprint | **47.3 KB** |

Per-class validation accuracy: `up` 97.1% · `down` 97.1% · `left` 97.1% · `right` 97.7% · `unknown` 87.4% · `silence` 100%

### INT8 quantized model

| Metric | Value |
|--------|-------|
| Test accuracy (onnxruntime) | **95.03%** |
| CubeAI C-model accuracy | **83.88%** |
| INT8 ONNX size | ~25% of float32 |

> **Note:** The gap between onnxruntime (95%) and the CubeAI C-model (83.88%) is a known runtime difference — onnxruntime uses higher-precision paths for QDQ ops, while CubeAI compiles strict uint8×int8 integer MAC kernels. See `src/export_quantized.py` for full calibration notes.

---

## Project Structure

```
Keyword/
├── README.md
├── CLAUDE.md                              # guidance for Claude Code
├── report/
│   ├── ML_Personal_Project_Report.pdf    # ← final report PDF
│   ├── report.tex                         # LaTeX source
│   ├── references.bib
│   ├── generate_figures.py
│   └── figures/                           # plots used in the report
└── notebooks/
    ├── src/
    │   ├── train.py                       # training script
    │   ├── export.py                      # float32 ONNX export + CubeAI bundle
    │   └── export_quantized.py            # INT8 static quantization + bundle
    ├── models/
    │   ├── keyword_v2_best.pt             # PyTorch checkpoint (best val accuracy)
    │   ├── keyword_v2.onnx                # ONNX (opset 13, raw export)
    │   ├── keyword_v2_fixed.onnx          # ONNX with Reshape nodes patched for CubeAI
    │   └── keyword_v2_int8.onnx           # INT8 statically-quantized ONNX
    ├── validation/
    │   ├── xcube_val_bundle_onehot_fulltest.npz   # float32 CubeAI validation bundle
    │   └── xcube_val_bundle_int8_fulltest.npz     # INT8 CubeAI validation bundle
    ├── cache/                             # pre-computed MFCC features (generated on first run)
    │   ├── train.npz
    │   ├── val.npz
    │   └── test.npz
    ├── data/                              # Speech Commands dataset (downloaded automatically)
    ├── reference/
    │   ├── model_notebook.ipynb           # ← full training & evaluation notebook
    │   └── audo_notebook.ipynb            # exploratory data analysis notebook
    └── .venv/                             # Python virtual environment
```

---

## Setup

The virtual environment is located at `notebooks/.venv/`. All scripts must be run from the `notebooks/` directory using that interpreter.

```bash
cd notebooks
```

### Dependencies

| Package | Version |
|---------|---------|
| Python | 3.11.4 |
| torch (CPU) | 2.11.0 |
| torchaudio | 2.11.0 |
| numpy | 2.4.3 |
| soundfile | 0.13.1 |
| onnx | 1.21.0 |
| onnxruntime | (latest) |
| matplotlib | 3.10.8 |

Install into the existing venv if any are missing:

```bash
.venv/Scripts/pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install numpy soundfile onnx onnxruntime matplotlib
```

---

## Training

```bash
cd notebooks
.venv/Scripts/python src/train.py
```

**First run** downloads the Speech Commands dataset (~2.4 GB) and computes MFCC features for all splits (~2 minutes). Subsequent runs load from `cache/` in seconds.

Checkpoints are saved to `models/keyword_v2_best.pt` whenever validation accuracy improves.

Training takes ~28 seconds per epoch on CPU (50 epochs ≈ 25 minutes).

### Architecture

```
Input: [1, 3, 13, 98]  (batch, channels, MFCC coefficients, time frames)
  └─ 3 channels = MFCC + delta + delta-delta

Conv2d(3→16, 3×3) + BN + ReLU + MaxPool(2)
Conv2d(16→32, 3×3) + BN + ReLU + MaxPool(2)
Conv2d(32→48, 3×3) + BN + ReLU
AdaptiveAvgPool2d(1×1)
Linear(48→32) + ReLU
Linear(32→6)
```

### Key training choices

| Technique | Reason |
|-----------|--------|
| Delta + delta-delta features | Temporal-gradient channels give the CNN information about how the spectrum evolves, not just its instantaneous value |
| SpecAugment (2× freq + 2× time mask) | Prevents overfitting to specific frequency/time patterns |
| MixUp (α=0.2) | Interpolates training pairs, smoothing the decision boundary |
| OneCycleLR | Faster convergence than step-based schedulers; peaks at epoch 5, cosine-anneals to zero |
| Pre-cached features | Eliminates per-epoch WAV I/O; reduces epoch time from ~37 s to ~28 s |

---

## Export

### Float32 ONNX

```bash
cd notebooks
.venv/Scripts/python src/export.py
```

Writes `models/keyword_v2_fixed.onnx` and `validation/xcube_val_bundle_onehot_fulltest.npz`.

### INT8 Quantized ONNX

```bash
cd notebooks
.venv/Scripts/python src/export_quantized.py
```

Writes `models/keyword_v2_int8.onnx` and `validation/xcube_val_bundle_int8_fulltest.npz`.

Calibration uses 32 strided samples (every 64th of the first 2,000 shuffled training samples). See the module docstring in `export_quantized.py` for details on why larger calibration sets fail with MinMax quantization on this model.

### STM32CubeAI notes

- Use `keyword_v2_fixed.onnx` for float32 inference on CubeAI.
- Use `keyword_v2_int8.onnx` for INT8 inference; validate with `xcube_val_bundle_int8_fulltest.npz`.
- The legacy TorchScript exporter (`dynamo=False`) is used to stay on **opset 13**, which CubeAI supports. The PyTorch 2.x dynamo exporter silently upgrades to opset 18 and breaks CubeAI inference.
- Validation inputs are saved as `(N, 3, 13, 98)` (channels-first) to match the ONNX input shape exactly. Channels-last layout causes all samples to be predicted as silence due to a memory-layout mismatch.

---

## Feature pipeline (inference / MCU side)

To run the model on a microcontroller you need to reproduce the same feature extraction:

1. Capture 1 second of audio at **16 kHz**, mono.
2. Compute **13 MFCCs** with `n_fft=400`, `hop_length=160`, `n_mels=40`, `center=False` → shape `[13, 98]`.
3. Z-score normalise: `x = (x − mean) / (std + 1e-6)`.
4. Compute **delta** and **delta-delta** of the MFCC (finite-difference approximation, window=2).
5. Stack as `[3, 13, 98]` (channels-first): channel 0 = MFCC, channel 1 = delta, channel 2 = delta-delta.
6. Feed to the ONNX model; argmax of the 6-element output is the predicted class.
