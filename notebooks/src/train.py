"""
Keyword recognition CNN trainer.

Classifies 1-second audio clips into 6 classes:
  up | down | left | right | unknown | silence

Key design choices:
  - MFCC + delta + delta-delta stacked as 3-channel input gives the model
    temporal-gradient information that significantly improves accuracy.
  - All features are pre-computed once and held in RAM so that training
    epochs iterate over tensors rather than re-reading thousands of WAV files.
  - SpecAugment (frequency + time masking) and MixUp prevent overfitting.
  - OneCycleLR with a short warm-up produces faster convergence than step-based
    schedulers on this dataset size.

Usage:
    python src/train.py          # first run: computes cache (~2 min)
    python src/train.py          # subsequent runs: loads cache (~5 s)
"""

import random, time, threading
from pathlib import Path
from collections import defaultdict

import numpy as np
import soundfile as sf

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
from torchaudio.datasets import SPEECHCOMMANDS

# ---------------------------------------------------------------------------
# Paths (all relative to notebooks/ regardless of where the script is run from)
# ---------------------------------------------------------------------------
NOTEBOOKS = Path(__file__).parent.parent
DATA_DIR  = NOTEBOOKS / "data"
CACHE_DIR = NOTEBOOKS / "cache"
MODEL_DIR = NOTEBOOKS / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ---------------------------------------------------------------------------
# Audio / feature settings
# ---------------------------------------------------------------------------
SAMPLE_RATE  = 16000
CLIP_SAMPLES = 16000        # exactly 1 second
N_FFT        = 400          # 25 ms window at 16 kHz
HOP_LENGTH   = 160          # 10 ms stride  →  98 time frames per clip
N_MELS       = 40
N_MFCC       = 13

# ---------------------------------------------------------------------------
# Class definitions
# ---------------------------------------------------------------------------
TARGET_WORDS = ["up", "down", "left", "right"]
CLASS_NAMES  = ["up", "down", "left", "right", "unknown", "silence"]
CLASS_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}
NUM_CLASSES  = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# Training hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE   = 64
EPOCHS       = 50
MAX_LR       = 3e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.1

# Slightly higher weight for "up"/"down" (harder due to phonetic similarity)
# and "unknown" (under-represented after balancing).
CLASS_WEIGHTS = [1.1, 1.1, 1.0, 1.0, 1.2, 1.0]

# ---------------------------------------------------------------------------
# Augmentation settings
# ---------------------------------------------------------------------------
FREQ_MASK_PARAM = 6    # max consecutive MFCC bins masked per mask
TIME_MASK_PARAM = 15   # max consecutive time frames masked per mask
NUM_FREQ_MASKS  = 2
NUM_TIME_MASKS  = 2
MIXUP_ALPHA     = 0.2  # beta distribution parameter; 0 disables MixUp

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
mfcc_transform = torchaudio.transforms.MFCC(
    sample_rate=SAMPLE_RATE,
    n_mfcc=N_MFCC,
    melkwargs={"n_fft": N_FFT, "hop_length": HOP_LENGTH,
               "n_mels": N_MELS, "center": False},
)


def _sf_read_worker(path: str, result: dict) -> None:
    """Target for the thread-based WAV loader (allows a per-file timeout)."""
    try:
        audio, sr = sf.read(path, dtype="float32")
        result["audio"], result["sr"] = audio, sr
    except Exception as e:
        result["error"] = e


def load_wav(path: Path, timeout: float = 8.0) -> torch.Tensor:
    """
    Load a WAV file with an 8-second timeout guard.
    Returns a mono [1, CLIP_SAMPLES] tensor at SAMPLE_RATE.
    Falls back to silence on failure or hang (rare but observed on Windows).
    """
    result: dict = {}
    t = threading.Thread(target=_sf_read_worker, args=(str(path), result), daemon=True)
    t.start()
    t.join(timeout)

    if "audio" not in result:
        print(f"\n  Warning: {path.name} {'timed out' if t.is_alive() else 'failed'}, using silence")
        return torch.zeros(1, CLIP_SAMPLES)

    audio = result["audio"]
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    wav = torch.from_numpy(audio)
    if result["sr"] != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), result["sr"], SAMPLE_RATE).squeeze(0)
    if wav.numel() < CLIP_SAMPLES:
        wav = F.pad(wav, (0, CLIP_SAMPLES - wav.numel()))
    else:
        wav = wav[:CLIP_SAMPLES]
    return wav.unsqueeze(0)


def wav_to_feature(wav: torch.Tensor) -> np.ndarray:
    """
    Convert waveform [1, CLIP_SAMPLES] to a 3-channel feature map.

    Channels:
      0 — MFCC            (base spectral envelope)
      1 — delta MFCC      (first-order temporal derivative)
      2 — delta-delta MFCC(second-order temporal derivative)

    Stacking deltas as separate channels rather than concatenating along the
    time axis lets the CNN learn spatial patterns across all three jointly.

    Returns float32 numpy array of shape [3, N_MFCC, time_frames].
    """
    mfcc   = mfcc_transform(wav)
    mfcc   = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)   # per-sample z-score
    delta  = torchaudio.functional.compute_deltas(mfcc)
    delta2 = torchaudio.functional.compute_deltas(delta)
    return torch.cat([mfcc, delta, delta2], dim=0).numpy().astype(np.float32)

# ---------------------------------------------------------------------------
# Dataset download + metadata
# ---------------------------------------------------------------------------
print("Loading Speech Commands metadata ...")
train_base = SPEECHCOMMANDS(root=DATA_DIR, url="speech_commands_v0.02", download=True, subset="training")
val_base   = SPEECHCOMMANDS(root=DATA_DIR, url="speech_commands_v0.02", download=True, subset="validation")
test_base  = SPEECHCOMMANDS(root=DATA_DIR, url="speech_commands_v0.02", download=True, subset="testing")
print(f"Splits: train={len(train_base)}, val={len(val_base)}, test={len(test_base)}")


def collect_metadata(base_ds):
    """Partition a dataset split into per-word buckets and an 'unknown' list."""
    known, unknown = defaultdict(list), []
    for i in range(len(base_ds)):
        relpath, _, label, _, _ = base_ds.get_metadata(i)
        item = {"relpath": relpath, "label": label}
        (known[label] if label in TARGET_WORDS else unknown).append(item)
    return known, unknown


train_known, train_unknown = collect_metadata(train_base)
val_known,   val_unknown   = collect_metadata(val_base)
test_known,  test_unknown  = collect_metadata(test_base)


def load_noise_arrays(base_ds) -> list:
    """Load all background noise recordings as raw numpy arrays."""
    root  = Path(base_ds._archive)
    files = sorted(p for p in root.rglob("*.wav") if "_background_noise_" in str(p))
    print(f"Found {len(files)} background noise files")
    arrays = []
    for f in files:
        a, sr = sf.read(str(f), dtype="float32")
        if a.ndim == 2:
            a = a.mean(axis=1)
        if sr != SAMPLE_RATE:
            a = torchaudio.functional.resample(
                torch.from_numpy(a).unsqueeze(0), sr, SAMPLE_RATE).squeeze(0).numpy()
        arrays.append(a)
    return arrays


print("Loading noise files ...")
noise_arrays = load_noise_arrays(train_base)

# ---------------------------------------------------------------------------
# Item list construction
# ---------------------------------------------------------------------------

def make_items(base_ds, known_dict, unknown_pool, noise_arrs, seed, balanced=True):
    """
    Build the flat list of sample descriptors for one split.

    balanced=True  → all classes truncated to the smallest target-word count
                     (used for val / test so evaluation is fair).
    balanced=False → use all available target-word samples; unknown and silence
                     are matched to the per-class average (used for training
                     so the model sees more diversity).
    """
    rng = random.Random(seed)
    n   = (min(len(known_dict[w]) for w in TARGET_WORDS) if balanced
           else sum(len(known_dict[w]) for w in TARGET_WORDS) // len(TARGET_WORDS))

    items = []

    for word in TARGET_WORDS:
        pool = known_dict[word].copy()
        if balanced:
            rng.shuffle(pool); pool = pool[:n]
        for s in pool:
            items.append({"type": "speech", "relpath": s["relpath"], "class_name": word})

    unk = unknown_pool.copy(); rng.shuffle(unk)
    for s in unk[:n]:
        items.append({"type": "speech", "relpath": s["relpath"], "class_name": "unknown"})

    for _ in range(n):
        ni    = rng.randrange(len(noise_arrs))
        noise = noise_arrs[ni]
        start = 0 if len(noise) <= CLIP_SAMPLES else rng.randrange(len(noise) - CLIP_SAMPLES)
        items.append({"type": "silence", "noise_idx": ni, "start": start, "class_name": "silence"})

    rng.shuffle(items)
    return items


train_items = make_items(train_base, train_known, train_unknown, noise_arrays, SEED,     balanced=False)
val_items   = make_items(val_base,   val_known,   val_unknown,   noise_arrays, SEED + 1, balanced=True)
test_items  = make_items(test_base,  test_known,  test_unknown,  noise_arrays, SEED + 2, balanced=True)
print(f"Items  train: {len(train_items)}, val: {len(val_items)}, test: {len(test_items)}")

# ---------------------------------------------------------------------------
# Feature pre-computation with disk cache
# ---------------------------------------------------------------------------

def precompute(base_ds, items, noise_arrs, cache_path: Path, tag: str = ""):
    """
    Compute MFCC features for every item and save to a compressed NPZ file.
    On subsequent runs the cache is loaded directly (~5 s vs ~90 s for train).
    """
    if cache_path.exists():
        print(f"  {tag} loading from cache: {cache_path.name}")
        data = np.load(cache_path)
        return data["feats"], data["labels"]

    root = Path(base_ds._archive)
    feats, labels = [], []
    t0 = time.time()

    for i, item in enumerate(items):
        if i % 2000 == 0:
            print(f"  {tag} {i}/{len(items)} ...", end="\r", flush=True)

        if item["type"] == "speech":
            wav = load_wav(root / item["relpath"])
        else:
            noise = noise_arrs[item["noise_idx"]]
            start = item["start"]
            clip  = noise[start: start + CLIP_SAMPLES]
            if len(clip) < CLIP_SAMPLES:
                clip = np.pad(clip, (0, CLIP_SAMPLES - len(clip)))
            wav = torch.from_numpy(clip).float().unsqueeze(0)

        feats.append(wav_to_feature(wav))
        labels.append(CLASS_TO_IDX[item["class_name"]])

    feats_arr  = np.stack(feats, axis=0)
    labels_arr = np.array(labels, dtype=np.int64)
    np.savez_compressed(cache_path, feats=feats_arr, labels=labels_arr)
    print(f"  {tag} done  ({len(feats)} samples, {time.time()-t0:.1f}s)  saved -> {cache_path.name}")
    return feats_arr, labels_arr


print("Pre-computing features ...")
train_feats, train_labels = precompute(train_base, train_items, noise_arrays, CACHE_DIR / "train.npz", "train")
val_feats,   val_labels   = precompute(val_base,   val_items,   noise_arrays, CACHE_DIR / "val.npz",   "val  ")
test_feats,  test_labels  = precompute(test_base,  test_items,  noise_arrays, CACHE_DIR / "test.npz",  "test ")

# ---------------------------------------------------------------------------
# Dataset and DataLoader
# ---------------------------------------------------------------------------

class KWDataset(Dataset):
    def __init__(self, feats: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.feats, self.labels, self.augment = feats, labels, augment
        if augment:
            self.freq_mask = torchaudio.transforms.FrequencyMasking(FREQ_MASK_PARAM)
            self.time_mask = torchaudio.transforms.TimeMasking(TIME_MASK_PARAM)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.feats[idx].copy())   # copy avoids in-place mutation
        if self.augment:
            for _ in range(NUM_FREQ_MASKS): x = self.freq_mask(x)
            for _ in range(NUM_TIME_MASKS): x = self.time_mask(x)
        return x, int(self.labels[idx])


train_ds = KWDataset(train_feats, train_labels, augment=True)
val_ds   = KWDataset(val_feats,   val_labels,   augment=False)
test_ds  = KWDataset(test_feats,  test_labels,  augment=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

IN_CHANNELS = train_feats.shape[1]   # 3 (mfcc + delta + delta-delta)
TIME_FRAMES  = train_feats.shape[3]  # 98
print(f"Feature shape: {tuple(train_feats.shape[1:])}  (in_channels={IN_CHANNELS})")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class KeywordCNN(nn.Module):
    """
    Lightweight CNN for on-device keyword spotting.

    Three convolutional blocks extract local spectro-temporal patterns;
    AdaptiveAvgPool collapses spatial dims so the head is independent of
    input size. Total ~21 K parameters keeps the model within MCU flash limits.
    """
    def __init__(self, in_channels: int = IN_CHANNELS, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),          nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1),          nn.BatchNorm2d(48), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48, 32), nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = KeywordCNN().to(device)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ---------------------------------------------------------------------------
# Loss, optimiser, scheduler
# ---------------------------------------------------------------------------
cw        = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32).to(device)
criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=LABEL_SMOOTH)
optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR / 10, weight_decay=WEIGHT_DECAY)

# OneCycleLR starts low, peaks at MAX_LR after 10% of steps, then cosine-anneals.
# This outperforms ReduceLROnPlateau for fixed-epoch budgets on this dataset.
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=MAX_LR,
    epochs=EPOCHS, steps_per_epoch=len(train_loader),
    pct_start=0.1, anneal_strategy="cos",
)

# ---------------------------------------------------------------------------
# MixUp helpers
# ---------------------------------------------------------------------------

def mixup_data(x, y):
    """Interpolate pairs of samples and labels using a Beta(alpha, alpha) weight."""
    lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)) if MIXUP_ALPHA > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def mixup_loss(pred, ya, yb, lam):
    return lam * criterion(pred, ya) + (1 - lam) * criterion(pred, yb)

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_epoch(loader, train: bool = True):
    model.train() if train else model.eval()
    tot_loss = tot_correct = tot_n = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if train:
                optimizer.zero_grad()

            if train and MIXUP_ALPHA > 0:
                xb_m, ya, yb_m, lam = mixup_data(xb, yb)
                logits = model(xb_m)
                loss   = mixup_loss(logits, ya, yb_m, lam)
                # Accuracy is measured on the clean (un-mixed) batch
                with torch.no_grad():
                    logits_orig = model(xb)
            else:
                logits = model(xb)
                loss   = criterion(logits, yb)
                logits_orig = logits

            if train:
                loss.backward()
                optimizer.step()
                scheduler.step()

            tot_loss    += loss.item() * xb.size(0)
            tot_correct += (logits_orig.argmax(1) == yb).sum().item()
            tot_n       += xb.size(0)

    return tot_loss / tot_n, tot_correct / tot_n


best_val_acc = 0.0
best_state   = None
CKPT_PATH    = MODEL_DIR / "keyword_v2_best.pt"

print(f"\nTraining for {EPOCHS} epochs ...")
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    tl, ta = run_epoch(train_loader, train=True)
    vl, va = run_epoch(val_loader,   train=False)

    if va > best_val_acc:
        best_val_acc = va
        best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best_state, CKPT_PATH)

    print(f"Ep {epoch:02d}/{EPOCHS} [{time.time()-t0:.0f}s]  "
          f"train {tl:.4f}/{ta:.4f}  val {vl:.4f}/{va:.4f}  best {best_val_acc:.4f}")

print(f"\nBest validation accuracy: {best_val_acc:.4f}")
model.load_state_dict(best_state)

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def full_eval(loader, split_name: str = "test"):
    model.eval()
    correct = [0] * NUM_CLASSES
    total   = [0] * NUM_CLASSES
    cm      = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

    with torch.no_grad():
        for xb, yb in loader:
            preds = model(xb.to(device)).argmax(1).cpu().numpy()
            for t, p in zip(yb.numpy(), preds):
                total[t]   += 1
                correct[t] += (t == p)
                cm[t, p]   += 1

    print(f"\n=== {split_name} accuracy ===")
    for i, name in enumerate(CLASS_NAMES):
        a = correct[i] / total[i] if total[i] else 0.0
        print(f"  {name:8s}: {a:.4f}  ({correct[i]}/{total[i]})")
    print(f"  overall : {sum(correct)/sum(total):.4f}")
    print(f"\nConfusion matrix (row=true, col=pred):\n{cm}")


full_eval(val_loader,  "validation")
full_eval(test_loader, "test")

# ---------------------------------------------------------------------------
# MCU size estimate
# ---------------------------------------------------------------------------
def size_report(mdl, in_shape):
    mdl.eval()
    p = sum(x.numel() for x in mdl.parameters())
    max_b = 0; max_name = ""
    hooks = []

    def hk(name):
        def fn(m, i, o):
            nonlocal max_b, max_name
            if hasattr(o, "numel") and (b := o.numel() * 4) > max_b:
                max_b, max_name = b, name
        return fn

    for n, m in mdl.named_modules():
        if n: hooks.append(m.register_forward_hook(hk(n)))

    dummy = torch.zeros(*in_shape)
    with torch.no_grad():
        out = mdl(dummy)
    for h in hooks: h.remove()

    ram = dummy.numel() * 4 + max_b + out.numel() * 4
    print(f"\n=== size analysis ===")
    print(f"  Parameters       : {p:,}")
    print(f"  Weights (fp32)   : {p*4/1024:.1f} KB")
    print(f"  Weights (int8)   : {p/1024:.1f} KB")
    print(f"  Largest activ.   : {max_name}  ({max_b/1024:.1f} KB)")
    print(f"  Rough RAM        : {ram/1024:.1f} KB")
    print(f"  Approx MCU (/ 2) : {ram/2/1024:.1f} KB")


size_report(model, (1, IN_CHANNELS, N_MFCC, TIME_FRAMES))
print("\nDone. Checkpoint saved to:", CKPT_PATH)
