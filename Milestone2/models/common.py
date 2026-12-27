"""Shared setup for Milestone 2 (Autoencoder and VAE on Fashion-MNIST).

Data: the exact 48,000 / 12,000 train/validation split saved in Milestone 1
(Milestone1/artifacts/split_seed42.pt) plus the separate 10,000-image test set.
Pixels are scaled to [0, 1]; there is no augmentation and no other normalization.
The split file is only ever read, never created: if it is missing or its SHA-256
differs from the Milestone 1 file, loading stops with an error.
The test set is loaded only so its size can be checked; it is not used for
training or model selection in this stage.
"""
import hashlib
from pathlib import Path

import torch

M2_DIR = Path(__file__).resolve().parents[1]
REPO = M2_DIR.parent
DATA_DIR = M2_DIR / "data"                                    # downloaded Fashion-MNIST (git-ignored)
SPLIT_FILE = REPO / "Milestone1" / "artifacts" / "split_seed42.pt"
SPLIT_SHA256 = "11926da05eb1f97f07516f36e69b86cb67e4dec7b1eaa745881d8ee64e31f5d8"   # Milestone 1 split
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def set_determinism(seed):
    """Same convention as Milestone 1: seed torch and make cuDNN deterministic."""
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Return the GPU if available, otherwise the CPU (with a warning)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("WARNING: CUDA not available, running on CPU (slow)")
    return torch.device("cpu")


def sha256(path):
    """SHA-256 hash of a file, used to prove that files are unchanged."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split():
    """Load the Milestone 1 split. Never regenerates it."""
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Milestone 1 split not found: {SPLIT_FILE}")
    digest = sha256(SPLIT_FILE)
    if digest != SPLIT_SHA256:
        raise ValueError(f"{SPLIT_FILE} has SHA-256 {digest}, expected the Milestone 1 file {SPLIT_SHA256}")
    split = torch.load(SPLIT_FILE, weights_only=True)
    return split["train_idx"], split["val_idx"]


def load_data(device):
    """Return {'train','val','test'}: (images N x 1 x 28 x 28 in [0, 1], labels N) on `device`."""
    from torchvision import datasets
    train = datasets.FashionMNIST(DATA_DIR, train=True, download=True)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True)
    x = train.data.float().div(255).unsqueeze(1)              # (60000, 1, 28, 28)
    y = train.targets.clone()
    tr_idx, va_idx = load_split()
    return {
        "train": (x[tr_idx].to(device), y[tr_idx].to(device)),
        "val": (x[va_idx].to(device), y[va_idx].to(device)),
        "test": (test.data.float().div(255).unsqueeze(1).to(device), test.targets.clone().to(device)),
        "train_idx": tr_idx, "val_idx": va_idx,
    }


def check_split(data):
    """Assertions on the reused split; returns a dict of the measured facts."""
    tr, va = data["train_idx"], data["val_idx"]
    n_tr, n_va, n_te = len(data["train"][0]), len(data["val"][0]), len(data["test"][0])
    union = torch.cat([tr, va])
    facts = {
        "split_file": str(SPLIT_FILE.relative_to(REPO)), "split_sha256": sha256(SPLIT_FILE),
        "n_train": n_tr, "n_val": n_va, "n_test": n_te,
        "indices_disjoint": len(set(tr.tolist()) & set(va.tolist())) == 0,
        "indices_cover_0_to_59999": torch.equal(union.sort().values, torch.arange(60000)),
        "val_per_class": torch.bincount(data["val"][1].cpu(), minlength=10).tolist(),
        "pixel_min": min(float(data[k][0].min()) for k in ("train", "val", "test")),
        "pixel_max": max(float(data[k][0].max()) for k in ("train", "val", "test")),
    }
    assert facts["split_sha256"] == SPLIT_SHA256
    assert (n_tr, n_va, n_te) == (48000, 12000, 10000), (n_tr, n_va, n_te)
    assert facts["indices_disjoint"] and facts["indices_cover_0_to_59999"]
    assert 0.0 <= facts["pixel_min"] and facts["pixel_max"] <= 1.0
    return facts
