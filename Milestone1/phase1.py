"""
CSE473 Major Task - Phase One: comparing gradient-descent optimizers.

One fixed network (all-convolutional CNN, tanh, Xavier init, stride-2
downsampling, global-average-pool head) is trained on Fashion-MNIST with six
hand-written optimizers: SGD, SGD+Momentum, Nesterov, Adagrad, RMSProp, Adam.

Every run with the same seed starts from the SAME saved initial weights and
sees the training images in the SAME order, so only the optimizer changes.

Usage (run from the project folder, with the environment activated):
    python phase1.py --summary              # print layer shapes + parameter count
    python phase1.py --check                # verify our optimizers against torch.optim
    python phase1.py --study lr             # Study 1: learning-rate grid  (run FIRST)
    python phase1.py --study momentum       # Study 2: momentum values
    python phase1.py --study adaptive       # Study 3: RMSProp rho / Adam beta2
    python phase1.py --study batch          # Study 4: batch sizes 32 / 128 / 512
    python phase1.py --study main           # Main comparison: 3 seeds x 30 epochs + test set
    python phase1.py --study activation     # Optional: tanh vs ELU for SGD and Adam
    python phase1.py --study single --opt adam --lr 0.001 --epochs 5   # one custom run
Add --smoke to any command for a fast test on random data (no download).

Results:  results/<study>/<run>.csv (one row per epoch) and results/<study>/summary.csv
Shared files (give these to teammates): artifacts/split_seed42.pt,
artifacts/init_tanh_seed*.pt, artifacts/best_lr.json
Interrupted? Just run the same command again - finished runs are skipped.
"""

import argparse     # reads the options you type on the command line (--study, --lr ...)
import csv          # writes/reads the results tables (.csv files, open in Excel)
import json         # saves/loads the best learning rates (best_lr.json)
import math         # math.isfinite (detect NaN) and math.sqrt
import statistics   # mean and standard deviation for the summary
import time         # measures how many seconds each epoch takes
from pathlib import Path   # easy handling of folder/file paths

import torch                       # PyTorch: tensors (arrays) that can live on the GPU
import torch.nn as nn              # building blocks for networks (Conv2d, Linear ...)
import torch.nn.functional as F    # ready functions: cross_entropy, elu ...

# ---- Folders used by the script ------------------------------------------
ROOT = Path(__file__).resolve().parent   # the folder this file is in (Milestone1/)
DATA_DIR = ROOT / "data"                 # where Fashion-MNIST gets downloaded
ART_DIR = ROOT / "artifacts"             # saved split, starting weights, best learning rates
RES_DIR = ROOT / "results"               # all CSV results go here

# ---- Settings shared by the whole study ----------------------------------
OPTIMIZERS = ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam"]   # the 6 we compare
LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]   # 9 learning rates tried in Study 1
SPLIT_SEED = 42                                                   # fixes which images go to validation
# default settings; each study changes one of them
DEFAULT = dict(momentum=0.9, beta1=0.9, beta2=0.999, rho=0.9, eps=1e-8,
               batch_size=128, act="tanh")


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_determinism(seed):
    """Seed PyTorch and force deterministic cuDNN kernels, so a run can be repeated exactly."""
    torch.manual_seed(seed)                      # all "random" numbers now come out the same every time
    torch.backends.cudnn.deterministic = True    # GPU must use exact (repeatable) algorithms
    torch.backends.cudnn.benchmark = False       # don't let the GPU pick a different algorithm each run


def sync(device):
    """Wait for the GPU to finish its queued work, so the timings are correct."""
    if device.type == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------------------------------
# Data: Fashion-MNIST, pixels scaled to [0, 1], fixed 48k / 12k split,
# whole dataset kept on the GPU (no DataLoader -> much faster epochs)
# --------------------------------------------------------------------------
def get_split(n_total, n_val, split_file):
    """Load the saved train/val split, or create it once with seed 42."""
    # split already saved -> load it (same split every run)
    if split_file.exists():
        split = torch.load(split_file, weights_only=True)
        # safety check: the saved split must fit this dataset
        assert len(split["train_idx"]) + len(split["val_idx"]) == n_total, \
            f"{split_file} does not match this dataset size"
        return split["train_idx"], split["val_idx"]
    # first time only: shuffle 0..59999 with seed 42
    g = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(n_total, generator=g)                       # e.g. [5012, 77, 31999, ...]
    split = {"train_idx": perm[n_val:], "val_idx": perm[:n_val]}      # first 12,000 -> validation, rest -> training
    split_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(split, split_file)                                     # save it so it never changes again
    print(f"Created new split -> {split_file}")
    return split["train_idx"], split["val_idx"]


def load_data(device, smoke=False):
    """Return the train / validation / test tensors on `device` (Fashion-MNIST, or random data with smoke=True)."""
    if smoke:  # small random dataset, only for testing the code
        # --smoke: random fake images, only to test the code
        g = torch.Generator().manual_seed(0)
        x = torch.rand(2000, 1, 28, 28, generator=g)
        y = torch.randint(0, 10, (2000,), generator=g)
        x_test, y_test = x[:400].clone(), y[:400].clone()
        n_val, split_file = 400, ART_DIR / "split_smoke.pt"
    else:
        from torchvision import datasets
        train = datasets.FashionMNIST(DATA_DIR, train=True, download=True)    # 60,000 training images
        test = datasets.FashionMNIST(DATA_DIR, train=False, download=True)    # 10,000 test images
        # pixels 0..255 -> 0..1, add channel dim
        x = train.data.float().div(255).unsqueeze(1)          # (60000, 1, 28, 28)
        y = train.targets.clone()                             # the correct class (0..9) of each image
        x_test = test.data.float().div(255).unsqueeze(1)
        y_test = test.targets.clone()
        n_val, split_file = 12000, ART_DIR / f"split_seed{SPLIT_SEED}.pt"

    tr_idx, va_idx = get_split(len(x), n_val, split_file)   # which images are train / validation
    # whole dataset on the GPU once
    return {
        "train": (x[tr_idx].to(device), y[tr_idx].to(device)),   # 48,000 images + labels
        "val": (x[va_idx].to(device), y[va_idx].to(device)),     # 12,000 images + labels
        "test": (x_test.to(device), y_test.to(device)),          # 10,000 images + labels (used only at the end)
    }


# --------------------------------------------------------------------------
# The network
# --------------------------------------------------------------------------
class AllConvNet(nn.Module):
    """
    28x28x1 -> conv32 -> conv32/s2 -> conv64 -> conv64/s2 -> conv128
            -> global average pool -> linear 10   (140,138 parameters)
    No BatchNorm, no Dropout (they would hide optimizer differences).
    """
    # __init__ = layers, forward = how an image goes through them

    def __init__(self, act="tanh"):
        """Build the five convolutions and the final linear layer, and initialise the weights."""
        super().__init__()   # required first line for every PyTorch model
        # Conv2d(in, out, kernel, stride, padding): stride 1 keeps the size, stride 2 halves it
        self.convs = nn.ModuleList([
            nn.Conv2d(1, 32, 3, stride=1, padding=1),    # 28x28x32
            nn.Conv2d(32, 32, 3, stride=2, padding=1),   # 14x14x32
            nn.Conv2d(32, 64, 3, stride=1, padding=1),   # 14x14x64
            nn.Conv2d(64, 64, 3, stride=2, padding=1),   # 7x7x64
            nn.Conv2d(64, 128, 3, stride=1, padding=1),  # 7x7x128
        ])
        self.fc = nn.Linear(128, 10)   # final layer: 128 numbers in -> 10 scores out (one per class)
        self.act_name = act
        # activation after every conv
        self.act = {"tanh": torch.tanh, "elu": F.elu}[act]
        # starting weights
        for layer in [*self.convs, self.fc]:
            if act == "tanh":
                nn.init.xavier_uniform_(layer.weight)                       # Xavier for tanh
            else:
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")  # He for ELU
            nn.init.zeros_(layer.bias)   # all biases start at 0

    def forward(self, x):
        """Return the 10 raw class scores (logits) for a batch of images."""
        for conv in self.convs:
            x = self.act(conv(x))   # conv layer, then tanh
        x = x.mean(dim=(2, 3))   # global average pool: 7x7x128 -> 128
        return self.fc(x)        # raw class scores (softmax is inside the loss)


def initial_weights(seed, act, smoke=False):
    """Create the starting weights ONCE per (seed, activation) and reuse them."""
    path = ART_DIR / f"init_{act}_seed{seed}{'_smoke' if smoke else ''}.pt"
    if not path.exists():
        # first time: create and save the starting weights
        set_determinism(seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(AllConvNet(act).state_dict(), path)
        print(f"Created initial weights -> {path}")
    # same file every time -> all optimizers start from the same weights
    return torch.load(path, weights_only=True)


def print_summary():
    """Print the layer table of the network (output shape and parameters per layer)."""
    # used by --summary
    model = AllConvNet()
    x = torch.zeros(1, 1, 28, 28)
    print(f"{'Layer':<34}{'Output shape':<16}{'Params':>10}")
    print("-" * 60)
    total = 0
    for i, conv in enumerate(model.convs, 1):
        x = model.act(conv(x))
        n = sum(p.numel() for p in conv.parameters())   # number of weights + biases in this layer
        total += n
        desc = f"Conv{i} {conv.kernel_size[0]}x{conv.kernel_size[1]}, {conv.out_channels} filters, stride {conv.stride[0]}"
        print(f"{desc:<34}{'x'.join(map(str, x.shape[2:])) + 'x' + str(x.shape[1]):<16}{n:>10,}")
    print(f"{'Global average pool':<34}{'128':<16}{0:>10,}")
    n = sum(p.numel() for p in model.fc.parameters())
    total += n
    print(f"{'Dense 128 -> 10':<34}{'10':<16}{n:>10,}")
    print("-" * 60)
    print(f"{'Total':<50}{total:>10,}")   # prints 140,138


# --------------------------------------------------------------------------
# Hand-written optimizers (same update rules as torch.optim; see --check)
# --------------------------------------------------------------------------
# Optimizer = shared part (zero_grad, step); each subclass only writes update().
# p = weight tensor, g = its gradient, lr = learning rate. "_" = in place:
#   p.add_(g, alpha=a) -> p + a*g      v.mul_(b) -> b*v
#   G.addcmul_(g, g, value=c) -> G + c*g^2      p.addcdiv_(a, b, value=c) -> p + c*a/b
class Optimizer:
    """Base class: keeps the weights and calls update() for every weight tensor at each step."""
    extra_floats = 0  # extra numbers stored per weight (memory cost)

    def __init__(self, params, lr):
        """Store the trainable weights, the learning rate and the step counter t."""
        self.params = [p for p in params if p.requires_grad]   # list of all weight tensors of the model
        self.lr = lr
        self.t = 0   # how many steps we did so far (Adam needs it)

    def zero_grad(self):
        """Clear the gradients before the next backward pass."""
        # PyTorch adds gradients up, so clear them first
        for p in self.params:
            p.grad = None

    @torch.no_grad()   # changing the weights must not be recorded for backpropagation
    def step(self):
        """Increase t and update every weight tensor that has a gradient."""
        self.t += 1
        # apply the chosen optimizer's update to every weight tensor
        for i, p in enumerate(self.params):
            if p.grad is not None:
                self.update(i, p, p.grad)

    def effective_lr(self):
        """Typical per-weight step size (median over all weights)."""
        # typical step size (logged only)
        return self.lr

    def _median_step(self, denominators, scale):
        """Median over all weights of scale / denominator (the effective step size)."""
        d = torch.cat([x.flatten() for x in denominators])   # put all numbers in one long list
        return scale / d.median().item()


class SGD(Optimizer):
    """Plain SGD: theta = theta - lr * g."""
    # w <- w - lr * g
    def update(self, i, p, g):
        """Step against the gradient with the same learning rate for every weight."""
        p.add_(g, alpha=-self.lr)   # p = p - lr*g   (move a little against the gradient)


class Momentum(Optimizer):
    """SGD with (heavy-ball) momentum: v = beta * v + g; theta = theta - lr * v."""
    # v <- beta * v + g ;  w <- w - lr * v
    extra_floats = 1   # stores 1 extra number per weight (the velocity v)

    def __init__(self, params, lr, beta=0.9):
        """Store beta and one velocity tensor per weight tensor (starts at 0)."""
        super().__init__(params, lr)   # run the shared __init__ of Optimizer first
        self.beta = beta
        # velocity, starts at 0
        self.v = [torch.zeros_like(p) for p in self.params]

    def update(self, i, p, g):
        """Add the gradient to the decayed velocity, then step along the velocity."""
        self.v[i].mul_(self.beta).add_(g)   # v = beta*v + g   (remember the past direction)
        p.add_(self.v[i], alpha=-self.lr)   # p = p - lr*v     (step along the velocity)


class Nesterov(Momentum):
    """Nesterov momentum (PyTorch form): same velocity, step = g + beta * v (look-ahead)."""
    # same as Momentum, only update() differs
    # v <- beta * v + g ;  w <- w - lr * (g + beta * v)   ("look-ahead" step)
    def update(self, i, p, g):
        """Update the velocity, then step along g + beta * v."""
        self.v[i].mul_(self.beta).add_(g)                           # v = beta*v + g  (same as Momentum)
        p.add_(g.add(self.v[i], alpha=self.beta), alpha=-self.lr)   # p = p - lr*(g + beta*v)


class Adagrad(Optimizer):
    """Adagrad: divide each weight's step by the root of the sum of its past squared gradients."""
    # G <- G + g^2 ;  w <- w - lr * g / (sqrt(G) + eps)
    extra_floats = 1   # stores G

    def __init__(self, params, lr, eps=1e-8):
        """Store eps and the running sum G of squared gradients (starts at 0)."""
        super().__init__(params, lr)
        self.eps = eps   # tiny number so we never divide by 0
        self.G = [torch.zeros_like(p) for p in self.params]

    def update(self, i, p, g):
        """G = G + g^2; theta = theta - lr * g / (sqrt(G) + eps)."""
        self.G[i].addcmul_(g, g)                                          # G = G + g*g  (keeps growing forever)
        p.addcdiv_(g, self.G[i].sqrt().add_(self.eps), value=-self.lr)   # p = p - lr*g / (sqrt(G)+eps)

    def effective_lr(self):
        """Median effective step size lr / (sqrt(G) + eps) over all weights."""
        return self._median_step([G.sqrt() + self.eps for G in self.G], self.lr)


class RMSProp(Optimizer):
    """RMSProp: like Adagrad but with a moving average E, so old gradients are forgotten."""
    # E <- rho * E + (1 - rho) * g^2 ;  w <- w - lr * g / (sqrt(E) + eps)
    extra_floats = 1   # stores E

    def __init__(self, params, lr, rho=0.9, eps=1e-8):
        """Store rho, eps and the moving average E of squared gradients (starts at 0)."""
        super().__init__(params, lr)
        self.rho, self.eps = rho, eps
        self.E = [torch.zeros_like(p) for p in self.params]

    def update(self, i, p, g):
        """E = rho * E + (1 - rho) * g^2; theta = theta - lr * g / (sqrt(E) + eps)."""
        self.E[i].mul_(self.rho).addcmul_(g, g, value=1 - self.rho)       # E = rho*E + (1-rho)*g*g  (average, not sum)
        p.addcdiv_(g, self.E[i].sqrt().add_(self.eps), value=-self.lr)   # p = p - lr*g / (sqrt(E)+eps)

    def effective_lr(self):
        """Median effective step size lr / (sqrt(E) + eps) over all weights."""
        return self._median_step([E.sqrt() + self.eps for E in self.E], self.lr)


class Adam(Optimizer):
    """Adam: momentum average m plus RMSProp average v, both bias-corrected."""
    # Adam = Momentum (m) + RMSProp (v) + bias correction
    # m <- b1*m + (1-b1)*g ;  v <- b2*v + (1-b2)*g^2
    # m_hat = m/(1-b1^t) ;  v_hat = v/(1-b2^t) ;  w <- w - lr * m_hat / (sqrt(v_hat) + eps)
    extra_floats = 2   # stores m AND v

    def __init__(self, params, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        """Store beta1, beta2, eps and the averages m and v (start at 0)."""
        super().__init__(params, lr)
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m = [torch.zeros_like(p) for p in self.params]   # average of gradients
        self.v = [torch.zeros_like(p) for p in self.params]   # average of squared gradients

    def update(self, i, p, g):
        """Update m and v, correct them for starting at 0, then take the Adam step."""
        self.m[i].lerp_(g, 1 - self.b1)            # = b1*m + (1-b1)*g
        self.v[i].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)   # v = b2*v + (1-b2)*g*g
        # bias correction (m and v start at 0)
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        denom = (self.v[i].sqrt() / math.sqrt(bc2)).add_(self.eps)   # sqrt(v_hat) + eps
        p.addcdiv_(self.m[i], denom, value=-self.lr / bc1)          # p = p - lr * m_hat / (sqrt(v_hat)+eps)

    def effective_lr(self):
        """Median effective step size lr / (sqrt(v_hat) + eps) over all weights."""
        bc2 = 1 - self.b2 ** max(self.t, 1)
        return self._median_step([v.sqrt() / math.sqrt(bc2) + self.eps for v in self.v], self.lr)


def make_optimizer(name, params, lr, cfg):
    """Return our own optimizer object for the given name and settings."""
    # name -> optimizer object
    if name == "sgd":
        return SGD(params, lr)
    if name == "momentum":
        return Momentum(params, lr, cfg["momentum"])
    if name == "nesterov":
        return Nesterov(params, lr, cfg["momentum"])
    if name == "adagrad":
        return Adagrad(params, lr, cfg["eps"])
    if name == "rmsprop":
        return RMSProp(params, lr, cfg["rho"], cfg["eps"])
    if name == "adam":
        return Adam(params, lr, cfg["beta1"], cfg["beta2"], cfg["eps"])
    raise ValueError(name)   # unknown name -> stop with an error


def make_torch_optimizer(name, params, lr, cfg):
    """Return the matching torch.optim optimizer (used only to check our versions)."""
    # PyTorch's optimizers, only for --check
    o = torch.optim
    return {
        # foreach=False: use PyTorch's plain per-tensor code path (same arithmetic order as ours)
        "sgd": lambda: o.SGD(params, lr=lr, foreach=False),
        "momentum": lambda: o.SGD(params, lr=lr, momentum=cfg["momentum"], foreach=False),
        "nesterov": lambda: o.SGD(params, lr=lr, momentum=cfg["momentum"], nesterov=True, foreach=False),
        "adagrad": lambda: o.Adagrad(params, lr=lr, eps=cfg["eps"], foreach=False),
        "rmsprop": lambda: o.RMSprop(params, lr=lr, alpha=cfg["rho"], eps=cfg["eps"], foreach=False),
        "adam": lambda: o.Adam(params, lr=lr, betas=(cfg["beta1"], cfg["beta2"]), eps=cfg["eps"], foreach=False),
    }[name]()


def check_optimizers(device, smoke):
    """
    Train with our optimizer and with torch.optim from the same start; compare weights.
    After 1 step the difference must be tiny (same formula). After 30 steps adaptive
    methods (Adagrad/RMSProp/Adam) can amplify rounding noise, so that column is info only.
    """
    # --check: ours vs PyTorch's from the same start -> weights must match
    data = load_data(device, smoke)
    x, y = data["train"]
    init = initial_weights(42, "tanh", smoke)
    set_determinism(42)
    cfg = dict(DEFAULT)
    lr = 0.01
    print(f"{'Optimizer':<10}{'diff after 1 step':>20}{'diff after 30 steps':>22}   result")
    all_ok = True
    for name in OPTIMIZERS:
        diffs = []
        for n_steps in (1, 30):                                   # test after 1 step and after 30 steps
            models = []
            for maker in (make_optimizer, make_torch_optimizer):  # first ours, then PyTorch's
                model = AllConvNet().to(device)
                model.load_state_dict(init)                       # same starting weights
                opt = maker(name, list(model.parameters()), lr, cfg)
                for s in range(n_steps):
                    xb, yb = x[s * 64:(s + 1) * 64], y[s * 64:(s + 1) * 64]   # same batches of 64 images
                    opt.zero_grad()
                    F.cross_entropy(model(xb), yb).backward()
                    opt.step()
                models.append(model)
            # biggest difference between any weight of the two models
            diffs.append(max((a - b).abs().max().item()
                             for a, b in zip(models[0].parameters(), models[1].parameters())))
        ok = diffs[0] < 1e-6 * max(1.0, lr * 100)   # one step must agree to ~6 decimals
        all_ok &= ok
        print(f"{name:<10}{diffs[0]:>20.2e}{diffs[1]:>22.2e}   {'OK' if ok else 'MISMATCH'}")
    print("All optimizers implement the same update rule as torch.optim." if all_ok
          else "Some optimizers do NOT match after one step - check the code.")


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
@torch.no_grad()   # no gradients needed when we only measure -> faster, less memory
def evaluate(model, x, y, bs=2000):
    """Return (mean cross-entropy loss, accuracy) of the model on x, y, in batches of `bs`."""
    model.eval()   # switch to "evaluation mode"
    loss, correct = 0.0, 0
    # 2,000 images at a time
    for i in range(0, len(x), bs):
        out = model(x[i:i + bs])   # the 10 scores for each image
        # sum now, divide by the total at the end
        loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        # argmax = predicted class; count correct
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return loss / len(x), correct / len(x)   # average loss, accuracy (0..1)


def run_name(opt, lr, cfg, seed):
    """Unique run name built from all the settings; it is also the CSV file name."""
    # e.g. "adam_lr0.001_bs128_m0.9_b10.9_b20.999_rho0.9_tanh_seed42"
    return (f"{opt}_lr{lr:g}_bs{cfg['batch_size']}_m{cfg['momentum']:g}_b1{cfg['beta1']:g}"
            f"_b2{cfg['beta2']:g}_rho{cfg['rho']:g}_{cfg['act']}_seed{seed}")


def train_run(study, opt_name, lr, cfg, seed, epochs, data, device, smoke, test=False):
    """Train one configuration, write its per-epoch CSV and append one row to the study summary.

    A run that is already in the summary is skipped. The test set is evaluated only when test=True
    (the main comparison), after training has finished.
    """

    # skip runs that are already finished
    out_dir = RES_DIR / study                    # e.g. results/main/
    out_dir.mkdir(parents=True, exist_ok=True)
    name = run_name(opt_name, lr, cfg, seed)
    summary_file = out_dir / "summary.csv"
    if summary_file.exists():
        with open(summary_file) as f:
            if any(r["run"] == name for r in csv.DictReader(f)):
                print(f"  skip (already done): {name}")
                return

    # setup: same start weights and batch order for every optimizer
    set_determinism(seed)
    model = AllConvNet(cfg["act"]).to(device)                        # build the network on the GPU
    model.load_state_dict(initial_weights(seed, cfg["act"], smoke))  # same start for every optimizer
    opt = make_optimizer(opt_name, list(model.parameters()), lr, cfg)   # e.g. Momentum with lr 0.1
    order_gen = torch.Generator().manual_seed(seed)                 # same batch order for every optimizer

    x, y = data["train"]     # 48,000 training images and their labels
    xv, yv = data["val"]     # 12,000 validation images and their labels
    n, bs = len(x), cfg["batch_size"]   # n = 48000, bs = 128 -> 375 batches per epoch
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()   # start measuring GPU memory from zero

    # training loop
    history, diverged = [], False   # history = one row of numbers per epoch
    for epoch in range(1, epochs + 1):          # e.g. epoch 1, 2, ..., 30
        # shuffle (same order for every optimizer)
        perm = torch.randperm(n, generator=order_gen).to(device)
        model.train()   # switch to "training mode"
        run_loss = torch.zeros((), device=device)      # running total of the loss in this epoch
        run_correct = torch.zeros((), device=device)   # running count of correct guesses
        sync(device)
        t0 = time.perf_counter()   # start the clock
        for i in range(0, n, bs):               # i = 0, 128, 256, ... -> 375 batches
            idx = perm[i:i + bs]                # the positions of the next 128 images
            xb, yb = x[idx], y[idx]             # xb = 128 images, yb = their correct labels
            # training step
            out = model(xb)                     # 1. forward: the model guesses (10 scores per image)
            loss = F.cross_entropy(out, yb)     # 2. loss: one number saying how wrong the guesses are
            opt.zero_grad()                     # 3. clear the old gradients
            loss.backward()                     # 4. backward: compute the gradient of every weight
            opt.step()                          # 5. the optimizer changes the weights

            # epoch totals
            run_loss += loss.detach() * len(idx)
            run_correct += (out.argmax(1) == yb).sum()
        sync(device)
        epoch_time = time.perf_counter() - t0   # stop the clock

        train_loss = run_loss.item() / n        # average training loss of this epoch
        # divergence: loss NaN/inf or > 1000 -> stop this run
        if not math.isfinite(train_loss) or train_loss > 1e3:
            diverged = True
            history.append(dict(epoch=epoch, train_loss=float("nan"), train_acc=float("nan"),
                                val_loss=float("nan"), val_acc=float("nan"),
                                epoch_time_s=round(epoch_time, 4), effective_lr=float("nan"), diverged=1))
            print(f"  epoch {epoch:>2}: DIVERGED (loss = {train_loss})")
            break
        # validation after every epoch
        val_loss, val_acc = evaluate(model, xv, yv)
        # one CSV row per epoch
        history.append(dict(epoch=epoch, train_loss=round(train_loss, 5),
                            train_acc=round(run_correct.item() / n, 5),
                            val_loss=round(val_loss, 5), val_acc=round(val_acc, 5),
                            epoch_time_s=round(epoch_time, 4),
                            effective_lr=f"{opt.effective_lr():.4e}", diverged=0))
        print(f"  epoch {epoch:>2}: train {train_loss:.4f} | val {val_loss:.4f} | "
              f"acc {val_acc:.4f} | {epoch_time:.2f}s")

    # per-epoch CSV of this run
    run_file = out_dir / f"{name}.csv"
    with open(run_file, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    # summary numbers
    ok = [h for h in history if not h["diverged"]]                       # only the good epochs
    val_losses = [h["val_loss"] for h in ok]
    best = min(ok, key=lambda h: h["val_loss"]) if ok else None          # epoch with the lowest validation loss
    reach85 = next((h["epoch"] for h in ok if h["val_acc"] >= 0.85), "")   # first epoch with >= 85% accuracy
    last5 = val_losses[-5:]                                              # last 5 validation losses (for stability)
    row = dict(
        run=name, study=study, optimizer=opt_name, lr=lr, batch_size=bs,
        momentum=cfg["momentum"], beta1=cfg["beta1"], beta2=cfg["beta2"], rho=cfg["rho"],
        act=cfg["act"], seed=seed, epochs_run=len(history), diverged=int(diverged),
        final_train_loss=ok[-1]["train_loss"] if ok else "",
        final_val_loss=ok[-1]["val_loss"] if ok else "",
        final_val_acc=ok[-1]["val_acc"] if ok else "",
        best_val_loss=best["val_loss"] if best else "",
        best_epoch=best["epoch"] if best else "",
        epoch_to_85=reach85,
        stability_std_last5=round(statistics.pstdev(last5), 5) if len(last5) > 1 else "",   # how much the end wobbles
        mean_epoch_time_s=round(statistics.mean(h["epoch_time_s"] for h in history), 4),
        peak_gpu_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else "",
        extra_floats_per_weight=type(opt).extra_floats,   # memory cost: 0 SGD, 1 Momentum, 2 Adam ...
        test_loss="", test_acc="", run_file=run_file.name,
    )
    # test set: main study only, after training
    if test and not diverged:
        row["test_loss"], row["test_acc"] = [round(v, 5) for v in evaluate(model, *data["test"])]
        print(f"  TEST: loss {row['test_loss']} | acc {row['test_acc']}")

    # append one row to summary.csv
    new = not summary_file.exists()
    with open(summary_file, "a", newline="") as f:   # "a" = append at the end
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------------
# Studies
# --------------------------------------------------------------------------
def best_lrs(smoke):
    """Read the best learning rate of each optimizer chosen by Study 1."""
    path = ART_DIR / ("best_lr_smoke.json" if smoke else "best_lr.json")
    if not path.exists():
        raise SystemExit("Run the learning-rate study first:  python phase1.py --study lr")
    return json.loads(path.read_text())


def save_best_lrs(smoke):
    """Pick each optimizer's learning rate with the lowest validation loss in Study 1 and save it."""
    # Study 1 results, without diverged runs
    with open(RES_DIR / "lr" / "summary.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["diverged"] == "0"]
    best = {}
    for opt in OPTIMIZERS:
        cand = [r for r in rows if r["optimizer"] == opt]   # the 9 runs of this optimizer
        if not cand:
            continue
        r = min(cand, key=lambda r: float(r["final_val_loss"]))   # the one with the lowest VALIDATION loss
        best[opt] = float(r["lr"])
        # warn if the best lr is at the edge of the grid
        edge = " <- at the EDGE of the grid, consider testing beyond it" \
            if best[opt] in (LR_GRID[0], LR_GRID[-1]) else ""
        print(f"  best lr for {opt:<9}= {best[opt]:g}  (val loss {r['final_val_loss']}){edge}")
    path = ART_DIR / ("best_lr_smoke.json" if smoke else "best_lr.json")
    path.write_text(json.dumps(best, indent=2))   # save -> all later studies use these
    print(f"Saved -> {path}")


def main():
    """Parse the command line and run the requested study (see the usage at the top of the file)."""
    # command-line options
    ap = argparse.ArgumentParser(description="CSE473 Phase One optimizer study")
    ap.add_argument("--study", choices=["lr", "momentum", "adaptive", "batch", "main",
                                        "activation", "single"])
    ap.add_argument("--summary", action="store_true", help="print the network table")
    ap.add_argument("--check", action="store_true", help="verify optimizers vs torch.optim")
    ap.add_argument("--smoke", action="store_true", help="quick test on random data")
    ap.add_argument("--epochs", type=int, help="override the number of epochs")
    ap.add_argument("--opt", choices=OPTIMIZERS, help="for --study single")
    ap.add_argument("--lr", type=float, help="for --study single")
    ap.add_argument("--bs", type=int, default=DEFAULT["batch_size"], help="for --study single")
    ap.add_argument("--seed", type=int, default=42, help="for --study single")
    args = ap.parse_args()   # e.g. args.study = "main"

    if args.summary:   # --summary: just print the network table and stop
        print_summary()
        return

    global RES_DIR
    if args.smoke:
        RES_DIR = ROOT / "results_smoke"   # smoke tests go to a separate folder
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                                 "  <- WARNING: no GPU, this will be slow"))

    if args.check:     # --check: compare our optimizers with PyTorch's and stop
        check_optimizers(device, args.smoke)
        return
    if not args.study:
        ap.print_help()
        return

    # load data once
    data = load_data(device, args.smoke)
    # epochs: --epochs, else 2 for smoke, else the study default
    ep = lambda default: args.epochs or (2 if args.smoke else default)
    # print a header, then train_run()
    run = lambda study, opt, lr, cfg, seed=42, epochs=15, test=False: (
        print(f"\n[{study}] {opt} lr={lr:g} bs={cfg['batch_size']} seed={seed} act={cfg['act']}"),
        train_run(study, opt, lr, cfg, seed, ep(epochs), data, device, args.smoke, test))

    # dict(DEFAULT, x=v) = defaults with one setting changed
    if args.study == "lr":                                  # Study 1
        # 6 optimizers x 9 learning rates = 54 runs, 15 epochs each
        for opt in OPTIMIZERS:
            for lr in LR_GRID:
                run("lr", opt, lr, dict(DEFAULT))
        save_best_lrs(args.smoke)   # pick the best lr of each optimizer -> best_lr.json

    elif args.study == "momentum":                          # Study 2
        best = best_lrs(args.smoke)
        for opt in ["momentum", "nesterov"]:
            for beta in [0.0, 0.5, 0.9, 0.99]:
                run("momentum", opt, best[opt], dict(DEFAULT, momentum=beta))
        # Adam with / without momentum
        for b1 in [0.0, 0.9]:
            run("momentum", "adam", best["adam"], dict(DEFAULT, beta1=b1))

    elif args.study == "adaptive":                          # Study 3
        best = best_lrs(args.smoke)
        run("adaptive", "adagrad", best["adagrad"], dict(DEFAULT))
        for rho in [0.9, 0.99, 0.999]:                       # RMSProp memory length
            run("adaptive", "rmsprop", best["rmsprop"], dict(DEFAULT, rho=rho))
        for b2 in [0.99, 0.999]:                             # Adam's beta2
            run("adaptive", "adam", best["adam"], dict(DEFAULT, beta2=b2))

    elif args.study == "batch":                             # Study 4
        best = best_lrs(args.smoke)
        for opt in OPTIMIZERS:
            for bs in [32, 128, 512]:                        # 3 batch sizes, same learning rate
                run("batch", opt, best[opt], dict(DEFAULT, batch_size=bs))

    elif args.study == "main":                              # Main comparison (+ Study 5: epochs)
        best = best_lrs(args.smoke)
        # 3 seeds x 6 optimizers = 18 runs, 30 epochs, test set at the end
        for seed in [42, 123, 2026]:
            for opt in OPTIMIZERS:
                run("main", opt, best[opt], dict(DEFAULT), seed=seed, epochs=30, test=True)

    elif args.study == "activation":                        # Optional: tanh vs ELU
        best = best_lrs(args.smoke)
        for act in ["tanh", "elu"]:
            for opt in ["sgd", "adam"]:
                run("activation", opt, best[opt], dict(DEFAULT, act=act))

    elif args.study == "single":
        if args.opt is None or args.lr is None:
            raise SystemExit("--study single needs --opt and --lr")
        run("single", args.opt, args.lr, dict(DEFAULT, batch_size=args.bs), seed=args.seed)


if __name__ == "__main__":
    main()
