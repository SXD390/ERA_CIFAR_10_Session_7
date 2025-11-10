# train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from model import Net
from data import get_loaders

# ---------------------- #
# 🔧 Training Settings   #
# ---------------------- #
EPOCHS = 30
BATCH_SIZE = 128
LR = 0.4
WEIGHT_DECAY = 5e-4
SEED = 1337
PRINT_SUMMARY = True
DATA_ROOT = "./data"
LOG_DIR = "logs"

# ---------------------- #
# 📝 Fallback Summary     #
# ---------------------- #
def _fallback_model_summary(model, input_size=(3, 32, 32), device=None):
    """Dependency-free per-layer summary that works on CPU/CUDA/MPS and writes logs/model_summary.txt."""
    from collections import OrderedDict
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available()
                              else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = model.to(device).eval()

    names = {}
    def _assign_names(module, prefix=""):
        for name, child in module.named_children():
            qn = f"{prefix}.{name}" if prefix else name
            names[child] = qn
            _assign_names(child, qn)
    _assign_names(model)

    leaves = [m for m in model.modules() if len(list(m.children())) == 0]
    rows, handles = [], []

    def hook(m, inp, out):
        name = names.get(m, m.__class__.__name__)
        out_shape = [tuple(o.shape) for o in out] if isinstance(out, (list, tuple)) else tuple(out.shape)
        params = sum(p.numel() for p in m.parameters())
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        rows.append(OrderedDict(layer=name, type=m.__class__.__name__,
                                out_shape=out_shape, params=params, trainable=trainable))

    for m in leaves:
        handles.append(m.register_forward_hook(hook))

    x = torch.zeros((1,) + tuple(input_size), device=device)
    with torch.no_grad():
        _ = model(x)
    for h in handles:
        h.remove()

    # pretty print + persist
    layer_w = max(20, max((len(r["layer"]) for r in rows), default=20))
    type_w, shape_w, params_w, train_w = 18, 24, 12, 12
    def fmt_shape(s): return str(s)[:shape_w]
    header = f'{"Layer":{layer_w}}  {"Type":{type_w}}  {"Output shape":{shape_w}}  {"Params":>{params_w}}  {"Trainable":>{train_w}}'
    line = "-" * len(header)
    print("\n" + header)
    print(line)
    tparams = ttrain = 0
    for r in rows:
        tparams += r["params"]; ttrain += r["trainable"]
        print(f'{r["layer"]:{layer_w}}  {r["type"]:{type_w}}  {fmt_shape(r["out_shape"]):{shape_w}}  {r["params"]:>{params_w},}  {r["trainable"]:>{train_w},}')
    print(line)
    print(f'{"Total":{layer_w}}  {"":{type_w}}  {"":{shape_w}}  {tparams:>{params_w},}  {ttrain:>{train_w},}')

    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "model_summary.txt"), "w") as f:
        f.write(header + "\n" + line + "\n")
        for r in rows:
            f.write(f'{r["layer"]:{layer_w}}  {r["type"]:{type_w}}  {fmt_shape(r["out_shape"]):{shape_w}}  {r["params"]:>{params_w},}  {r["trainable"]:>{train_w},}\n')
        f.write(line + "\n")
        f.write(f'{"Total":{layer_w}}  {"":{type_w}}  {"":{shape_w}}  {tparams:>{params_w},}  {ttrain:>{train_w},}\n')

# ---------------------- #
# 🧠 Training Functions   #
# ---------------------- #
def train_one_epoch(model, loader, optimizer, scheduler, scaler, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc="Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', enabled=(torch.cuda.is_available() and device.type=='cuda')):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(loss=running_loss/total, acc=100.0*correct/total)
    return running_loss/total, 100.0*correct/total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return running_loss/total, 100.0*correct/total

# ---------------------- #
# 🚀 Main (guarded)      #
# ---------------------- #
def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available()
                          else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Using device: {device}")

    # MPS-friendly loader settings
    workers = 0 if device.type == "mps" else 2
    train_loader, test_loader = get_loaders(root=DATA_ROOT, batch_size=BATCH_SIZE, num_workers=workers)

    model = Net().to(device)

    # Optional model summary
    if PRINT_SUMMARY:
        try:
            from utils import print_summary  # uses torchsummary (may fail on MPS)
            print("\n=== Model Summary (utils/torchsummary) ===")
            print_summary()
            _fallback_model_summary(model, input_size=(3, 32, 32), device=device)  # also persist a loggable version
        except Exception as e:
            print("\n(utils.print_summary failed; using built-in fallback) ->", repr(e))
            print("\n=== Model Summary (fallback) ===")
            _fallback_model_summary(model, input_size=(3, 32, 32), device=device)

    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9,
                          weight_decay=WEIGHT_DECAY, nesterov=True)
    steps_per_epoch = len(train_loader)
    scheduler = OneCycleLR(optimizer, max_lr=LR, epochs=EPOCHS,
                           steps_per_epoch=steps_per_epoch, pct_start=0.2,
                           div_factor=10, final_div_factor=100)

    # Mixed precision (CUDA only)
    if torch.cuda.is_available():
        from torch.amp import GradScaler
        scaler = GradScaler("cuda")
    else:
        class _DummyScaler:
            def scale(self, x): return x
            def step(self, opt): opt.step()
            def update(self): pass
        scaler = _DummyScaler()

    best_acc = 0.0
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, "training_log.txt")
    log_lines = []

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, device)
        te_loss, te_acc = evaluate(model, test_loader, device)
        line = f"Epoch {epoch:02d}: train_loss={tr_loss:.4f}, train_acc={tr_acc:.2f}%, test_loss={te_loss:.4f}, test_acc={te_acc:.2f}%"
        print(line)
        log_lines.append(line)
        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(model.state_dict(), "best_model.pt")

    with open(log_path, "w") as f:
        f.write("\n".join(log_lines))
    print(f"\nBest Test Acc: {best_acc:.2f}%\n")


if __name__ == "__main__":  # <-- REQUIRED on macOS/MPS to avoid multiprocessing spawn errors
    main()
