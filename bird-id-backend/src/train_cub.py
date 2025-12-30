# src/train_cub.py
import argparse, random
from pathlib import Path
from typing import Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import torchvision.models as models


# AMP için modern API
from contextlib import nullcontext

use_amp = torch.cuda.is_available()

if use_amp:
    from torch.cuda.amp import autocast, GradScaler
    scaler = GradScaler()
else:
    autocast = nullcontext
    scaler = None


# -------------------
# Utils
# -------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True  # hızlı olsun


def topk_accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)) -> List[float]:
    maxk = max(topk)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum().item()
        res.append(100.0 * correct_k / target.size(0))
    return res


# -------------------
# Dataset
# -------------------
class CUB200(Dataset):
    """
    Beklenen yapı: data/CUB_200_2011/ altında:
      images/ , images.txt , image_class_labels.txt , train_test_split.txt , classes.txt
    """
    def __init__(self, root: str, split: str = "train", img_size: int = 224):
        assert split in {"train", "val", "test"}
        root = Path(root)
        self.root = root

        # index -> filename
        id2name = {}
        with open(root / "images.txt", "r", encoding="utf-8") as f:
            for line in f:
                i, n = line.strip().split()
                id2name[int(i)] = n

        # index -> class(0..199)  (CUB dosyasında 1..200 gelir, -1 yapıyoruz)
        id2cls = {}
        with open(root / "image_class_labels.txt", "r", encoding="utf-8") as f:
            for line in f:
                i, c = line.strip().split()
                id2cls[int(i)] = int(c) - 1

        # index -> is_train
        id2tr = {}
        with open(root / "train_test_split.txt", "r", encoding="utf-8") as f:
            for line in f:
                i, t = line.strip().split()
                id2tr[int(i)] = int(t)

        # Orijinalde "train=1 / test=0" var. Test'i olduğu gibi kullanıyoruz.
        # Train tarafını %90 train / %10 val olarak bölelim (deterministic).
        train_idxs = [i for i in id2name if id2tr[i] == 1]
        test_idxs  = [i for i in id2name if id2tr[i] == 0]
        train_idxs.sort()
        test_idxs.sort()

        val_cut = int(0.9 * len(train_idxs))
        split_map = {
            "train": train_idxs[:val_cut],
            "val":   train_idxs[val_cut:],
            "test":  test_idxs
        }
        wanted = set(split_map[split])

        self.items: List[Tuple[Path, int]] = []
        for i in wanted:
            p = root / "images" / id2name[i]
            y = id2cls[i]
            self.items.append((p, y))

        normalize = T.Normalize([0.485, 0.456, 0.406],
                                [0.229, 0.224, 0.225])
        if split == "train":
            self.tf = T.Compose([
                T.Resize(int(img_size * 1.14)),
                T.CenterCrop(img_size),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                normalize,
            ])
        else:
            self.tf = T.Compose([
                T.Resize(int(img_size * 1.14)),
                T.CenterCrop(img_size),
                T.ToTensor(),
                normalize,
            ])

    def __len__(self): 
        return len(self.items)

    def __getitem__(self, idx):
        p, y = self.items[idx]
        with Image.open(p) as im:
            x = self.tf(im.convert("RGB"))
        # Etiket aralığını güvenceye al
        assert 0 <= y <= 199, f"label out of range: {y}"
        return x, y


# -------------------
# Train / Eval loops
# -------------------
def train_one_epoch(model, crit, opt, scaler, loader, device):
    model.train()
    total_loss, total_acc = 0.0, 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)

        ctx = autocast(dtype=torch.float16) if scaler is not None else nullcontext()

        with ctx:
            out = model(x)
            loss = crit(out, y)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

        acc1 = topk_accuracy(out.detach(), y, topk=(1,))[0]
        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += acc1 * bs
        n += bs
    return total_loss / n, total_acc / n


@torch.no_grad()
def evaluate(model, crit, loader, device):
    model.eval()
    total_loss, total_acc, total_acc5 = 0.0, 0.0, 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = crit(out, y)
        acc1, acc5 = topk_accuracy(out, y, topk=(1,5))
        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc  += acc1 * bs
        total_acc5 += acc5 * bs
        n += bs
    return total_loss / n, total_acc / n, total_acc5 / n


def build_model():
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, 200)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/CUB_200_2011")
    ap.add_argument("--out_path",  default="data/models/cub_resnet50_best.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch",  type=int, default=32)
    ap.add_argument("--lr",     type=float, default=0.01)
    ap.add_argument("--device", default="cuda")  # "cuda" varsa onu kullanır, yoksa cpu
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--early_stop", type=int, default=5)
    ap.add_argument("--resume", type=str, default="")  # state_dict yolu
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    use_cuda = (args.device == "cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print("Device:", device)

    # Dataset / Loader (Windows için workers=0 güvenli)
    train_ds = CUB200(args.data_root, "train", args.img_size)
    val_ds   = CUB200(args.data_root, "test",   args.img_size)
    # --- İsterseniz geçici teşhis için val'i test'ten okuyabilirsiniz:
    # val_ds = CUB200(args.data_root, "test", args.img_size)

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,  num_workers=0, pin_memory=use_cuda)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=use_cuda)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # >>> DEBUG: val batch sanity check
    x_dbg, y_dbg = next(iter(val_dl))
    print("VAL y min/max:", int(y_dbg.min()), int(y_dbg.max()), "shape:", tuple(y_dbg.shape))
    model_dbg = build_model().to(device).eval()  # random init'li kısa kontrol
    with torch.inference_mode():
        out_dbg = model_dbg(x_dbg.to(device))
        pred_dbg = out_dbg.argmax(dim=1).cpu()
        match = (pred_dbg == y_dbg).sum().item()
        print("VAL first-batch correct (random weights):", match, "/", y_dbg.numel())
    # <<< DEBUG

    # Model
    model = build_model().to(device)
    if args.resume:
        sd = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(sd, strict=False)
        print("Resumed from:", args.resume)

    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.1)
    scaler = GradScaler() if use_cuda else None


    best_acc = 0.0
    patience = 0
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, crit, opt, scaler, train_dl, device)
        va_loss, va_acc, va_acc5 = evaluate(model, crit, val_dl, device)
        sched.step()

        print(f"[{epoch:02d}/{args.epochs}] "
              f"train loss {tr_loss:.4f} acc {tr_acc:.2f}% | "
              f"val loss {va_loss:.4f} acc@1 {va_acc:.2f}% acc@5 {va_acc5:.2f}%")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), args.out_path)  # BirdModel ile uyumlu
            patience = 0
            print(f"  ✓ Saved best to {args.out_path} (val_acc={best_acc:.2f}%)")
        else:
            patience += 1
            if patience >= args.early_stop:
                print("Early stopping.")
                break

    print("Training finished. Best val acc:", best_acc)


if __name__ == "__main__":
    main()
