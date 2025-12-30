# eval_cub.py
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image

from typing import List, Tuple


class CUB200Eval(torch.utils.data.Dataset):
    def __init__(self, root: str, split: str = "test", img_size: int = 224):
        root = Path(root)
        self.root = root
        # id->name
        id2name = {}
        for line in (root/"images.txt").read_text().splitlines():
            i, n = line.strip().split()
            id2name[int(i)] = n
        # id->class (0..199)
        id2cls = {}
        for line in (root/"image_class_labels.txt").read_text().splitlines():
            i, c = line.strip().split()
            id2cls[int(i)] = int(c)-1
        # id->is_train
        id2tr = {}
        for line in (root/"train_test_split.txt").read_text().splitlines():
            i, t = line.strip().split()
            id2tr[int(i)] = int(t)
        items = [(root/"images"/id2name[i], id2cls[i]) for i in id2name if id2tr[i]==0]
        self.items = items
        self.tf = T.Compose([
            T.Resize(int(img_size*1.14)),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])

    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        with Image.open(p) as im:
            x = self.tf(im.convert("RGB"))
        return x, y


@torch.no_grad()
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/CUB_200_2011")
    ap.add_argument("--ckpt",      default="data/models/cub_resnet50_best.pt")
    ap.add_argument("--device",    default="cuda")
    ap.add_argument("--batch",     type=int, default=64)
    ap.add_argument("--img_size",  type=int, default=224)
    args = ap.parse_args()

    use_cuda = (args.device == "cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    ds = CUB200Eval(args.data_root, "test", args.img_size)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=use_cuda)

    m = models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 200)
    sd = torch.load(args.ckpt, map_location="cpu")
    m.load_state_dict(sd, strict=False)
    m.eval().to(device)

    n = 0
    sum1 = 0.0
    sum5 = 0.0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        out = m(x)
        a1, a5 = topk_accuracy(out, y, topk=(1,5))
        bs = x.size(0)
        sum1 += a1 * bs
        sum5 += a5 * bs
        n += bs

    print(f"Test Acc@1: {sum1/n:.2f}% | Acc@5: {sum5/n:.2f}%")


if __name__ == "__main__":
    main()
