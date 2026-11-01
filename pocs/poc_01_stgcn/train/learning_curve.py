"""Learning-curve experiment: does more training data improve trajectory accuracy?
Trains the same ST-GCN on {25%, 50%, 100%} of the train split (15 epochs each) and
reports val ADE/FDE + intent AUC for each. Same val set throughout.
Run: python train/learning_curve.py
"""
import sys, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "train"))
from models.stgcn import STGCN
from train_jaad import JaadDataset, evaluate

def run(frac, epochs, device, batch=64, lr=5e-4):
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    train_ds = JaadDataset("train"); val_ds = JaadDataset("val")
    n = len(train_ds)
    idx = np.random.RandomState(42).permutation(n)[: int(n * frac)]
    sub = Subset(train_ds, idx.tolist())
    tr = DataLoader(sub, batch_size=batch, shuffle=True, num_workers=0)
    va = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=0)
    model = STGCN().to(device)
    ys = np.array([train_ds.samples[i][1] for i in idx])
    pos = (ys == 1).sum(); neg = (ys == 0).sum()
    w = torch.tensor([len(ys)/(2*max(neg,1)), len(ys)/(2*max(pos,1))], dtype=torch.float32).to(device)
    bce = nn.CrossEntropyLoss(weight=w); mse = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best = {"auc": 0.0, "ade": None, "fde": None, "acc": None}
    for ep in range(1, epochs + 1):
        model.train()
        for x, y, fut in tr:
            x, y, fut = x.to(device), y.to(device), fut.to(device)
            out = model(x, return_dict=True)
            loss = bce(out["intent"], y) + 1.5 * mse(out["traj"], fut)
            opt.zero_grad(); loss.backward(); opt.step()
        acc, auc, ade, fde = evaluate(model, va, device)
        if auc > best["auc"]:
            best.update(auc=auc, ade=ade, fde=fde, acc=acc)
    return best

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    for frac in (0.25, 0.5, 1.0):
        b = run(frac, epochs=15, device=device)
        print(f"frac={frac:.2f} | best val AUC={b['auc']:.3f} acc={b['acc']:.3f} ADE={b['ade']:.4f} FDE={b['fde']:.4f}", flush=True)
