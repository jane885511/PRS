"""Evaluate best JAAD checkpoint on the TEST split."""
import sys, glob
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.stgcn import STGCN
sys.path.insert(0, str(ROOT / "train"))
from train_jaad import JaadDataset

ckpt = torch.load(ROOT / "checkpoints" / "jaad_best.pth", map_location="cpu", weights_only=False)
print(f"ckpt: epoch={ckpt['epoch']} val_auc={ckpt['val_auc']:.3f}")
model = STGCN()
model.load_state_dict(ckpt["model"])
model.eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev)

test_ds = JaadDataset("test")
print("test samples:", len(test_ds))
loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=0)
ys, ps = [], []
ade_sum = fde_sum = n = 0
with torch.no_grad():
    for x, y, fut in loader:
        x = x.to(dev)
        out = model(x, return_dict=True)
        p = torch.softmax(out["intent"], dim=-1)[:,1].cpu().numpy()
        traj = out["traj"].cpu().numpy()
        ys.extend(y.numpy().tolist()); ps.extend(p.tolist())
        d = np.linalg.norm(traj - fut.numpy(), axis=-1)
        ade_sum += d.mean(axis=1).sum(); fde_sum += d[:,-1].sum(); n += len(d)
ys = np.array(ys); ps = np.array(ps)
acc = ((ps > 0.5).astype(int) == ys).mean()
pos = ps[ys==1]; neg = ps[ys==0]
auc = (pos[:,None] > neg[None,:]).mean() + 0.5*(pos[:,None] == neg[None,:]).mean()
print(f"TEST: acc={acc:.3f} auc={auc:.3f} ADE={ade_sum/n:.4f} FDE={fde_sum/n:.4f}")
# precision/recall at 0.5
pred = (ps > 0.5).astype(int)
tp = ((pred==1)&(ys==1)).sum(); fp = ((pred==1)&(ys==0)).sum(); fn = ((pred==0)&(ys==1)).sum()
print(f"precision={tp/(tp+fp):.3f} recall={tp/(tp+fn):.3f}")
