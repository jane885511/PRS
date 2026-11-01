"""Train ST-GCN intent+trajectory on REAL JAAD pose sequences (data/jaad_poses).

Each video .npz holds samples: poses (20,17,3), intent int, future (16,2).
Run: python train/train_jaad.py --device cuda --epochs 40
"""
import argparse, glob, sys
from pathlib import Path
import numpy as np
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from models.stgcn import STGCN  # noqa: E402

POSE_DIR = REPO_ROOT / "data" / "jaad_poses"

class JaadDataset(Dataset):
    def __init__(self, split, pad_aug_prob: float = 0.0):
        """pad_aug_prob: probability of simulating tracker padding (truncate history to k
        frames, front-pad with the oldest kept frame — exactly data/tracker.py behavior).
        Recommended ~0.5 for training splits to make the model robust to short track histories."""
        self.pad_aug_prob = pad_aug_prob
        self.samples = []
        for f in sorted(glob.glob(str(POSE_DIR / split / "*.npz"))):
            z = np.load(f, allow_pickle=True)
            for k in z.files:
                d = z[k]
                if isinstance(d, np.ndarray) and d.shape == ():
                    d = d.item()  # 0-d object array wrapping dict
                self.samples.append((np.asarray(d["poses"], dtype=np.float32),
                                     int(d["intent"]),
                                     np.asarray(d["future"], dtype=np.float32)))
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        poses, intent, future = self.samples[i]
        T = poses.shape[0]
        if self.pad_aug_prob > 0 and random.random() < self.pad_aug_prob:
            k = random.randint(3, T - 1)          # keep last k real frames
            poses = np.concatenate([np.repeat(poses[T-k:T-k+1], T-k, axis=0), poses[T-k:]], axis=0)
        # (20,17,3) -> (3,20,17,1): channels = x, y, conf
        x = np.transpose(poses, (2,0,1))[:,:, :, None].copy()   # (3,T,V,1)
        return (torch.from_numpy(x).float(),
                torch.tensor(intent, dtype=torch.long),
                torch.from_numpy(future.copy()).float())

def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    ade_sum = fde_sum = n = 0
    with torch.no_grad():
        for x, y, fut in loader:
            x = x.to(device)
            out = model(x, return_dict=True)
            p = torch.softmax(out["intent"], dim=-1)[:,1].cpu().numpy()
            traj = out["traj"].cpu().numpy()
            ys.extend(y.numpy().tolist()); ps.extend(p.tolist())
            d = np.linalg.norm(traj - fut.numpy(), axis=-1)  # (N,16)
            ade_sum += d.mean(axis=1).sum(); fde_sum += d[:,-1].sum(); n += len(d)
    ys = np.array(ys); ps = np.array(ps)
    acc = ((ps > 0.5).astype(int) == ys).mean()
    # AUC via rank statistic
    pos = ps[ys==1]; neg = ps[ys==0]
    if len(pos) and len(neg):
        auc = (pos[:,None] > neg[None,:]).mean() + 0.5*(pos[:,None] == neg[None,:]).mean()
    else:
        auc = float("nan")
    return acc, auc, ade_sum/max(n,1), fde_sum/max(n,1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print("device:", device)
    train_ds = JaadDataset("train", pad_aug_prob=0.5); val_ds = JaadDataset("val")
    print(f"train samples: {len(train_ds)} | val samples: {len(val_ds)}")
    tr_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    model = STGCN().to(device)

    # class imbalance weight
    ys = np.array([s[1] for s in train_ds.samples])
    pos = (ys==1).sum(); neg = (ys==0).sum()
    w = torch.tensor([len(ys)/(2*max(neg,1)), len(ys)/(2*max(pos,1))], dtype=torch.float32).to(device)
    print(f"class balance: pos={pos} neg={neg} w={w.tolist()}")

    bce = nn.CrossEntropyLoss(weight=w)
    mse = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    ckpt_dir = PROJECT_ROOT / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    best_auc = 0.0
    best_score = -1e9
    last_model_state = None
    last_metrics = None
    for ep in range(1, args.epochs+1):
        model.train()
        tl = 0.0
        for x, y, fut in tr_loader:
            x, y, fut = x.to(device), y.to(device), fut.to(device)
            out = model(x, return_dict=True)
            loss = bce(out["intent"], y) + 1.5 * mse(out["traj"], fut)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(x)
        sched.step()
        acc, auc, ade, fde = evaluate(model, va_loader, device)
        mark = ""
        score = auc - 2.0 * ade  # combined selection: intent quality AND trajectory accuracy
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "epoch": ep, "val_auc": auc,
                        "val_ade": ade, "val_fde": fde},
                       ckpt_dir / "jaad_best.pth")
            mark = "  <- best"
        last_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        last_metrics = {"epoch": ep, "val_auc": auc, "val_ade": ade, "val_fde": fde}
        print(f"ep {ep}/{args.epochs} | loss {tl/len(tr_loader.dataset):.4f} | val acc {acc:.3f} auc {auc:.3f} ADE {ade:.4f} FDE {fde:.4f}{mark}", flush=True)
    if last_model_state is not None:
        torch.save({'model': last_model_state, **last_metrics},
                   ckpt_dir / 'jaad_last.pth')

    print(f"BEST val AUC: {best_auc:.3f}")

if __name__ == "__main__":
    main()
