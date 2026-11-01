"""Does the trajectory prediction improve with more observed frames per track?

Simulates the live-demo tracker behavior: a track seen for only k frames gets its
history front-padded with the oldest frame (tracker.py get_pose_sequence logic).
We measure val ADE/FDE as a function of real history length k in {3,5,10,15,20}.
Run: python train/history_len_probe.py
"""
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "train"))
from models.stgcn import STGCN
from train_jaad import JaadDataset

ckpt = torch.load(ROOT / "checkpoints" / "jaad_best.pth", map_location="cpu", weights_only=False)
model = STGCN(); model.load_state_dict(ckpt["model"]); model.eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev)

ds = JaadDataset("val")
T = 20
print("k_real |  ADE   |  FDE   (padded history, tracker-style)", flush=True)
for k in (3, 5, 8, 12, 15, 20):
    ade_sum = fde_sum = n = 0
    with torch.no_grad():
        for i in range(0, len(ds)):
            x, y, fut = ds[i]
            seq = x.numpy()  # (3,20,17,1)
            if k < T:
                pad = seq[:, :1].repeat(T - k, axis=1)   # duplicate oldest frame
                seq = np.concatenate([pad, seq[:, T-k:]], axis=1)
            xt = torch.from_numpy(seq).unsqueeze(0).to(dev)
            out = model(xt, return_dict=True)
            traj = out["traj"].cpu().numpy()[0]
            d = np.linalg.norm(traj - fut.numpy(), axis=-1)
            ade_sum += d.mean(); fde_sum += d[-1]; n += 1
    print(f"{k:5d}  | {ade_sum/n:.4f} | {fde_sum/n:.4f}", flush=True)
