"""Score the trained Anomaly Transformer on PSM.
Run from inside the official repo, after fair.py:  python score.py
"""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from model.AnomalyTransformer import AnomalyTransformer
from solver import my_kl_loss


def load(name):
    data = np.genfromtxt("dataset/PSM/" + name, delimiter=",", skip_header=1)
    return np.nan_to_num(data[:, 1:])


full = load("train.csv")
n = int(len(full) * 0.8)
scaler = StandardScaler().fit(full[:n])
val = scaler.transform(full[n:])
test = scaler.transform(load("test.csv"))
labels = load("test_label.csv").ravel().astype(int)

model = AnomalyTransformer(win_size=100, enc_in=25, c_out=25, e_layers=3).cuda()
model.load_state_dict(torch.load("checkpoints_fair_0/PSM_checkpoint.pth"))
model.eval()


@torch.no_grad()
def score(x):
    k = len(x) // 100
    windows = torch.tensor(x[:k * 100].reshape(k, 100, 25), dtype=torch.float32)
    scores = []
    for b in windows.split(64):
        b = b.cuda()
        out, series, prior, _ = model(b)
        error = ((b - out) ** 2).mean(-1)
        gap = 0
        for s, p in zip(series, prior):
            p = p / p.sum(-1, keepdim=True)
            gap = gap + 50 * (my_kl_loss(s, p) + my_kl_loss(p, s))
        scores.append((torch.softmax(-gap, dim=-1) * error).cpu().numpy())
    return np.concatenate(scores).ravel()


threshold = np.quantile(score(val), 0.99)
pred = score(test) > threshold
y = labels[:len(pred)]
print("threshold:", threshold, "flagged %:", 100 * pred.mean())

# K=0 is point-adjust F1, K=100 is point-wise F1
edges = np.flatnonzero(np.diff(np.r_[0, y, 0]))
for K in [0, 20, 50, 100]:
    p = pred.copy()
    for s, e in zip(edges[::2], edges[1::2]):
        if K < 100 and pred[s:e].mean() > K / 100:
            p[s:e] = True
    f1 = 2 * (p & (y == 1)).sum() / (p.sum() + y.sum())
    print("K =", K, "F1 =", round(float(f1), 3))
