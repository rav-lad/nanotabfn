'''What did late signals teach the model? Runs on a laptop CPU (7 minutes on 2 cores), no download.

Synthetic tasks built from smooth random curves, 100 labelled rows, 300 to predict:
  linear   one curve per class
  two      two curves per class
  xor      two curves with random signs, the class is whether the signs agree
Writes boundaries.csv and boundaries.png.
'''
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).parent
MODELS, SEEDS, N_TRAIN = ['official', 'gp', 'gp_hard', 'gp_shift'], [0, 1, 2], 100

class Layer(nn.Module):
    def __init__(self, emb, heads):
        super().__init__()
        self.cols = nn.MultiheadAttention(emb, heads, batch_first=True)
        self.rows = nn.MultiheadAttention(emb, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(emb, 4 * emb), nn.GELU(), nn.Linear(4 * emb, emb))
        self.n1, self.n2, self.n3 = nn.LayerNorm(emb), nn.LayerNorm(emb), nn.LayerNorm(emb)

    def forward(self, h, n_train):
        B, R, C, E = h.shape
        h = h.reshape(B * R, C, E)
        h = self.n1(h + self.cols(h, h, h, need_weights=False)[0])
        h = h.reshape(B, R, C, E).transpose(1, 2).reshape(B * C, R, E)
        known = h[:, :n_train]
        h = self.n2(h + self.rows(h, known, known, need_weights=False)[0])
        h = h.reshape(B, C, R, E).transpose(1, 2)
        return self.n3(h + self.mlp(h))

class NanoTabPFN(nn.Module):
    def __init__(self, positions, emb=96, layers=4, heads=4, T=32):
        super().__init__()
        self.x_enc, self.y_enc = nn.Linear(1, emb), nn.Linear(1, emb)
        self.pos = nn.Parameter(0.02 * torch.randn(T, emb)) if positions else None
        self.layers = nn.ModuleList([Layer(emb, heads) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(emb, 4 * emb), nn.GELU(), nn.Linear(4 * emb, 2))

    def forward(self, x, y_train):
        n = y_train.shape[1]
        mean, std = x[:, :n].mean(1, keepdim=True), x[:, :n].std(1, keepdim=True)
        x = ((x - mean) / (std + 1e-6)).clamp(-10, 10)
        h = self.x_enc(x[..., None])
        if self.pos is not None:
            h = h + self.pos[:x.shape[2]]
        y = F.pad(2 * y_train - 1, (0, x.shape[1] - n))
        h = torch.cat([h, self.y_enc(y[..., None])[:, :, None]], 2)
        for layer in self.layers:
            h = layer(h, n)
        return self.out(h[:, n:, -1])

def load(name, seed):
    saved = torch.load(HERE / 'weights' / f'{name}_seed{seed}.pt', map_location='cpu', weights_only=True)
    model = NanoTabPFN(**saved['config']).eval()
    model.load_state_dict(saved['state_dict'])
    return model

@torch.no_grad()
def predict(model, xtr, ytr, xte):
    x = torch.tensor(np.concatenate([xtr, xte]), dtype=torch.float32)[None]
    return model(x, torch.tensor(ytr, dtype=torch.float32)[None]).softmax(-1)[0, :, 1].numpy()

def smooth(rng, n, C):
    t = np.arange(C) / (C - 1)
    K = np.exp(-(t[:, None] - t[None]) ** 2 / (2 * 0.15 ** 2)) + 1e-4 * np.eye(C)
    return rng.standard_normal((n, C)) @ np.linalg.cholesky(K).T

def make_task(kind, seed, noise, C, N=400):
    rng = np.random.default_rng(seed)
    y, sign = np.tile([0, 1], N // 2), rng.integers(0, 2, N) * 2 - 1
    c = 1.2 * smooth(rng, 4, C)
    e = noise * smooth(rng, N, C) + 0.1 * rng.standard_normal((N, C))
    x = {'linear': lambda: c[y],
         'two': lambda: c[2 * y + (sign > 0)],
         'xor': lambda: sign[:, None] * c[0] + (sign * (2 * y - 1))[:, None] * c[1]}[kind]()
    return x + e, y, c

if __name__ == '__main__':
    models = {(m, s): load(m, s) for m in MODELS for s in SEEDS}
    rows = []
    for kind in ['linear', 'two', 'xor']:
        for noise in [0.5, 1.0, 1.5]:
            for C in [16, 32]:
                for draw in range(20):
                    x, y, _ = make_task(kind, 1000 + draw, noise, C)
                    for (m, s), model in models.items():
                        p = predict(model, x[:N_TRAIN], y[:N_TRAIN], x[N_TRAIN:])
                        rows.append(dict(task=kind, noise=noise, columns=C, draw=draw, model=m, seed=s,
                                         acc=((p > 0.5) == y[N_TRAIN:]).mean()))
    res = pd.DataFrame(rows)
    res.to_csv(HERE / 'boundaries.csv', index=False, float_format='%.4f')
    print((100 * res.groupby(['task', 'model'])['acc'].mean().unstack()[MODELS]).round(1).to_string())
    print((100 * res.groupby(['task', 'noise', 'columns', 'model'])['acc'].mean().unstack()[MODELS]).round(1).to_string())

    # one xor task, seen on the plane of its two curves
    x, y, c = make_task('xor', 3, 0.5, 16)
    g = np.linspace(-2.2, 2.2, 121)
    U, V = np.meshgrid(g, g)
    plane = U.ravel()[:, None] * c[0] + V.ravel()[:, None] * c[1]
    at = (x @ np.linalg.pinv(c[:2]))[:N_TRAIN]
    cmap = LinearSegmentedColormap.from_list('', ['#f47230', '#ffffff', '#257de0'])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7))
    for ax, m, title in zip(axes, ['gp', 'gp_shift'], ['gp: always on time', 'gp_shift: early or late']):
        p = predict(models[m, 0], x[:N_TRAIN], y[:N_TRAIN], plane).reshape(U.shape)
        ax.imshow(p, origin='lower', extent=[-2.2, 2.2] * 2, cmap=cmap, vmin=0, vmax=1, alpha=0.6, interpolation='bilinear')
        ax.scatter(*at.T, c=np.where(y[:N_TRAIN] == 1, '#257de0', '#f47230'), s=26, ec='white', lw=0.8)
        ax.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc='left', fontsize=13, color='#191919')
    plt.tight_layout(); plt.savefig(HERE / 'boundaries.png', dpi=150, facecolor='white')
