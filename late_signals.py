# %% [markdown]
# # Late signals: teaching nanoTabPFN about time
# TabPFN only knows the synthetic world (the **prior**) it was trained in. We change that world and watch what the model learns.
#
# * **H1**: a prior made of Gaussian-process (GP) curves helps on real time series.
# * **H2**: adding random time shifts to that prior helps when real signals are misaligned.
#
# | model | prior | column position encoding |
# |---|---|---|
# | tabular_no_position | random tables | no |
# | tabular | random tables | yes |
# | gp | GP curves | yes |
# | gp_shift | GP curves + time shifts | yes |
#
# H1 compares `gp` with `tabular`, H2 compares `gp_shift` with `gp`. Only the prior changes in each comparison. The position encoding is needed because the original model cannot see column order.
#
# The model and training loop follow the [Prior Labs teaching cookbook](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching). The GP kernel mixtures are inspired by [CauKer](https://arxiv.org/abs/2508.02879), without its causal graph.
# %%
import io, json, math, queue, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from scipy.stats import wilcoxon
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

START = time.time()
DEVICES = [f'cuda:{i}' for i in range(torch.cuda.device_count())] or ['cpu']
T = 32            # time points per series
ROWS = 128        # rows per synthetic table
BATCH = 32        # tables per step
STEPS = 3000
SEEDS = [0, 1, 2]
SHIFTS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
CONFIGS = {'tabular_no_position': ('tabular', False), 'tabular': ('tabular', True),
           'gp': ('gp', True), 'gp_shift': ('gp_shift', True)}
print(torch.__version__, [torch.cuda.get_device_name(d) for d in DEVICES if d != 'cpu'])
# %% [markdown]
# ## 1. The priors
# **Random tables**: hidden causes go through a small random network. Some nodes become columns, another one becomes the label. Column order means nothing.
#
# **GP curves**: each class gets its own random curve. Each row is its class curve, plus a smooth random variation, plus noise.
#
# **GP curves + shifts**: the same, but each row arrives early or late by up to 30% of the window.
# %%
def rand(g, *shape, lo=0.0, hi=1.0):
    return lo + (hi - lo) * torch.rand(shape, generator=g, device=g.device)

def randn(g, *shape):
    return torch.randn(shape, generator=g, device=g.device)

def pick(g, n):
    return int(torch.randint(n, (1,), generator=g, device=g.device))

def tabular_prior(g, C, B=BATCH, R=ROWS):
    acts = [torch.tanh, torch.relu, torch.sin, lambda v: v]
    noise = rand(g, B, 1, 1, lo=0.01, hi=0.3)
    nodes = [randn(g, B, R, 8)]
    for _ in range(2):
        h = nodes[-1]
        w = randn(g, B, h.shape[-1], 32) / math.sqrt(h.shape[-1])
        h = acts[pick(g, 4)](2 * h @ w + randn(g, B, 1, 32))
        nodes.append(h + noise * randn(g, *h.shape))
    score = (nodes[-1] @ randn(g, B, 32, 1)).squeeze(-1)
    nodes = torch.cat(nodes, -1)
    cols = rand(g, B, nodes.shape[-1]).argsort(1)[:, None, :C].expand(B, R, C)
    rank = score.argsort(1).argsort(1).float() / R
    return nodes.gather(2, cols), (rank > rand(g, B, 1, lo=0.3, hi=0.7)).float()

def random_kernel(g, B, t):
    '''Cholesky factor of a random mix of RBF, periodic and linear kernels.'''
    d = (t[:, None] - t[None]).double()
    u = lambda lo, hi: rand(g, B, 1, 1, lo=lo, hi=hi).double()
    rbf = torch.exp(-d ** 2 / (2 * torch.exp(u(math.log(0.04), math.log(0.5))) ** 2))
    per = torch.exp(-2 * torch.sin(math.pi * d / u(0.15, 0.8)) ** 2 / u(0.5, 1.5) ** 2)
    c = u(0, 1)
    lin = 4 * (t[:, None] - c) * (t[None] - c)
    k = u(0, 1) * rbf + u(0, 1) * per + u(0, 0.5) * lin + u(0, 1) * rbf * per
    k = k / k.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
    eye = torch.eye(len(t), device=g.device, dtype=torch.float64)
    return torch.linalg.cholesky(k + 1e-4 * eye).float()

def window(x, shift, C, margin):
    '''Cut C points out of longer curves, starting early or late.'''
    pos = margin + torch.arange(C, device=x.device) + shift[..., None] * (C - 1)
    pos = pos.clamp(0, x.shape[-1] - 1.001)
    lo = pos.floor().long()
    frac = pos - lo
    return x.gather(-1, lo) * (1 - frac) + x.gather(-1, lo + 1) * frac

def gp_prior(g, C, B=BATCH, R=ROWS, max_shift=0.0):
    margin = math.ceil(0.3 * (C - 1)) + 1
    t = torch.arange(-margin, C + margin, device=g.device) / (C - 1)
    shapes, wiggle = random_kernel(g, B, t), random_kernel(g, B, t)
    y = (rand(g, B, R) < rand(g, B, 1, lo=0.3, hi=0.7)).long()
    common = randn(g, B, 1, len(t)) @ shapes.mT
    gap = rand(g, B, 1, 1, lo=0.2, hi=1.5)
    curves = common + gap * (randn(g, B, 2, len(t)) @ shapes.mT)
    x = curves.gather(1, y[..., None].expand(B, R, len(t)))
    x = x + rand(g, B, 1, 1, lo=0.1, hi=0.8) * (randn(g, B, R, len(t)) @ wiggle.mT)
    s = rand(g, B, 1, hi=max_shift) * rand(g, B, R, lo=-1, hi=1)
    x = window(x, s, C, margin)
    x = x + rand(g, B, 1, 1, hi=0.3) * randn(g, B, R, C)
    x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
    return x, y.float()

def sample_prior(kind, g, C=None):
    C = C or [8, 16, 24, 32][pick(g, 4)]
    if kind == 'tabular':
        return tabular_prior(g, C)
    return gp_prior(g, C, max_shift=0.3 if kind == 'gp_shift' else 0.0)
# %%
fig, axes = plt.subplots(3, 4, figsize=(13, 7))
for r, kind in enumerate(['tabular', 'gp', 'gp_shift']):
    g = torch.Generator(DEVICES[0]).manual_seed(4)
    x, y = sample_prior(kind, g, T)
    for c in range(4):
        for i in range(14):
            axes[r, c].plot(x[c, i].cpu(), color='crimson' if y[c, i] else 'royalblue', alpha=0.6, lw=1)
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    axes[r, 0].set_ylabel(kind)
fig.suptitle('Four synthetic tables per prior: one line per row, colour = class')
plt.tight_layout(); plt.savefig('priors.png', dpi=130); plt.show()
# %% [markdown]
# ## 2. The model
# Same design as the course: attention across columns, then across labelled rows. The one addition is an optional embedding that tells the model which column is which.
# %%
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
    def __init__(self, positions, emb=96, layers=4, heads=4):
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
# %% [markdown]
# ## 3. Training
# Every step draws fresh tables, hides some labels and asks the model to fill them in. All models share the same settings and the same number of steps.
# %%
init_lock = threading.Lock()

def train(name, seed, device, steps=STEPS):
    kind, positions = CONFIGS[name]
    with init_lock:
        torch.manual_seed(seed)
        model = NanoTabPFN(positions).to(device)
    g = torch.Generator(device).manual_seed(1000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    amp = device != 'cpu'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    t0, losses = time.time(), []
    for step in range(steps):
        x, y = sample_prior(kind, g)
        n = 16 + pick(g, 85)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            logits = model(x, y[:, :n])
        loss = F.cross_entropy(logits.float().reshape(-1, 2), y[:, n:].reshape(-1).long())
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        losses.append(loss.detach())
    losses = torch.stack(losses).cpu().numpy()
    sec = time.time() - t0
    print(f'{name:19s} seed {seed} | loss {losses[:100].mean():.3f} -> {losses[-200:].mean():.3f} | {sec:.0f}s', flush=True)
    return model.eval(), losses, sec

# quick check that every config trains before the long run
for name in CONFIGS:
    train(name, 0, DEVICES[0], steps=30)
# %% [markdown]
# ## 4. Real data, chosen before seeing any result
# 16 two-class datasets from the UCR archive, resampled to 32 points. We use the official train/test split, with at most 100 training rows and 600 test rows. Three ordinary tables show what the GP priors lose.
# %%
UCR = ['ECG200', 'ECGFiveDays', 'TwoLeadECG', 'GunPoint', 'ItalyPowerDemand', 'MoteStrain',
       'SonyAIBORobotSurface1', 'SonyAIBORobotSurface2', 'Coffee', 'Wafer', 'ToeSegmentation1',
       'BirdChicken', 'Strawberry', 'DistalPhalanxOutlineCorrect', 'PowerCons', 'Chinatown']

def znorm(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)

def resample(x, shift=None):
    '''Resample to T points. A shift moves each row; the edges are padded.'''
    grid = np.linspace(0, 1, T)
    shift = np.zeros(len(x)) if shift is None else shift
    old = np.linspace(0, 1, x.shape[1])
    return znorm(np.stack([np.interp(grid + s, old, row) for row, s in zip(x, shift)]))

def read_ts(text):
    rows, on = [], False
    for line in text.splitlines():
        line = line.strip()
        if on and line:
            values, label = line.rsplit(':', 1)
            rows.append(([float(v) for v in values.split(',')], label))
        on = on or line.lower().startswith('@data')
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

def subsample(x, y, n):
    if len(y) <= n:
        return x, y
    keep, _ = train_test_split(np.arange(len(y)), train_size=min(n, len(y) - 2), stratify=y, random_state=0)
    return x[keep], y[keep]

def load_ucr(name):
    url = f'https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip'
    for attempt in range(4):
        try:
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()))
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3)
    parts = []
    for split, cap in [('TRAIN', 100), ('TEST', 600)]:
        file = next(f for f in z.namelist() if f.endswith(f'{name}_{split}.ts'))
        x, y = read_ts(z.read(file).decode('utf-8', 'ignore'))
        parts += subsample(x, y, cap)
    xtr, ytr, xte, yte = parts
    classes = sorted(set(ytr))
    assert len(classes) == 2 and not np.isnan(xtr).any() and not np.isnan(xte).any(), name
    return xtr, (ytr == classes[1]).astype(int), xte, (yte == classes[1]).astype(int)

with ThreadPoolExecutor(4) as pool:
    series = dict(zip(UCR, pool.map(load_ucr, UCR)))
for k, v in series.items():
    print(f'{k:30s} train {v[0].shape} test {v[2].shape}')
# %% [markdown]
# ## 5. Train all models
# %%
jobs, runs = queue.Queue(), {}
for seed in SEEDS:
    for name in CONFIGS:
        jobs.put((name, seed))

def worker(device):
    while True:
        try:
            name, seed = jobs.get_nowait()
        except queue.Empty:
            return
        runs[name, seed] = train(name, seed, device)

t0 = time.time()
with ThreadPoolExecutor(len(DEVICES)) as pool:
    list(pool.map(worker, DEVICES))
assert len(runs) == len(SEEDS) * len(CONFIGS)
print(f'training took {(time.time() - t0) / 60:.1f} min on {len(DEVICES)} device(s)')
for (name, seed), (model, _, _) in runs.items():
    torch.save({'config': {'positions': CONFIGS[name][1]}, 'state_dict': model.state_dict()}, f'{name}_seed{seed}.pt')
# %% [markdown]
# ## 6. Evaluation
# We move every real series, in training and test rows, by a random amount up to ±s. The shift is drawn three times per level. Edges are padded here, while the prior reveals new parts of the curve, so the test does not copy the training trick.
# %%
@torch.no_grad()
def predict(model, xtr, ytr, xte):
    dev = next(model.parameters()).device
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)[None]
    out = []
    for i in range(0, len(xte), 300):
        x = torch.cat([f(xtr), f(xte[i:i + 300])], 1)
        out.append(model(x, f(ytr)).softmax(-1)[0, :, 1].cpu().numpy())
    return np.concatenate(out)

BASELINES = {
    'logistic': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    'forest': lambda: RandomForestClassifier(200, random_state=0, n_jobs=-1),
    '1-NN': lambda: KNeighborsClassifier(1)}

def score_all(data, info):
    xtr, ytr, xte, yte = data
    rows = []
    def add(name, seed, p):
        rows.append(dict(info, model=name, seed=seed, acc=accuracy_score(yte, p > 0.5), auc=roc_auc_score(yte, p)))
    for (name, seed), (model, _, _) in runs.items():
        add(name, seed, predict(model, xtr, ytr, xte))
    for name, make in BASELINES.items():
        add(name, 0, make().fit(xtr, ytr).predict_proba(xte)[:, 1])
    return rows

records = []
for d, (xtr, ytr, xte, yte) in series.items():
    for s in SHIFTS:
        for draw in range(3 if s else 1):
            rng = np.random.RandomState(draw)
            a = resample(xtr, rng.uniform(-s, s, len(xtr)))
            b = resample(xte, rng.uniform(-s, s, len(xte)))
            records += score_all((a, ytr, b, yte), dict(dataset=d, shift=s, draw=draw))
res = pd.DataFrame(records)
res.to_csv('results_series.csv', index=False)

per = res.groupby(['dataset', 'shift', 'model'])[['acc', 'auc']].mean().reset_index()
ORDER = list(CONFIGS) + list(BASELINES)
acc = per.pivot_table(index=['dataset', 'shift'], columns='model', values='acc')[ORDER]
auc = per.pivot_table(index=['dataset', 'shift'], columns='model', values='auc')[ORDER]
print('ACCURACY, no shift'); print(acc.xs(0.0, level='shift').round(3).to_string())
print('MEAN ACCURACY by shift'); print(acc.groupby('shift').mean().round(3).to_string())
print('MEAN AUC by shift'); print(auc.groupby('shift').mean().round(3).to_string())
# %% [markdown]
# ### Testing the hypotheses
# One number per dataset, averaged over seeds and shift draws, then a two-sided Wilcoxon test over the 16 datasets. Accuracy is the main metric.
# %%
def report(label, diff):
    p = wilcoxon(diff).pvalue
    print(f'{label}: mean {diff.mean():+.3f}, median {diff.median():+.3f}, better on {(diff > 0).sum()}/{len(diff)}, p={p:.4f}')
    return dict(test=label, mean=diff.mean(), wins=int((diff > 0).sum()), n=len(diff), p=p)

tests = []
for metric, table in [('acc', acc), ('auc', auc)]:
    at = lambda s: table.xs(s, level='shift')
    tests.append(report(f'{metric} position encoding alone, tabular - tabular_no_position, no shift', at(0.0)['tabular'] - at(0.0)['tabular_no_position']))
    tests.append(report(f'{metric} H1 gp - tabular, no shift', at(0.0)['gp'] - at(0.0)['tabular']))
    gain = {s: at(s)['gp_shift'] - at(s)['gp'] for s in SHIFTS}
    tests.append(report(f'{metric} cost of shifts, gp_shift - gp, no shift', gain[0.0]))
    tests.append(report(f'{metric} gp_shift - gp at shift 0.25', gain[0.25]))
    tests.append(report(f'{metric} H2 growth of that gap from shift 0 to 0.25', gain[0.25] - gain[0.0]))
pd.DataFrame(tests).to_csv('tests.csv', index=False)
print('gp_shift - gp at shift 0.25 by seed:')
by_seed = res[res['shift'] == 0.25].groupby(['model', 'seed'])['acc'].mean().unstack()
print((by_seed.loc['gp_shift'] - by_seed.loc['gp']).round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
colors = {'tabular_no_position': '0.7', 'tabular': '0.35', 'gp': 'royalblue', 'gp_shift': 'crimson', 'forest': 'seagreen'}
mean = acc.groupby('shift').mean()
for name, color in colors.items():
    axes[0].plot([100 * s for s in SHIFTS], mean[name], marker='o', color=color, label=name, ls='--' if name == 'forest' else '-')
axes[0].set(xlabel='maximum shift (% of the series)', ylabel='mean accuracy, 16 UCR datasets', title='How each model copes with late signals')
axes[0].legend()
gap = acc['gp_shift'] - acc['gp']
late = gap.xs(0.25, level='shift').sort_values()
axes[1].barh(late.index, late, color=['crimson' if v > 0 else 'royalblue' for v in late])
axes[1].axvline(0, color='black', lw=0.8)
axes[1].set(title='gp_shift minus gp, at 25% shift', xlabel='accuracy difference')
plt.tight_layout(); plt.savefig('results.png', dpi=130); plt.show()
# %% [markdown]
# ### Does the model really use the order of time?
# We shuffle the time points, in the same way for every row. If a model uses time order, its accuracy should drop.
# %%
rows = []
for d, (xtr, ytr, xte, yte) in series.items():
    a, b = resample(xtr), resample(xte)
    for draw in range(3):
        perm = np.random.RandomState(draw).permutation(T)
        for (name, seed), (model, _, _) in runs.items():
            rows.append(dict(dataset=d, model=name, acc=accuracy_score(yte, predict(model, a[:, perm], ytr, b[:, perm]) > 0.5)))
shuffled = pd.DataFrame(rows).groupby(['dataset', 'model'])['acc'].mean().unstack()
drop = shuffled - acc.xs(0.0, level='shift')[list(CONFIGS)]
drop.to_csv('shuffle_drop.csv')
print('accuracy change after shuffling time:'); print(drop.mean().round(3).to_string())
# %% [markdown]
# ### What do we lose on ordinary tables?
# %%
def small_tables():
    yield ('breast_cancer',) + load_breast_cancer(return_X_y=True)
    x, y = load_wine(return_X_y=True)
    yield 'wine_0_vs_rest', x, (y == 0).astype(int)
    yield 'wine_1_vs_rest', x, (y == 1).astype(int)

rows = []
for name, x, y in small_tables():
    for split in range(5):
        xtr, xte, ytr, yte = train_test_split(x, y, train_size=60, stratify=y, random_state=split)
        rows += score_all((xtr, ytr, xte, yte), dict(dataset=name, split=split))
tab = pd.DataFrame(rows)
tab.to_csv('results_tables.csv', index=False)
print(tab.pivot_table(index='dataset', columns='model', values='acc')[ORDER].round(3).to_string())
# %% [markdown]
# ## 7. Load the shared weights
# %%
saved = torch.load('gp_shift_seed0.pt', map_location='cpu')
model = NanoTabPFN(**saved['config']).eval()
model.load_state_dict(saved['state_dict'])
xtr, ytr, xte, yte = series['GunPoint']
p = predict(model, resample(xtr), ytr, resample(xte))
print('GunPoint accuracy with reloaded weights:', round(accuracy_score(yte, p > 0.5), 3))
print(f'total runtime {(time.time() - START) / 60:.1f} min')
