'''Official baselines for the late-signals experiment.

official         Prior Labs random-MLP prior (cookbook pretrain_nanotabpfn), given the SAME format and amount
                 of training data as the GP models: 3000 steps x 32 tables, 128 rows, 8 to 32 columns, 2 classes.
                 Same model as the GP models, position encoding included, so only the prior differs.
official_no_pos  Same, without position encoding (the original architecture).
course_exact     The large model of the DeepLearning.AI notebook with its own prior and settings:
                 2 columns, 50 rows, line + sine boundaries, 1500 steps. A reference, not a matched comparison.

Reading rule, fixed before the run (accuracy, Wilcoxon over 16 datasets, no added shift):
gp_shift beats the official prior if gp_shift - official is positive with p < 0.05. Otherwise we do not claim it.
'''
import glob, io, math, queue, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from scipy.stats import wilcoxon
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

START = time.time()
DEVICES = [f'cuda:{i}' for i in range(torch.cuda.device_count())]
T, ROWS, BATCH, STEPS = 32, 128, 32, 3000
SEEDS = [0, 1, 2]
SHIFTS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
print(torch.__version__, DEVICES, flush=True)

def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    assert hits, f'{name} not found in /kaggle/input'
    return hits[0]

# ------------------------------------------------------- official priors
def pick(g, n):
    return int(torch.randint(n, (1,), generator=g, device=g.device))

def official_prior(g, num_features, B=BATCH, num_rows=ROWS, max_classes=2):
    '''sample_prior_batch from the Prior Labs cookbook, moved to the GPU. Only the table format changes.'''
    dev = g.device
    randn = lambda *s: torch.randn(s, generator=g, device=dev)
    rand = lambda *s: torch.rand(s, generator=g, device=dev)
    rint = lambda lo, hi, *s: torch.randint(lo, hi + 1, s, generator=g, device=dev)
    x = randn(B, num_rows, num_features)
    depth, width = 1 + pick(g, 3), 8 + pick(g, 25)
    act = rint(0, 2, B).view(B, 1, 1)
    h, in_dim = x, num_features
    for _ in range(depth):
        W = randn(B, in_dim, width) / math.sqrt(in_dim)
        W = W * (rand(B, in_dim, width) > 0.3)
        h = torch.bmm(h, W) + 0.1 * randn(B, 1, width)
        h = torch.where(act == 0, torch.tanh(h), torch.where(act == 1, torch.relu(h), h))
        in_dim = width
    f = torch.bmm(h, randn(B, in_dim, 1) / math.sqrt(in_dim)).squeeze(-1)
    f = f + 0.3 * rand(B, 1) * randn(B, num_rows)
    f = (f - f.mean(1, keepdim=True)) / (f.std(1, keepdim=True) + 1e-8)
    q = (0.15 + 0.7 * rand(B, max_classes - 1)).sort(dim=1).values
    cuts = (q * num_rows).long()
    ranks = f.argsort(dim=1).argsort(dim=1)
    y = (ranks.unsqueeze(-1) >= cuts.unsqueeze(1)).sum(-1)
    perm = rand(B, max_classes).argsort(dim=1)
    return x, torch.gather(perm, 1, y).float()

def course_prior(g, B=32, num_rows=50, noise_std=0.1):
    '''The richer prior of the DeepLearning.AI notebook: a line plus a sine wave in 2D.'''
    dev = g.device
    randn = lambda *s: torch.randn(s, generator=g, device=dev)
    rand = lambda *s: torch.rand(s, generator=g, device=dev)
    a, b = randn(B, 1), randn(B, 1)
    amp, w, phi = 2 * rand(B, 1), 0.5 + 4.5 * rand(B, 1), 2 * math.pi * rand(B, 1)
    boundary = lambda t: a + b * t + amp * torch.sin(w * t + phi)
    x1 = randn(B, num_rows)
    x2 = boundary(x1) + randn(B, num_rows)
    y = (x2 + noise_std * randn(B, num_rows) > boundary(x1)).float()
    return torch.stack([x1, x2], dim=-1), y

# ----------------------------------------------------------------- model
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

def load(name, seed, device):
    saved = torch.load(find(f'{name}_seed{seed}.pt'), map_location='cpu')
    model = NanoTabPFN(**saved['config'])
    model.load_state_dict(saved['state_dict'])
    return model.to(device).eval()

# ------------------------------------------------------------- real data
UCR = ['ECG200', 'ECGFiveDays', 'TwoLeadECG', 'GunPoint', 'ItalyPowerDemand', 'MoteStrain',
       'SonyAIBORobotSurface1', 'SonyAIBORobotSurface2', 'Coffee', 'Wafer', 'ToeSegmentation1',
       'BirdChicken', 'Strawberry', 'DistalPhalanxOutlineCorrect', 'PowerCons', 'Chinatown']

def znorm(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)

def resample(x, shift=None):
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
    assert len(classes) == 2, name
    return xtr, (ytr == classes[1]).astype(int), xte, (yte == classes[1]).astype(int)

with ThreadPoolExecutor(4) as pool:
    series = dict(zip(UCR, pool.map(load_ucr, UCR)))

@torch.no_grad()
def predict(model, xtr, ytr, xte):
    dev = next(model.parameters()).device
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)[None]
    out = []
    for i in range(0, len(xte), 300):
        x = torch.cat([f(xtr), f(xte[i:i + 300])], 1)
        out.append(model(x, f(ytr)).softmax(-1)[0, :, 1].cpu().numpy())
    return np.concatenate(out)

def scores(models, xtr, ytr, xte, yte, info):
    rows = []
    for (name, seed), model in models.items():
        p = predict(model, xtr, ytr, xte)
        rows.append(dict(info, model=name, seed=seed, acc=accuracy_score(yte, p > 0.5), auc=roc_auc_score(yte, p)))
    return rows

def evaluate(models, shifts):
    rows = []
    for d, (xtr, ytr, xte, yte) in series.items():
        for s in shifts:
            for draw in range(3 if s else 1):
                rng = np.random.RandomState(draw)
                a = resample(xtr, rng.uniform(-s, s, len(xtr)))
                b = resample(xte, rng.uniform(-s, s, len(xte)))
                rows += scores(models, a, ytr, b, yte, dict(dataset=d, shift=s, draw=draw))
    return pd.DataFrame(rows)

# sanity check: reloaded weights must reproduce the earlier scores
old = pd.read_csv(find('results_with_control.csv'))
keys = ['dataset', 'shift', 'draw', 'model', 'seed']
redo = evaluate({('gp_shift', 0): load('gp_shift', 0, DEVICES[0])}, [0.0, 0.25])
both = redo.merge(old, on=keys, suffixes=('', '_old'))
assert len(both) == len(redo)
gap_max = (both['acc'] - both['acc_old']).abs().max()
print(f'reproduces earlier scores: largest accuracy difference {gap_max:.4f}', flush=True)
assert gap_max < 0.02

# -------------------------------------------------------------- training
init_lock = threading.Lock()

def train(name, seed, device, steps=None):
    exact = name == 'course_exact'
    steps = steps or (1500 if exact else STEPS)
    with init_lock:
        torch.manual_seed(seed)
        model = NanoTabPFN(name == 'official').to(device)
    g = torch.Generator(device).manual_seed(1000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3 if exact else 5e-4)
    warm = (lambda s: 1.0) if exact else (lambda s: min(1, (s + 1) / 200))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warm(s) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    scaler = torch.amp.GradScaler('cuda', enabled=not exact)
    t0, losses = time.time(), []
    for step in range(steps):
        if exact:
            x, y = course_prior(g)
            n = 10 + pick(g, 38)
        else:
            x, y = official_prior(g, [8, 16, 24, 32][pick(g, 4)])
            n = 16 + pick(g, 85)
        with torch.autocast('cuda', dtype=torch.float16, enabled=not exact):
            logits = model(x, y[:, :n])
        loss = F.cross_entropy(logits.float().reshape(-1, 2), y[:, n:].reshape(-1).long())
        opt.zero_grad()
        scaler.scale(loss).backward()
        if not exact:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        losses.append(loss.detach())
    losses = torch.stack(losses).cpu().numpy()
    print(f'{name:15s} seed {seed} | loss {losses[:100].mean():.3f} -> {losses[-200:].mean():.3f} | {time.time() - t0:.0f}s', flush=True)
    if steps >= 1500:
        torch.save({'config': {'positions': name == 'official'}, 'state_dict': model.state_dict()}, f'{name}_seed{seed}.pt')
    return model.eval()

NAMES = ['official', 'official_no_pos', 'course_exact']
for name in NAMES:
    train(name, 0, DEVICES[0], steps=20)

jobs, new_models = queue.Queue(), {}
for name in NAMES:
    for seed in SEEDS:
        jobs.put((name, seed))

def worker(device):
    while True:
        try:
            name, seed = jobs.get_nowait()
        except queue.Empty:
            return
        new_models[name, seed] = train(name, seed, device)

with ThreadPoolExecutor(len(DEVICES)) as pool:
    list(pool.map(worker, DEVICES))
assert len(new_models) == len(NAMES) * len(SEEDS)

# --------------------------------------------------------------- compare
new = evaluate(new_models, SHIFTS)
res = pd.concat([old, new], ignore_index=True)
res.to_csv('results_all.csv', index=False)
SHOW = ['course_exact', 'official_no_pos', 'official', 'tabular', 'gp', 'gp_hard', 'gp_shift', 'forest']

def report(label, diff):
    print(f'{label}: mean {diff.mean():+.3f}, median {diff.median():+.3f}, better on {(diff > 0).sum()}/{len(diff)}, p={wilcoxon(diff).pvalue:.4f}', flush=True)

for metric in ['acc', 'auc']:
    table = res.groupby(['dataset', 'shift', 'model'])[metric].mean().unstack()[SHOW]
    print(f'MEAN {metric} by shift')
    print(table.groupby('shift').mean().round(3).to_string())
    if metric == 'acc':
        print(table.xs(0.0, level='shift').round(3).to_string())
    for s in [0.0, 0.25]:
        at = table.xs(s, level='shift')
        report(f'{metric} shift {s}: gp_shift - official', at['gp_shift'] - at['official'])
        report(f'{metric} shift {s}: gp - official', at['gp'] - at['official'])
        report(f'{metric} shift {s}: gp_shift - course_exact', at['gp_shift'] - at['course_exact'])
        report(f'{metric} shift {s}: official - official_no_pos', at['official'] - at['official_no_pos'])

print('accuracy by seed')
keep = res[res['model'].isin(NAMES + ['gp_shift']) & res['shift'].isin([0.0, 0.25])]
print(keep.groupby(['shift', 'model', 'seed'])['acc'].mean().unstack().round(3).to_string())

# ordinary tables, where the official prior should have the advantage
models = dict(new_models)
for seed in SEEDS:
    for name in ['gp', 'gp_shift', 'tabular']:
        models[name, seed] = load(name, seed, DEVICES[0])
x, y = load_wine(return_X_y=True)
tables = {'breast_cancer': load_breast_cancer(return_X_y=True), 'wine_0_vs_rest': (x, (y == 0).astype(int)), 'wine_1_vs_rest': (x, (y == 1).astype(int))}
rows = []
for name, (x, y) in tables.items():
    for split in range(5):
        xtr, xte, ytr, yte = train_test_split(x, y, train_size=60, stratify=y, random_state=split)
        rows += scores(models, xtr, ytr, xte, yte, dict(dataset=name, split=split))
tab = pd.DataFrame(rows)
tab.to_csv('results_tables_all.csv', index=False)
print('ORDINARY TABLES, accuracy')
print(tab.pivot_table(index='dataset', columns='model', values='acc').round(3).to_string())
print(f'total runtime {(time.time() - START) / 60:.1f} min')
