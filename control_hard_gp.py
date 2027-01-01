'''Control for the late-signals experiment.
Question: does gp_shift win because of time shifts, or only because its prior is harder?
Control gp_hard: the same GP prior WITHOUT shifts, with the two class curves moved closer
(gap multiplied by k) until the task is as hard as gp_shift.
Reading rule, fixed before the run (accuracy, Wilcoxon over 16 datasets):
- gp_shift beats gp_hard with p < 0.05: shifts bring something beyond difficulty.
- otherwise: no evidence that shifts matter beyond difficulty.
'''
import glob, io, math, queue, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from scipy.stats import wilcoxon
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

# ---------------------------------------------------------------- priors
def rand(g, *shape, lo=0.0, hi=1.0):
    return lo + (hi - lo) * torch.rand(shape, generator=g, device=g.device)

def randn(g, *shape):
    return torch.randn(shape, generator=g, device=g.device)

def pick(g, n):
    return int(torch.randint(n, (1,), generator=g, device=g.device))

def random_kernel(g, B, t):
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
    pos = margin + torch.arange(C, device=x.device) + shift[..., None] * (C - 1)
    pos = pos.clamp(0, x.shape[-1] - 1.001)
    lo = pos.floor().long()
    frac = pos - lo
    return x.gather(-1, lo) * (1 - frac) + x.gather(-1, lo + 1) * frac

def gp_prior(g, max_shift=0.0, k=1.0, B=BATCH, R=ROWS):
    C = [8, 16, 24, 32][pick(g, 4)]
    margin = math.ceil(0.3 * (C - 1)) + 1
    t = torch.arange(-margin, C + margin, device=g.device) / (C - 1)
    shapes, wiggle = random_kernel(g, B, t), random_kernel(g, B, t)
    y = (rand(g, B, R) < rand(g, B, 1, lo=0.3, hi=0.7)).long()
    common = randn(g, B, 1, len(t)) @ shapes.mT
    gap = k * rand(g, B, 1, 1, lo=0.2, hi=1.5)
    curves = common + gap * (randn(g, B, 2, len(t)) @ shapes.mT)
    x = curves.gather(1, y[..., None].expand(B, R, len(t)))
    x = x + rand(g, B, 1, 1, lo=0.1, hi=0.8) * (randn(g, B, R, len(t)) @ wiggle.mT)
    s = rand(g, B, 1, hi=max_shift) * rand(g, B, R, lo=-1, hi=1)
    x = window(x, s, C, margin)
    x = x + rand(g, B, 1, 1, hi=0.3) * randn(g, B, R, C)
    x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
    return x, y.float()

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

def evaluate(models, shifts):
    rows = []
    for d, (xtr, ytr, xte, yte) in series.items():
        for s in shifts:
            for draw in range(3 if s else 1):
                rng = np.random.RandomState(draw)
                a = resample(xtr, rng.uniform(-s, s, len(xtr)))
                b = resample(xte, rng.uniform(-s, s, len(xte)))
                for (name, seed), model in models.items():
                    p = predict(model, a, ytr, b)
                    rows.append(dict(dataset=d, shift=s, draw=draw, model=name, seed=seed,
                                     acc=accuracy_score(yte, p > 0.5), auc=roc_auc_score(yte, p)))
    return pd.DataFrame(rows)

# sanity check: reloaded weights must reproduce the first notebook
old = pd.read_csv(find('results_series.csv'))
keys = ['dataset', 'shift', 'draw', 'model', 'seed']
redo = evaluate({('gp_shift', 0): load('gp_shift', 0, DEVICES[0])}, [0.0, 0.25])
both = redo.merge(old, on=keys, suffixes=('', '_old'))
assert len(both) == len(redo)
gap_max = (both['acc'] - both['acc_old']).abs().max()
print(f'reproduces the first notebook: largest accuracy difference {gap_max:.4f}', flush=True)
assert gap_max < 0.02

# ----------------------------------------------- calibrate the difficulty
@torch.no_grad()
def prior_loss(models, batches=60, **kw):
    g = torch.Generator(DEVICES[0]).manual_seed(77)
    total = 0.0
    for _ in range(batches):
        x, y = gp_prior(g, **kw)
        n = 16 + pick(g, 85)
        target = y[:, n:].reshape(-1).long()
        total += np.mean([F.cross_entropy(m(x, y[:, :n]).reshape(-1, 2), target).item() for m in models])
    return total / batches

gp_models = [load('gp', s, DEVICES[0]) for s in SEEDS]
shift_models = [load('gp_shift', s, DEVICES[0]) for s in SEEDS]
target = prior_loss(shift_models, max_shift=0.3)
print(f'loss of gp models on gp {prior_loss(gp_models):.3f}, of gp_shift models on gp_shift {target:.3f}', flush=True)
lo, hi = 0.05, 1.0
for _ in range(7):
    K = (lo * hi) ** 0.5
    if prior_loss(gp_models, k=K) > target:
        lo = K
    else:
        hi = K
K = (lo * hi) ** 0.5
print(f'chosen gap factor k = {K:.3f}, loss there {prior_loss(gp_models, k=K):.3f}', flush=True)

# ------------------------------------------- train, same settings as before
init_lock = threading.Lock()

def train(seed, device):
    with init_lock:
        torch.manual_seed(seed)
        model = NanoTabPFN(True).to(device)
    g = torch.Generator(device).manual_seed(1000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / STEPS)))
    scaler = torch.amp.GradScaler('cuda')
    t0, losses = time.time(), []
    for step in range(STEPS):
        x, y = gp_prior(g, k=K)
        n = 16 + pick(g, 85)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(x, y[:, :n])
        loss = F.cross_entropy(logits.float().reshape(-1, 2), y[:, n:].reshape(-1).long())
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        losses.append(loss.detach())
    losses = torch.stack(losses).cpu().numpy()
    print(f'gp_hard seed {seed} | loss {losses[:100].mean():.3f} -> {losses[-200:].mean():.3f} | {time.time() - t0:.0f}s', flush=True)
    torch.save({'config': {'positions': True}, 'gap_factor': K, 'state_dict': model.state_dict()}, f'gp_hard_seed{seed}.pt')
    return model.eval()

jobs, hard = queue.Queue(), {}
for seed in SEEDS:
    jobs.put(seed)

def worker(device):
    while True:
        try:
            seed = jobs.get_nowait()
        except queue.Empty:
            return
        hard['gp_hard', seed] = train(seed, device)

with ThreadPoolExecutor(len(DEVICES)) as pool:
    list(pool.map(worker, DEVICES))
assert len(hard) == len(SEEDS)

# --------------------------------------------------------------- compare
new = evaluate(hard, SHIFTS)
res = pd.concat([old, new], ignore_index=True)
res.to_csv('results_with_control.csv', index=False)
NAMES = ['tabular', 'gp', 'gp_hard', 'gp_shift', 'forest']

def report(label, diff):
    print(f'{label}: mean {diff.mean():+.3f}, median {diff.median():+.3f}, better on {(diff > 0).sum()}/{len(diff)}, p={wilcoxon(diff).pvalue:.4f}', flush=True)

for metric in ['acc', 'auc']:
    table = res.groupby(['dataset', 'shift', 'model'])[metric].mean().unstack()[NAMES]
    print(f'MEAN {metric} by shift')
    print(table.groupby('shift').mean().round(3).to_string())
    if metric == 'acc':
        print(table.xs(0.0, level='shift').round(3).to_string())
    at = {s: table.xs(s, level='shift') for s in SHIFTS}
    for s in [0.0, 0.25]:
        report(f'{metric} shift {s}: gp_hard - gp', at[s]['gp_hard'] - at[s]['gp'])
        report(f'{metric} shift {s}: gp_shift - gp_hard', at[s]['gp_shift'] - at[s]['gp_hard'])
        report(f'{metric} shift {s}: gp_shift - forest', at[s]['gp_shift'] - at[s]['forest'])
    growth = (at[0.25]['gp_shift'] - at[0.25]['gp_hard']) - (at[0.0]['gp_shift'] - at[0.0]['gp_hard'])
    report(f'{metric} growth of gp_shift - gp_hard from shift 0 to 0.25', growth)

by_seed = res[res['model'].isin(['gp_hard', 'gp_shift']) & res['shift'].isin([0.0, 0.25])]
print('accuracy by seed')
print(by_seed.groupby(['shift', 'model', 'seed'])['acc'].mean().unstack().round(3).to_string())

# does the control use the order of time?
base = new[new['shift'] == 0.0]['acc'].mean()
mixed = []
for d, (xtr, ytr, xte, yte) in series.items():
    a, b = resample(xtr), resample(xte)
    for draw in range(3):
        perm = np.random.RandomState(draw).permutation(T)
        for model in hard.values():
            mixed.append(accuracy_score(yte, predict(model, a[:, perm], ytr, b[:, perm]) > 0.5))
print(f'gp_hard accuracy change after shuffling time: {np.mean(mixed) - base:+.3f}')
print(f'total runtime {(time.time() - START) / 60:.1f} min')
