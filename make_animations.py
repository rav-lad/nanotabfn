"""Two short animations for the video, made from one real ECG200 heartbeat.

Usage: python make_animations.py <folder for preview frames> [slide|shuffle]
"""
import io, shutil, sys, urllib.request, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

BLUE, ORANGE, INK, MUTED, GREY = '#257de0', '#f47230', '#191919', '#666666', '#b8b8b8'
RAMP = LinearSegmentedColormap.from_list('blue', ['#eaf3fe', '#84b9f3', '#257de0', '#0e3d7e'])
plt.rcParams.update({'font.size': 15, 'text.color': INK})
MP4 = shutil.which('ffmpeg') is not None
FPS, DPI = (30, 150) if MP4 else (20, 75)

url = 'https://www.timeseriesclassification.com/aeon-toolkit/ECG200.zip'
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()))
text = z.read(next(f for f in z.namelist() if f.endswith('ECG200_TRAIN.ts'))).decode('utf-8', 'ignore')
lines = text[text.lower().index('@data') + 5:].split()
beats = np.array([[float(v) for v in l.rsplit(':', 1)[0].split(',')] for l in lines if l.rsplit(':', 1)[1] == '1'])
# the real recording closest to the average normal beat
beat = beats[np.argmin(((beats - beats.mean(0)) ** 2).sum(1))]
grid = np.linspace(0, 1, len(beat))

def late(t, delay):
    return np.interp(t - delay, grid, beat)

def ease(a):
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)

def save(fig, draw, seconds, name):
    anim = FuncAnimation(fig, lambda i: draw(i / FPS), frames=int(seconds * FPS))
    if MP4:
        anim.save(name + '.mp4', writer=FFMpegWriter(fps=FPS, bitrate=6000, extra_args=['-pix_fmt', 'yuv420p']), dpi=DPI)
    else:
        anim.save(name + '.gif', writer=PillowWriter(fps=FPS), dpi=DPI)
    for part, t in [('start', 0), ('middle', seconds * 0.4), ('end', seconds - 0.1)]:
        draw(t)
        fig.savefig(f'{sys.argv[1]}/{name}_{part}.png', dpi=60)
    plt.close(fig)

def clean(ax, xlim, ylim):
    ax.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)

# ------------------------------------------------- 1. the heartbeat slides
N = 12
MAX_DELAY = 2 / N      # exactly two columns late
inside = (np.arange(N * 40) + 0.5) / (N * 40)      # 40 readings per column
lo, hi = beat.min(), beat.max()
fig = plt.figure(figsize=(12.8, 7.2), facecolor='white')
top = fig.add_axes([0.16, 0.40, 0.80, 0.44]); clean(top, (0, 1), (lo - 0.3, hi + 0.5))
bot = fig.add_axes([0.16, 0.08, 0.80, 0.26]); clean(bot, (0, 1), (0, 2.5))
title = fig.text(0.16, 0.90, '', fontsize=24)
for c in range(1, N):
    top.axvline(c / N, color='#efefef', lw=1, zorder=0)
fine = np.linspace(0, 1, 500)
top.plot(fine, late(fine, 0), color=GREY, lw=3)
moving, = top.plot([], [], color=BLUE, lw=4)
rows = {}
for name, y, color in [('on time', 1.3, GREY), ('late', 0.1, BLUE)]:
    bot.text(-0.02, y + 0.5, name, ha='right', va='center', color=INK)
    rows[name] = [bot.add_patch(Rectangle((c / N + 0.003, y), 1 / N - 0.006, 1, lw=0)) for c in range(N)]
    rows[name + ' box'] = bot.add_patch(Rectangle((0, y), 1 / N, 1, fill=False, ec=ORANGE, lw=4, zorder=5))
fig.text(0.16, 0.025, 'Each box is one column: the highest value in that slice of time. Darker = higher. Orange = the peak.', color=MUTED, fontsize=14)

def paint(name, delay):
    v = late(inside, delay).reshape(N, 40).max(1)
    for r, value in zip(rows[name], v):
        r.set_facecolor(RAMP((value - lo) / (hi - lo)))
    rows[name + ' box'].set_x(np.argmax(v) / N)

def draw_slide(t):
    d = MAX_DELAY * ease((t - 1.5) / 2.5)
    moving.set_data(fine, late(fine, d))
    paint('on time', 0); paint('late', d)
    title.set_text('The same heartbeat, twice' if t < 1.5 else 'One arrives a little late...' if t < 4.2 else '...and the peak is in another column')

if 'shuffle' not in sys.argv:
    save(fig, draw_slide, 7, 'heartbeat_late')

# -------------------------------------------------- 2. time gets shuffled
T = 32
slots = np.arange(T)
values = late(np.linspace(0, 1, T), 0)
order = np.random.RandomState(0).permutation(T)      # same shuffle as the experiment
target = np.empty(T); target[order] = slots          # where each time point lands
fig = plt.figure(figsize=(12.8, 7.2), facecolor='white')
ax = fig.add_axes([0.06, 0.20, 0.88, 0.64]); clean(ax, (-1, T), (lo - 0.4, hi + 0.5))
title = fig.text(0.06, 0.90, '', fontsize=24)
line, = ax.plot([], [], color=GREY, lw=2.5, zorder=1)
dots = ax.scatter(slots, values, s=170, c=[RAMP(0.25 + 0.75 * i / (T - 1)) for i in slots], ec='white', lw=1.5, zorder=3)
fig.text(0.06, 0.11, 'Light = start of the heartbeat, dark = end', color=MUTED, fontsize=14)
verdict = fig.text(0.06, 0.035, '', fontsize=20)

def draw_shuffle(t):
    a = ease((t - 1.5) / 2.5)
    x = slots + (target - slots) * a
    dots.set_offsets(np.c_[x, values])
    by_x = np.argsort(x)
    line.set_data(x[by_x], values[by_x])
    line.set_alpha(1 if a in (0, 1) else 0.25)
    title.set_text('A real heartbeat, 32 points in order' if t < 1.5 else 'Now shuffle time, the same way for every row')
    verdict.set_text('Accuracy changes by 0.3 points at most. The model does not rely on the order.' if t >= 4.5 else '')

if 'slide' not in sys.argv:
    save(fig, draw_shuffle, 8, 'time_shuffled')
print('format:', 'mp4' if MP4 else 'gif')
