'''Synthesises every sound effect of the video (no samples, no licence needed).'''
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, fftconvolve
SR = 48000
rng = np.random.default_rng(0)
t_ = lambda s: np.arange(int(s * SR)) / SR

def room(x, wet, tail=1.1):
    t = t_(tail)
    out = []
    for _ in range(2):
        ir = rng.standard_normal(len(t)) * np.exp(-t * 6.5)
        ir = sosfilt(butter(2, 3800, fs=SR, output='sos'), ir); ir /= np.sqrt((ir ** 2).sum())
        out.append(np.r_[x, np.zeros(len(t) - 1)] + wet * fftconvolve(x, ir))
    return np.stack(out, 1)

def save(name, x, wet=0.2, peak=0.5):
    y = room(x, wet); y *= peak / np.abs(y).max()
    n = int(.03 * SR); y[-n:] *= np.linspace(1, 0, n)[:, None]
    wavfile.write(f'public/{name}.wav', SR, (y * 32767).astype('int16'))

def whoosh(s, lo, hi):
    t = t_(s); n = rng.standard_normal(len(t)); out = np.zeros(len(t)); env = np.sin(np.pi * (t / s) ** .8) ** 2.4
    bands = np.geomspace(lo, hi, 7)
    for i, f in enumerate(bands):
        w = np.exp(-((t / s - (i + .5) / 7) / .2) ** 2)
        out += w * sosfilt(butter(2, [f * .75, f * 1.3], 'band', fs=SR, output='sos'), n) / np.sqrt(f)
    return out * env

def tone(f, s, decay, attack=.004, h=(1, .25, .08)):
    t = t_(s); x = sum(a * np.sin(2 * np.pi * f * (k + 1) * t) * np.exp(-t * decay * (1 + .8 * k)) for k, a in enumerate(h))
    return x * np.minimum(1, t / attack)

def thump(f):
    t = t_(.35); ph = 2 * np.pi * np.cumsum(f * (1 + 1.3 * np.exp(-t * 45))) / SR
    return (np.sin(ph) + .25 * np.sin(2 * ph)) * np.exp(-t * 15) * np.minimum(1, t / .003)

def mix(parts, s):
    x = np.zeros(int(s * SR))
    for at, p in parts:
        i = int(at * SR); p = p[:len(x) - i]; x[i:i + len(p)] += p
    return x

save('whoosh', whoosh(.75, 250, 2600), .25, .30)
save('beat', mix([(0, thump(62)), (.2, .7 * thump(52))], .7), .12, .75)
save('tick', tone(1250, .12, 55, .001), .12, .30)
for i, f in enumerate([392, 440, 493.9, 587.3, 659.3, 784, 880]):
    save(f'pop{i}', tone(f, .5, 13), .3, .26)
save('dull', mix([(0, tone(196, .8, 7)), (.0, .6 * tone(207.7, .8, 7))], .9), .2, .32)
save('bloom', mix([(0, .5 * whoosh(.7, 300, 3000) / .02 * .02), (.1, tone(392, 1.6, 3)), (.16, tone(587.3, 1.6, 3)), (.22, tone(784, 1.6, 3))], 1.9), .4, .42)
t = t_(1.2); f = 220 * 2 ** (1.0 * t / 1.2)
save('rise', np.sin(2 * np.pi * np.cumsum(f) / SR) * (t / 1.2) ** 1.5 * np.minimum(1, (1.2 - t) / .05), .3, .22)
save('end', mix([(0, tone(196, 2.6, 1.8)), (0, tone(392, 2.6, 2)), (.07, tone(587.3, 2.6, 2)), (.14, tone(987.8, 2.6, 2.4))], 2.8), .5, .45)
