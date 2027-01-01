"""
合成引擎.py -- 合成原语与效果器（纯 numpy/scipy，无采样、不联网）
所有声音均由加法合成 / FM + 滤波 + 卷积混响生成，只依赖 numpy 与 scipy。
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sg
from scipy import ndimage

SR = 48000
BPM = 128.0
BEAT = 60.0 / BPM
BAR = 4.0 * BEAT

# ---------------------------------------------------------------- helpers
def mtof(m):
    return 440.0 * 2.0 ** ((np.asarray(m, float) - 69.0) / 12.0)


def db2lin(db):
    return 10.0 ** (np.asarray(db, float) / 20.0)


def noise(n, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


def tt(dur, sr=SR):
    return np.arange(int(round(dur * sr)), dtype=np.float64) / sr


def fade(x, fin=0.004, fout=0.03, sr=SR):
    x = np.asarray(x, float).copy()
    n = len(x)
    fi, fo = min(int(fin * sr), n // 3), min(int(fout * sr), n // 3)
    if fi > 0:
        x[:fi] *= np.linspace(0, 1, fi) ** 0.7
    if fo > 0:
        x[-fo:] *= np.linspace(1, 0, fo) ** 1.3
    return x


def bp(x, lo, hi, order=2, sr=SR):
    lo = max(20.0, lo)
    hi = min(hi, sr / 2 * 0.95)
    sos = sg.butter(order, [lo / (sr / 2), hi / (sr / 2)], "band", output="sos")
    return sg.sosfilt(sos, x)


def hp(x, f, order=2, sr=SR):
    sos = sg.butter(order, max(20.0, f) / (sr / 2), "high", output="sos")
    return sg.sosfilt(sos, x)


def lp(x, f, order=2, sr=SR):
    sos = sg.butter(order, min(f, sr / 2 * 0.95) / (sr / 2), "low", output="sos")
    return sg.sosfilt(sos, x)


def peak(x, f, q=1.0, gain_db=0.0, sr=SR):
    if abs(gain_db) < 1e-6:
        return x
    b, a = sg.iirpeak(f / (sr / 2), q)
    y = sg.lfilter(b, a, x)
    return x + (10 ** (gain_db / 20) - 1) * y


def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def 滑动平均(x, win: int):
    """O(n) 滑动平均；边界补零，与 np.convolve(mode="same") 的边界行为一致。"""
    return ndimage.uniform_filter1d(np.asarray(x, float), size=max(1, int(win)),
                                    mode="constant", cval=0.0)


# ---------------------------------------------------------------- 弹拨：琵琶 / 古筝 / 扬琴
def pluck(freq, dur, amp=1.0, decay=1.5, bright=0.5, pick=0.17,
          body=1.0, inh=0.00025, seed=0, attack=0.0035, metallic=0.0):
    """加法合成的弹拨弦：带非谐性、拨点梳状滤波、逐谐波衰减。"""
    n = int(round(dur * SR))
    if n < 8:
        return np.zeros(0)
    t = np.arange(n) / SR
    out = np.zeros(n)
    f0 = float(freq)
    kmax = int(min(32, 16500.0 / max(f0, 20.0)))
    rng = np.random.default_rng(seed)
    atk = 1.0 - np.exp(-t / max(attack, 1e-4))
    for k in range(1, kmax + 1):
        fk = f0 * k * np.sqrt(1.0 + inh * k * k)
        if fk > 16500:
            break
        # 拨点梳状谱：靠近琴码拨弦 = 高次谐波更亮
        comb = abs(np.sin(np.pi * k * pick + 0.02))
        a = comb / (k ** (1.55 - 0.85 * bright))
        if metallic:
            a *= 1.0 + metallic * (0.5 if k % 2 else -0.2)
        tau = decay / (1.0 + 0.62 * (k - 1) ** 1.28)
        env = np.exp(-t / tau)
        ph = 2 * np.pi * fk * t + rng.uniform(0, 2 * np.pi)
        out += a * env * np.sin(ph)
    out *= atk
    # 触弦噪声
    nz = rng.standard_normal(n) * np.exp(-t / 0.012)
    nz = hp(nz, 1400) * (0.05 + 0.09 * bright)
    out += nz
    out = peak(out, 300.0, 1.1, 2.5 * body)
    out = peak(out, 1150.0, 1.4, 2.0 * body)
    out = hp(out, 110 * max(body, 0.2))
    # 归一化到峰值
    m = np.max(np.abs(out)) + 1e-9
    out = out / m * amp
    return fade(out, 0.002, 0.025)


def pipa(freq, dur, amp=1.0, vel=1.0, seed=0):
    r = np.random.default_rng(seed + 999)
    return pluck(freq, dur, amp=amp, decay=0.55 + 0.25 * vel, bright=0.95,
                 pick=0.11 * (1 + 0.22 * r.uniform(-1, 1)), body=0.75,
                 inh=0.00055 * (1 + 0.15 * r.uniform(-1, 1)), seed=seed, metallic=0.25)


def guzheng(freq, dur, amp=1.0, vel=1.0, seed=0):
    r = np.random.default_rng(seed + 777)
    return pluck(freq, dur, amp=amp, decay=2.0 + 0.6 * vel, bright=0.62,
                 pick=0.19 * (1 + 0.18 * r.uniform(-1, 1)), body=1.25,
                 inh=0.00018 * (1 + 0.12 * r.uniform(-1, 1)), seed=seed)


def yangqin(freq, dur, amp=1.0, vel=1.0, seed=0):
    return pluck(freq, dur, amp=amp, decay=0.55 + 0.35 * vel, bright=0.8 + 0.2 * vel,
                 pick=0.13, body=0.9, inh=0.0008, seed=seed, metallic=0.45)


# ---------------------------------------------------------------- 拉弦：二胡
def erhu(fa, fb, dur, amp=1.0, vib=5.4, cents=11.0, attack=0.055,
         slide=0.06, bright=1.0, seed=0, bow=1.0):
    """fa->fb 滑音；带延迟起振的揉弦、弓噪、琴筒共振。"""
    n = int(round(dur * SR))
    t = np.arange(n) / SR
    fa, fb = float(fa), float(fb)
    # 滑音（指数逼近，符合揉弦/换把听感）
    if abs(fb - fa) > 1e-6:
        u = smoothstep(t / max(slide, 1e-4))
        f = fa * (fb / fa) ** u
    else:
        f = np.full(n, fa)
    # 揉弦：0.2s 后渐入
    ramp = smoothstep((t - 0.18) / 0.45)
    cents_t = cents * ramp * np.sin(2 * np.pi * vib * t + 0.7)
    f = f * 2.0 ** (cents_t / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    for k in range(1, 15):
        if fa * k > 15000:
            break
        # 弓弦频谱：奇次略强
        a = (1.0 / k ** 0.72) * (1.0 if k % 2 else 0.72)
        out += a * np.sin(k * ph + rng.uniform(0, 2 * np.pi) * 0.3)
    out = lp(out, 5200 * bright)
    out = peak(out, 900.0, 1.0, 5.0)
    out = peak(out, 1900.0, 1.3, 3.5)
    out = peak(out, 3400.0, 1.6, 1.5)
    # 起振包络 + 弓噪
    env = (1 - np.exp(-t / attack)) * (1 + 0.10 * np.exp(-t / 0.5))
    out *= env
    bn = bp(rng.standard_normal(n), 900, 6500)
    bn *= (1 - np.exp(-t / attack)) * (0.55 + 0.45 * np.exp(-t / 1.5))
    out += 0.055 * bow * bn
    # 收尾
    out = fade(out, 0.004, min(0.09, dur * 0.25))
    m = np.max(np.abs(out)) + 1e-9
    return out / m * amp


def erhu_ens(fa, fb, dur, amp=1.0, seed=0, **kw):
    """三把二胡齐奏（女子十二乐坊式群奏厚度）。"""
    padn = int(0.03 * SR)
    out = np.zeros(int(round(dur * SR)) + padn + int(0.03 * SR))
    for i, (dt, det) in enumerate(((0.0, 1.0), (0.011, 2 ** (5 / 1200)), (-0.008, 2 ** (-7 / 1200)))):
        s = erhu(fa * det, fb * det, dur, amp=amp * (0.62 if i == 0 else 0.42),
                 seed=seed + i * 11, **kw)
        off = max(0, int(dt * SR) + padn)
        out[off:off + len(s)] += s
    out = out[padn:]
    return fade(out, 0.003, 0.08)


# ---------------------------------------------------------------- 吹管：笛 / 箫
def dizi(freq, dur, amp=1.0, vib=5.2, cents=9.0, attack=0.035, seed=0, air=1.0, bright=1.0):
    n = int(round(dur * SR))
    t = np.arange(n) / SR
    f = float(freq) * 2 ** ((cents * smoothstep((t - 0.15) / 0.4) *
                             np.sin(2 * np.pi * vib * t)) / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    rng = np.random.default_rng(seed)
    out = np.sin(ph) + 0.30 * np.sin(2 * ph + 0.3) + 0.13 * np.sin(3 * ph + 1.1) \
        + 0.05 * np.sin(4 * ph + 2.0)
    out = lp(out, 7000 * bright)
    env = (1 - np.exp(-t / attack)) * (0.9 + 0.1 * np.exp(-t / 0.4))
    out *= env
    br = bp(rng.standard_normal(n), 2200, 9000)
    br *= (1 - np.exp(-t / attack)) * (0.4 + 0.6 * np.exp(-t / 2.0))
    out += 0.05 * air * br
    out = peak(out, 2600.0, 1.2, 1.5)
    out = fade(out, 0.004, min(0.1, dur * 0.3))
    m = np.max(np.abs(out)) + 1e-9
    return out / m * amp


def xiao(freq, dur, amp=1.0, seed=0):
    return dizi(freq, dur, amp=amp, vib=4.4, cents=7, attack=0.09, seed=seed, air=1.4, bright=0.55)


def pad(freqs, dur, amp=1.0, attack=0.5, release=0.8, bright=0.5, seed=0):
    """低音弦垫 / 长音铺底（合成弦乐）。"""
    n = int(round(dur * SR))
    t = np.arange(n) / SR
    out = np.zeros(n)
    rng = np.random.default_rng(seed)
    for i, f in enumerate(freqs):
        for det in (-0.004, 0.0, 0.005):
            ph = 2 * np.pi * f * (1 + det) * t + rng.uniform(0, 6.28)
            env = 1 - np.exp(-t / max(attack, 0.01))
            out += np.sin(ph) / (3 * len(freqs)) * env
            out += 0.18 * np.sin(2 * ph) / (3 * len(freqs)) * env
            out += 0.07 * np.sin(3 * ph) / (3 * len(freqs)) * env
    out = lp(out, 1800 * bright)
    env = (1 - np.exp(-t / max(attack, 0.01))) * np.exp(-np.maximum(t - (dur - release), 0) / max(release * 0.4, 0.1))
    out *= env
    m = np.max(np.abs(out)) + 1e-9
    return out / m * amp


# ---------------------------------------------------------------- 打击乐
def kick(amp=1.0, f0=175, f1=54, dur=0.42, punch=1.0, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t / 0.022) * punch
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = (np.sin(ph) * np.exp(-t / 0.105)
            + 0.30 * np.sin(2 * ph) * np.exp(-t / 0.038)
            + 0.10 * np.sin(3 * ph) * np.exp(-t / 0.018))
    rng = np.random.default_rng(seed)
    click = hp(rng.standard_normal(n) * np.exp(-t / 0.003), 1100) * 0.5
    thump = 0.12 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.014)
    y = np.tanh((body + click + thump) * 1.7)
    y = fade(y, 0.0008, 0.02)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def taiko(amp=1.0, f=74.0, dur=1.3, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    modes = [(1.0, 1.0, 0.62), (1.59, 0.42, 0.42), (2.14, 0.25, 0.30), (2.30, 0.18, 0.24), (2.65, 0.12, 0.18)]
    out = np.zeros(n)
    for r, a, tau in modes:
        out += a * np.sin(2 * np.pi * f * r * t + rng.uniform(0, 6)) * np.exp(-t / tau)
    # 皮膜噪声
    nz = bp(rng.standard_normal(n), 120, 2600) * np.exp(-t / 0.05)
    out = np.tanh((out + 0.55 * nz) * 1.3)
    out *= (1 - np.exp(-t / 0.002))
    out = fade(out, 0.001, 0.05)
    return out / (np.max(np.abs(out)) + 1e-9) * amp


def tom(amp=1.0, f=120.0, dur=0.7, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    fd = f * (1 + 0.5 * np.exp(-t / 0.03))
    ph = 2 * np.pi * np.cumsum(fd) / SR
    out = np.sin(ph) * np.exp(-t / 0.22) + 0.3 * np.sin(1.7 * ph) * np.exp(-t / 0.09)
    nz = bp(noise(n, seed), 300, 4000) * np.exp(-t / 0.03) * 0.4
    out = np.tanh((out + nz) * 1.4)
    return fade(out, 0.001, 0.03) / (np.max(np.abs(out)) + 1e-9) * amp


def snare(amp=1.0, dur=0.32, f=196.0, seed=0, tone=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    body = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.055) * tone
    nz = bp(rng.standard_normal(n), 1200, 9500) * np.exp(-t / 0.105)
    out = np.tanh((0.7 * body + 0.95 * nz) * 1.5)
    return fade(out, 0.0008, 0.015) / (np.max(np.abs(out)) + 1e-9) * amp


def clap(amp=1.0, dur=0.3, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    for i, (d, g) in enumerate(((0.0, 1.0), (0.009, 0.85), (0.019, 0.7), (0.031, 0.55))):
        off = int(d * SR)
        seg = rng.standard_normal(n - off) * np.exp(-np.arange(n - off) / SR / 0.035)
        out[off:] += g * seg
    out = bp(out, 900, 8000)
    out += 0.25 * np.sin(2 * np.pi * 210 * t) * np.exp(-t / 0.05)
    return fade(out, 0.0005, 0.02) / (np.max(np.abs(out)) + 1e-9) * amp


def hat(amp=1.0, dur=0.09, seed=0, open_=False):
    n = int(dur * SR)
    t = np.arange(n) / SR
    nz = hp(noise(n, seed), 7200, order=3)
    out = nz * np.exp(-t / (0.055 if open_ else 0.021))
    out = np.tanh(out * 2.2)
    return fade(out, 0.0005, 0.01) / (np.max(np.abs(out)) + 1e-9) * amp


def cymbal(amp=1.0, dur=0.9, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    nz = hp(noise(n, seed), 5200, order=2)
    out = nz * np.exp(-t / 0.28)
    return fade(out, 0.001, 0.05) / (np.max(np.abs(out)) + 1e-9) * amp


def woodblock(amp=1.0, f=1750.0, seed=0):
    n = int(0.14 * SR)
    t = np.arange(n) / SR
    nz = bp(noise(n, seed), 1500, 5200) * np.exp(-t / 0.010)
    ping = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.030)
    out = np.tanh((0.8 * ping + 1.2 * nz) * 1.8)
    return fade(out, 0.0005, 0.01) / (np.max(np.abs(out)) + 1e-9) * amp


def shaker(amp=1.0, seed=0, dur=0.12):
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = bp(noise(n, seed), 3500, 11000) * (1 - np.exp(-t / 0.02)) * np.exp(-t / 0.045)
    return fade(out, 0.001, 0.01) / (np.max(np.abs(out)) + 1e-9) * amp



def gong(amp=1.0, f0=138.0, dur=4.5, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    ratios = [1.0, 1.34, 1.79, 2.41, 2.83, 3.52, 4.21, 5.03]
    for i, r in enumerate(ratios):
        a = 0.55 / (1 + i * 0.55)
        tau = dur * (0.55 - 0.04 * i)
        for det in (-0.0035, 0.0035):
            out += a * np.sin(2 * np.pi * f0 * r * (1 + det) * t + rng.uniform(0, 6)) * np.exp(-t / tau)
    out += 0.15 * bp(rng.standard_normal(n), 300, 3000) * np.exp(-t / 0.25)
    out *= (1 - np.exp(-t / 0.02))
    out = np.tanh(out * 1.2)
    out = fade(out, 0.002, 0.4)
    return out / (np.max(np.abs(out)) + 1e-9) * amp


def impact(amp=1.0, seed=0):
    n = int(1.8 * SR)
    t = np.arange(n) / SR
    f = 26 + 55 * np.exp(-t / 0.22)
    ph = 2 * np.pi * np.cumsum(f) / SR
    out = np.sin(ph) * np.exp(-t / 0.55)
    nz = bp(noise(n, seed), 60, 700) * np.exp(-t / 0.18) * 0.5
    out = np.tanh((out + nz) * 1.6)
    return fade(out, 0.002, 0.2) / (np.max(np.abs(out)) + 1e-9) * amp


def riser(dur, amp=1.0, f0=280.0, f1=5200.0, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / max(dur, 1e-3)
    rng = np.random.default_rng(seed)
    # 噪声扫频
    nz = rng.standard_normal(n)
    out = np.zeros(n)
    seg = 12
    for i in range(seg):
        a = int(i / seg * n)
        b = int((i + 1) / seg * n) if i < seg - 1 else n
        fc = f0 * (f1 / f0) ** (i / max(seg - 1, 1))
        band = bp(nz[a:b], fc * 0.55, min(fc * 1.8, 20000))
        out[a:b] = band
    out *= (u ** 2.2)
    # 音高上扬
    f = f0 * (f1 / f0 * 0.55) ** u
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR) * (u ** 3) * 0.25
    out = out / (np.max(np.abs(out)) + 1e-9) + tone
    return fade(out, 0.01, 0.02) / (np.max(np.abs(out)) + 1e-9) * amp


def whoosh(dur=0.5, amp=1.0, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur
    nz = noise(n, seed)
    out = bp(nz, 400, 6000) * np.sin(np.pi * u) ** 2
    return out / (np.max(np.abs(out)) + 1e-9) * amp


# ---------------------------------------------------------------- 效果
def make_ir(rt60=2.3, predelay=0.028, seed=7, bright=0.62):
    n = int((rt60 + 0.35) * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    chans = []
    for ch in range(2):
        nz = rng.standard_normal(n)
        low = lp(nz, 600, 2)
        mid = bp(nz, 600, 3800, 2)
        high = hp(nz, 3800, 2)
        ir = (low * np.exp(-6.9 * t / (rt60 * 1.25)) * 1.0
              + mid * np.exp(-6.9 * t / rt60) * 0.72
              + high * np.exp(-6.9 * t / (rt60 * 0.55)) * (0.30 + 0.4 * bright))
        # 早期反射
        for d, g in ((0.011, 0.5), (0.019, 0.38), (0.031, 0.3), (0.047, 0.22)):
            i = int(d * SR)
            if i < n:
                ir[i] += g * rng.uniform(0.5, 1.0)
        ir = np.concatenate([np.zeros(int(predelay * SR)), ir])
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
        chans.append(ir)
    return np.stack(chans, axis=1)


def convolve_stereo(x, ir):
    l = sg.fftconvolve(x, ir[:, 0])[: len(x)]
    r = sg.fftconvolve(x, ir[:, 1])[: len(x)]
    return np.stack([l, r], axis=1)


def comp(x, thresh_db=-18.0, ratio=2.5, attack=0.012, release=0.15, makeup_db=0.0, sr=SR):
    """近似压缩器：短时包络 + 起控(attack)/释放(release) 双时间常数。"""
    mono = np.mean(x, axis=1) if x.ndim == 2 else x
    env = np.abs(mono)
    # 峰值包络
    win = max(1, int(0.005 * sr))
    env = 滑动平均(env, win)
    env_db = 20 * np.log10(env + 1e-9)
    over = np.maximum(0.0, env_db - thresh_db)
    gr_db = over * (1 - 1 / ratio)
    # 起控用快时间常数、释放用慢时间常数：两者取大 —— 上升沿跟 attack，下降沿跟 release
    a = np.exp(-1.0 / max(attack, 1e-4) / sr)
    r = np.exp(-1.0 / max(release, 1e-4) / sr)
    gr = np.maximum(sg.lfilter([1 - a], [1, -a], gr_db),
                    sg.lfilter([1 - r], [1, -r], gr_db))
    gain = 10 ** ((makeup_db - gr) / 20)
    if x.ndim == 2:
        return x * gain[:, None]
    return x * gain


def limiter(x, ceiling_db=-1.0, lookahead=0.006, release=0.06, sr=SR):
    """前瞻限幅器：峰值前 lookahead 秒开始平滑压低，峰值后保持 release 秒再恢复。

    增益包络在任意样本上都 ≤ 该样本所需增益，所以输出不会超过 ceiling，不靠硬削波。
    """
    from scipy import ndimage

    ce = 10 ** (ceiling_db / 20.0)
    x = np.asarray(x, float)
    mono = np.max(np.abs(x), axis=1) if x.ndim == 2 else np.abs(x)
    la = max(1, int(lookahead * sr))
    rel = max(0, int(release * sr))
    rel += rel % 2  # 保证窗口长度为奇数，窗口恰好是 [n-la, n+la+rel]
    need = np.minimum(1.0, ce / (mono + 1e-12))
    # 窗口 [n-la, n+la+rel] 内所需增益的最小值：提前 la 开始压、峰值后保持 rel
    size = 2 * la + rel + 1
    gmin = ndimage.minimum_filter1d(need, size=size, origin=size // 2 - la, mode="nearest")
    # 再对过去 la 个样本做滑动平均让增益平滑；因为窗口内每个最小值都 ≤ need[n]，结果仍 ≤ need[n]
    cs = np.concatenate(([0.0], np.cumsum(gmin)))
    g = np.empty_like(gmin)
    n = len(gmin)
    m = min(la, n)
    g[:m] = cs[1:m + 1] / np.arange(1, m + 1)
    if n > la:
        g[la:] = (cs[la + 1:] - cs[1:-la]) / la
    y = x * g[:, None] if x.ndim == 2 else x * g
    return np.clip(y, -ce, ce)


def k_weight(x, sr=SR):
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    a1 = [1.0, -1.69065929318241, 0.73248077421585]
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, -1.99004745483398, 0.99007225036621]
    y = sg.lfilter(b1, a1, x, axis=0)
    y = sg.lfilter(b2, a2, y, axis=0)
    return y


def lufs(x, sr=SR):
    """BS.1770 综合响度（双声道按声道功率求和，与 ffmpeg ebur128 一致）。"""
    x = np.asarray(x, float)
    y = k_weight(x, sr)
    if y.ndim == 1:
        y = y[:, None]
    block, hop = int(0.4 * sr), int(0.1 * sr)
    if len(y) < block:
        return -70.0
    ms = np.array([np.sum(np.mean(y[i:i + block] ** 2, axis=0)) for i in range(0, len(y) - block + 1, hop)])
    lk = -0.691 + 10 * np.log10(ms + 1e-12)
    keep = lk > -70.0
    if not keep.any():
        return -70.0
    ms1, lk1 = ms[keep], lk[keep]
    l_abs = -0.691 + 10 * np.log10(np.mean(ms1) + 1e-12)
    keep2 = lk1 > (l_abs - 10.0)
    if not keep2.any():
        return float(l_abs)
    return float(-0.691 + 10 * np.log10(np.mean(ms1[keep2]) + 1e-12))


def soft_clip(x, drive=1.0):
    return np.tanh(x * drive) / np.tanh(drive)


def true_peak(x, sr=SR, oversample=4):
    """真峰值（线性，4 倍过采样，分块计算以控制内存）。"""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    blk, pad = int(0.5 * sr), 64
    pk = 0.0
    for a in range(0, len(x), blk):
        b = min(len(x), a + blk)
        lo, hi = max(0, a - pad), min(len(x), b + pad)
        up = sg.resample_poly(x[lo:hi], oversample, 1, axis=0)
        s = (a - lo) * oversample
        e = s + (b - a) * oversample
        pk = max(pk, float(np.max(np.abs(up[s:e]))))
    return pk
