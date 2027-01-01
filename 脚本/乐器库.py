"""
乐器库.py -- 乐器音色库
在 合成引擎.py 的基础上增加：钟琴 FM、马林巴、卡林巴、电钢琴、人声合成、
鲸鸣、声呐、气泡、水下低频嗡鸣，以及 MELODIC / DRUMS / FX 三张注册表。
"""
from __future__ import annotations

import numpy as np

from 合成引擎 import (SR, bp, clap, cymbal, dizi, erhu, erhu_ens, fade, gong, guzheng,
                     hat, impact, kick, lp, noise, pad, peak, pipa,
                     riser, shaker, smoothstep, snare, taiko, tom, whoosh,
                     woodblock, xiao, yangqin)


# ---------------------------------------------------------------- 旋律音色
def bell(f, dur=2.4, amp=1.0, index=2.2, ratio=3.0, seed=0, bright=1.0):
    """FM 钟琴 / 音乐盒：金属感起音 + 长衰减。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    idx = index * np.exp(-t / 0.085)
    car = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * ratio * t))
    part = 0.32 * np.sin(2 * np.pi * f * 2.76 * t + 0.4) * np.exp(-t / (dur * 0.30))
    shimmer = 0.10 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t / 0.25) * bright
    env = np.exp(-t / (dur * 0.30)) * (1 - np.exp(-t / 0.0015))
    y = (car + part + shimmer) * env
    y = fade(y, 0.0006, 0.05)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def marimba(f, dur=0.7, amp=1.0, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.20)
    y += 0.30 * np.sin(2 * np.pi * 3.93 * f * t) * np.exp(-t / 0.05)
    y += 0.08 * np.sin(2 * np.pi * 9.2 * f * t) * np.exp(-t / 0.018)
    y += 0.22 * bp(noise(n, seed), 900, 5200) * np.exp(-t / 0.004)
    y *= (1 - np.exp(-t / 0.001))
    y = fade(y, 0.0006, 0.03)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def kalimba(f, dur=1.0, amp=1.0, seed=0):
    """卡林巴（拇指琴）：木质 + 金属簧片，起音有一点点“啵”。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    fv = f * (1.0 + 0.014 * np.exp(-t / 0.018))
    ph = 2 * np.pi * np.cumsum(fv) / SR
    y = np.sin(ph) * np.exp(-t / 0.40)
    y += 0.28 * np.sin(2 * ph) * np.exp(-t / 0.15)
    y += 0.10 * np.sin(3.01 * ph) * np.exp(-t / 0.06)
    y += 0.05 * np.sin(5.4 * ph) * np.exp(-t / 0.028)
    y += 0.20 * bp(noise(n, seed), 1800, 6800) * np.exp(-t / 0.0035)
    y *= (1 - np.exp(-t / 0.0008))
    y = fade(y, 0.0005, 0.04)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def epiano(f, dur=2.0, amp=1.0, seed=0):
    """电钢琴（Rhodes 风格 FM）：圆润、带一点点铃。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    idx = 2.4 * np.exp(-t / 0.16) + 0.35
    y = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
    y += 0.22 * np.sin(2 * np.pi * 2.0 * f * t) * np.exp(-t / 1.4)
    y += 0.06 * np.sin(2 * np.pi * 4.0 * f * t) * np.exp(-t / 0.25)
    y *= (1 + 0.05 * np.sin(2 * np.pi * 5.1 * t + 0.6))
    y *= np.exp(-t / (dur * 0.45)) * (1 - np.exp(-t / 0.003))
    y = fade(y, 0.001, 0.05)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def harp(f, dur=2.2, amp=1.0, seed=0):
    """竖琴：软起音、长衰减、泛音少，偏水感。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.75)
    y += 0.32 * np.sin(2 * np.pi * 2.0 * f * t) * np.exp(-t / 0.34)
    y += 0.10 * np.sin(2 * np.pi * 3.0 * f * t) * np.exp(-t / 0.16)
    y += 0.04 * np.sin(2 * np.pi * 4.02 * f * t) * np.exp(-t / 0.09)
    y += 0.06 * bp(noise(n, seed), 700, 4000) * np.exp(-t / 0.006)
    y *= (1 - np.exp(-t / 0.006))
    y = fade(y, 0.002, 0.06)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def blip(f, dur=0.10, amp=1.0, seed=0):
    """数据 / token 的电子提示音。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f0 = f * 1.9
    fv = f0 * (f / f0) ** (t / dur)
    ph = 2 * np.pi * np.cumsum(fv) / SR
    y = np.sin(ph) * np.exp(-t / (dur * 0.35))
    y += 0.25 * np.sin(2 * ph) * np.exp(-t / (dur * 0.2))
    return fade(y, 0.0005, 0.01) / (np.max(np.abs(y)) + 1e-9) * amp


def vocalsynth(fa, fb, dur, amp=1.0, vib=5.2, cents=13.0, attack=0.05,
               slide=0.05, bright=1.0, seed=0, air=1.0):
    """带共振峰的人声化主音：锯齿波 + 三处共振峰 + 延迟揉弦。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    fa, fb = float(fa), float(fb)
    if abs(fb - fa) > 1e-6:
        u = smoothstep(t / max(slide, 1e-4))
        f = fa * (fb / fa) ** u
    else:
        f = np.full(n, fa)
    ramp = smoothstep((t - 0.16) / 0.42)
    f = f * 2.0 ** ((cents * ramp * np.sin(2 * np.pi * vib * t + 0.5)) / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for k in range(1, 20):
        if fa * k > 16500:
            break
        y += (1.0 / k ** 1.02) * np.sin(k * ph + rng.uniform(0, 6.28) * 0.2)
    y = lp(y, 6800 * bright)
    y = peak(y, 680, 1.05, 6.0)
    y = peak(y, 1250, 1.35, 4.0)
    y = peak(y, 2800, 1.7, 2.5)
    env = (1 - np.exp(-t / attack)) * (1 - np.exp(-np.maximum(dur - t, 0) / 0.09))
    y *= env
    y += 0.022 * air * bp(rng.standard_normal(n), 1200, 7500) * env
    y = fade(y, 0.003, 0.06)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def choir(freqs, dur, amp=1.0, attack=0.6, release=0.9, seed=0, bright=0.8):
    """无词人声铺底（aah）。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for f0 in freqs:
        for det in (-0.004, 0.0, 0.0045):
            f = f0 * (1 + det)
            ph = 2 * np.pi * f * t + rng.uniform(0, 6.28)
            v = np.zeros(n)
            for k in range(1, 9):
                v += (1.0 / k ** 1.1) * np.sin(k * ph)
            y += v / (3 * len(freqs))
    y = lp(y, 4200 * bright)
    y = peak(y, 750, 1.1, 5.0)
    y = peak(y, 1150, 1.3, 3.0)
    y = peak(y, 2600, 1.6, 1.5)
    env = (1 - np.exp(-t / attack)) * (1 - np.exp(-np.maximum(dur - t, 0) / release))
    y *= env
    return y / (np.max(np.abs(y)) + 1e-9) * amp


# ---------------------------------------------------------------- 世界观音效
def whale(f0=72.0, f1=118.0, dur=3.6, amp=1.0, seed=0):
    """鲸鸣：低频滑音 + 缓慢拍频。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = smoothstep(np.clip(t / (dur * 0.72), 0, 1))
    f = f0 * (f1 / f0) ** u
    f = f * 2.0 ** ((18 * np.sin(2 * np.pi * 0.55 * t)) / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) + 0.45 * np.sin(2.01 * ph) + 0.15 * np.sin(3.02 * ph)
    y += 0.10 * lp(noise(n, seed), 500)
    env = smoothstep(np.clip(t / 0.7, 0, 1)) * smoothstep(np.clip((dur - t) / 1.1, 0, 1))
    y *= env
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def sonar(f=1180.0, dur=1.8, amp=1.0, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    fv = f * (1.0 - 0.12 * (1 - np.exp(-t / 0.06)))
    ph = 2 * np.pi * np.cumsum(fv) / SR
    y = np.sin(ph) * np.exp(-t / 0.30)
    y += 0.28 * np.sin(2.01 * ph) * np.exp(-t / 0.16)
    y += 0.05 * bp(noise(n, seed), 2000, 9000) * np.exp(-t / 0.006)
    return fade(y, 0.0005, 0.05) / (np.max(np.abs(y)) + 1e-9) * amp


def bubble(f0=420.0, amp=1.0, seed=0):
    dur = 0.10
    n = int(dur * SR)
    t = np.arange(n) / SR
    fv = f0 * (2.4 ** (t / dur))
    ph = 2 * np.pi * np.cumsum(fv) / SR
    y = np.sin(ph) * np.sin(np.pi * t / dur) ** 2
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def hum(dur, amp=0.25, seed=0):
    """机柜低频嗡鸣。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * 55 * t) + 0.45 * np.sin(2 * np.pi * 110 * t + 0.3) \
        + 0.18 * np.sin(2 * np.pi * 165 * t + 1.1)
    y += 0.35 * lp(noise(n, seed), 180)
    lfo = 0.8 + 0.2 * np.sin(2 * np.pi * 0.13 * t)
    y *= lfo
    env = (1 - np.exp(-t / 1.5)) * (1 - np.exp(-np.maximum(dur - t, 0) / 2.0))
    y *= env
    return y / (np.max(np.abs(y)) + 1e-9) * amp


# ---------------------------------------------------------------- 效果


# ---------------------------------------------------------------- 主音替换候选
def whistle(fa, fb, dur, amp=1.0, vib=5.0, cents=12.0, attack=0.035,
            slide=0.05, seed=0):
    """口哨：近乎纯正弦 + 一点气声，带滑音和揉弦。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    fa, fb = float(fa), float(fb)
    if abs(fb - fa) > 1e-6:
        f = fa * (fb / fa) ** smoothstep(t / max(slide, 1e-4))
    else:
        f = np.full(n, fa)
    ramp = smoothstep((t - 0.18) / 0.4)
    f = f * 2.0 ** ((cents * ramp * np.sin(2 * np.pi * vib * t + 0.4)) / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) + 0.07 * np.sin(2 * ph + 0.2) + 0.02 * np.sin(3 * ph + 0.9)
    env = (1 - np.exp(-t / attack)) * (1 - np.exp(-np.maximum(dur - t, 0) / 0.07))
    y *= env
    rng = np.random.default_rng(seed)
    br = bp(rng.standard_normal(n), 1800, 7500)
    br *= (1 - np.exp(-t / 0.03)) * np.exp(-t / 0.35) * 0.05
    y += br
    y = fade(y, 0.002, 0.05)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def flute(fa, fb, dur, amp=1.0, vib=5.2, cents=10.0, attack=0.05,
          slide=0.05, seed=0):
    """长笛：基音 + 少量泛音 + 明显气声。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    fa, fb = float(fa), float(fb)
    if abs(fb - fa) > 1e-6:
        f = fa * (fb / fa) ** smoothstep(t / max(slide, 1e-4))
    else:
        f = np.full(n, fa)
    ramp = smoothstep((t - 0.16) / 0.4)
    f = f * 2.0 ** ((cents * ramp * np.sin(2 * np.pi * vib * t)) / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) + 0.30 * np.sin(2 * ph + 0.3) + 0.11 * np.sin(3 * ph + 1.0)
    env = (1 - np.exp(-t / attack)) * (1 - np.exp(-np.maximum(dur - t, 0) / 0.1))
    y *= env
    rng = np.random.default_rng(seed)
    br = bp(rng.standard_normal(n), 2200, 9000)
    br *= (1 - np.exp(-t / 0.04)) * (0.5 + 0.5 * np.exp(-t / 1.2)) * 0.085
    y += br
    y = lp(y, 9000)
    y = fade(y, 0.003, 0.06)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def glass(fa, fb, dur, amp=1.0, seed=0):
    """玻璃琴 / 钢片琴式主音：FM 钟声，但延音更长更柔。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    fa, fb = float(fa), float(fb)
    if abs(fb - fa) > 1e-6:
        f = fa * (fb / fa) ** smoothstep(t / 0.06)
    else:
        f = np.full(n, fa)
    ph = 2 * np.pi * np.cumsum(f) / SR
    idx = 1.6 * np.exp(-t / 0.12) + 0.5 * np.exp(-t / 0.9)
    y = np.sin(ph + idx * np.sin(2 * ph))
    y += 0.25 * np.sin(3.01 * ph) * np.exp(-t / 0.5)
    y *= np.exp(-t / max(dur * 0.55, 0.3)) * (1 - np.exp(-t / 0.002))
    y = fade(y, 0.001, 0.08)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def softlead(fa, fb, dur, amp=1.0, seed=0):
    """柔和合成主音：两把失谐锯齿 + 低通包络，不刺耳。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    fa, fb = float(fa), float(fb)
    if abs(fb - fa) > 1e-6:
        f = fa * (fb / fa) ** smoothstep(t / 0.06)
    else:
        f = np.full(n, fa)
    y = np.zeros(n)
    for det in (-0.004, 0.0035):
        ph = 2 * np.pi * np.cumsum(f * (1 + det)) / SR
        v = np.zeros(n)
        for k in range(1, 13):
            v += (1.0 / k ** 1.4) * np.sin(k * ph)
        y += v * 0.5
    cut = 900 + 2600 * np.exp(-t / 0.25)
    y = lp(y, 2600)
    y = peak(y, 1200, 1.2, 2.0)
    env = (1 - np.exp(-t / 0.045)) * (1 - np.exp(-np.maximum(dur - t, 0) / 0.1))
    y *= env
    y = fade(y, 0.003, 0.06)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


# ---------------------------------------------------------------- 通用音色
def piano(f, dur=2.2, amp=1.0, seed=0):
    """钢琴：加性合成 + 琴槌噪声 + 非谐性。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for k in range(1, 17):
        fk = f * k * np.sqrt(1 + 0.0004 * k * k)
        if fk > 16000:
            break
        a = 1.0 / k ** 1.15
        tau = 1.6 / (1 + 0.9 * (k - 1) ** 1.25)
        y += a * np.exp(-t / tau) * np.sin(2 * np.pi * fk * t + rng.uniform(0, 6.28) * 0.2)
    y += 0.10 * bp(rng.standard_normal(n), 1500, 6000) * np.exp(-t / 0.006)
    y *= (1 - np.exp(-t / 0.002))
    y = lp(y, 9000)
    y = fade(y, 0.002, 0.05)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def strings(fa, fb, dur, amp=1.0, seed=0, bright=1.0, vib=5.0, attack=0.25):
    """弦乐群奏：失谐锯齿 + 慢起音 + 揉弦。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = smoothstep(np.clip(t / 0.08, 0, 1))
    f = fa * (fb / fa) ** u if abs(fb - fa) > 1e-6 else np.full(n, fa)
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for det in (-0.005, -0.0015, 0.002, 0.0055):
        ph = 2 * np.pi * np.cumsum(f * (1 + det)) / SR
        v = np.zeros(n)
        for k in range(1, 11):
            v += (1.0 / k ** 1.1) * np.sin(k * ph + rng.uniform(0, 6.28) * 0.3)
        y += v * 0.25
    y = lp(y, 3800 * bright)
    y = peak(y, 700, 1.1, 3.0)
    env = (1 - np.exp(-t / attack)) * (1 - np.exp(-np.maximum(dur - t, 0) / 0.25))
    y *= env * (1 + 0.03 * np.sin(2 * np.pi * vib * t))
    y = fade(y, 0.004, 0.08)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def cello(fa, fb, dur, amp=1.0, seed=0):
    return strings(fa, fb, dur, amp=amp, seed=seed, bright=0.55, vib=4.6, attack=0.18)


def synthpluck(f, dur=0.5, amp=1.0, seed=0):
    """合成拨弦：锯齿 + 快速低通包络，适合电子/流行。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    ph = 2 * np.pi * f * t
    y = np.zeros(n)
    for k in range(1, 12):
        y += (1.0 / k) * np.sin(k * ph)
    cut = 700 + 3200 * np.exp(-t / 0.06)
    y = lp(y, 4200)
    y *= np.exp(-t / max(dur * 0.4, 0.08)) * (1 - np.exp(-t / 0.002))
    y = fade(y, 0.001, 0.03)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def bass(f, dur=1.0, amp=1.0, seed=0):
    """合成贝斯：正弦基音 + 少量泛音 + 轻微驱动。"""
    n = int(dur * SR)
    t = np.arange(n) / SR
    fd = f * (1.0 + 0.18 * np.exp(-t / 0.018))
    ph = 2 * np.pi * np.cumsum(fd) / SR
    y = np.sin(ph) * np.exp(-t / 0.9) + 0.28 * np.sin(2 * ph) * np.exp(-t / 0.3) \
        + 0.06 * np.sin(3 * ph) * np.exp(-t / 0.1)
    y *= (1 - np.exp(-t / 0.003))
    y = np.tanh(y * 1.3)
    y = fade(y, 0.002, 0.03)
    return y / (np.max(np.abs(y)) + 1e-9) * amp


def sub(f, dur=2.0, amp=1.0, seed=0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t) * np.exp(-t / max(dur * 0.6, 0.2))
    y *= (1 - np.exp(-t / 0.01))
    return fade(y, 0.004, 0.05) * amp


# ---------------------------------------------------------------- 注册表
# 统一签名：fn(fa, fb, dur, amp=1.0, seed=0, **kw)


def _单音(fn):
    """把只接受单音的合成器适配成统一签名。"""
    def 包装(fa, fb, dur, amp=1.0, seed=0, **kw):
        return fn(fb, dur, amp=amp, seed=seed, **kw)
    return 包装


def _开镲(amp=1.0, seed=0, **kw):
    return hat(amp=amp, seed=seed, open_=True)


MELODIC = {
    "钢琴": _单音(piano), "piano": _单音(piano),
    "电钢琴": _单音(epiano), "epiano": _单音(epiano),
    "钟琴": _单音(bell), "bell": _单音(bell),
    "玻璃琴": glass, "glass": glass,
    "马林巴": _单音(marimba), "marimba": _单音(marimba),
    "卡林巴": _单音(kalimba), "kalimba": _单音(kalimba),
    "竖琴": _单音(harp), "harp": _单音(harp),
    "拨弦": _单音(synthpluck), "pluck": _单音(synthpluck),
    "琵琶": _单音(pipa), "pipa": _单音(pipa),
    "古筝": _单音(guzheng), "guzheng": _单音(guzheng),
    "扬琴": _单音(yangqin), "yangqin": _单音(yangqin),
    "二胡": erhu, "erhu": erhu,
    "二胡群": erhu_ens, "erhu_ens": erhu_ens,
    "弦乐": strings, "strings": strings,
    "大提琴": cello, "cello": cello,
    "笛子": _单音(dizi), "dizi": _单音(dizi),
    "箫": _单音(xiao), "xiao": _单音(xiao),
    "长笛": flute, "flute": flute,
    "口哨": whistle, "whistle": whistle,
    "柔主音": softlead, "softlead": softlead,
    "人声合成": vocalsynth, "vocalsynth": vocalsynth,
    "贝斯": _单音(bass), "bass": _单音(bass),
    "低音": _单音(sub), "sub": _单音(sub),
}

DRUMS = {
    "底鼓": kick, "kick": kick,
    "军鼓": snare, "snare": snare,
    "拍手": clap, "clap": clap,
    "踩镲": hat, "hat": hat,
    "开镲": _开镲, "openhat": _开镲,
    "沙锤": shaker, "shaker": shaker,
    "通鼓": tom, "tom": tom,
    "太鼓": taiko, "taiko": taiko,
    "镲片": cymbal, "cymbal": cymbal,
    "锣": gong, "gong": gong,
    "梆子": woodblock, "woodblock": woodblock,
}

FX = {
    "上升音": riser, "riser": riser,
    "重击": impact, "impact": impact,
    "声呐": sonar, "sonar": sonar,
    "鲸鸣": whale, "whale": whale,
    "气泡": bubble, "bubble": bubble,
    "电子音": blip, "blip": blip,
    "呼啸": whoosh, "whoosh": whoosh,
    "嗡鸣": hum, "hum": hum,
}

# 铺底与合唱需要一组音高，单独暴露
铺底 = pad
合唱 = choir

# 力度会改变音色（不只是音量）的旋律音色
力度音色 = {"琵琶", "pipa", "古筝", "guzheng", "扬琴", "yangqin"}

# General MIDI 程序号（0-based），供 .mid 导出使用
MIDI程序 = {
    "钢琴": 0, "piano": 0, "电钢琴": 4, "epiano": 4,
    "钟琴": 9, "bell": 9, "玻璃琴": 11, "glass": 11,
    "马林巴": 13, "marimba": 13, "卡林巴": 13, "kalimba": 13,
    "竖琴": 46, "harp": 46, "拨弦": 46, "pluck": 46,
    "琵琶": 107, "pipa": 107, "古筝": 107, "guzheng": 107, "扬琴": 107, "yangqin": 107,
    "二胡": 48, "erhu": 48, "二胡群": 48, "erhu_ens": 48,
    "弦乐": 48, "strings": 48, "大提琴": 42, "cello": 42,
    "笛子": 73, "dizi": 73, "箫": 73, "xiao": 73, "长笛": 73, "flute": 73,
    "口哨": 79, "whistle": 79, "柔主音": 81, "softlead": 81,
    "人声合成": 52, "vocalsynth": 52, "贝斯": 33, "bass": 33, "低音": 36, "sub": 36,
    "铺底": 48, "合唱": 52,
}

# GM 打击乐音高（通道 10）
DRUM_MIDI = {
    "底鼓": 36, "kick": 36, "军鼓": 38, "snare": 38, "拍手": 39, "clap": 39,
    "踩镲": 42, "hat": 42, "开镲": 46, "openhat": 46, "沙锤": 70, "shaker": 70,
    "通鼓": 45, "tom": 45, "太鼓": 36, "taiko": 36, "镲片": 49, "cymbal": 49,
    "锣": 51, "gong": 51, "梆子": 56, "woodblock": 56,
}
