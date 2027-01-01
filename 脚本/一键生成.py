"""
一键生成.py -- 把一首用“乐曲框架”写好的曲子渲染成成品

用法：
    python 脚本/一键生成.py --乐曲 工程/我的曲子.py --输出 成品

它会依次完成：
  1. 读取乐曲文件，渲染分轨（分轨.npz）
  2. 按“目标电平”自动配平各总线，加混响、侧链、母带
  3. 自动体检：每段响度、频段分布、是否达标，并写进 生成报告.json
  4. 导出 WAV 24bit / MP3 320k（没有 ffmpeg 时只出 WAV）、波形与结构图、卡点时间表
  5. 给每条总线切 5 秒试听（文件名带该总线用到的音色，方便逐个换音色）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

脚本目录 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, 脚本目录)

from 合成引擎 import SR, comp, convolve_stereo, db2lin, limiter, lp, lufs, make_ir, soft_clip, true_peak, 滑动平均  # noqa: E402
from scipy import signal as sg  # noqa: E402

总线高通 = {"鼓组": 34, "贝斯": 30, "主音": 110, "琶音": 160, "铺底": 75,
            "合唱": 140, "音效": 25}
# 侧链由鼓组触发，只压贝斯与中景织体；鼓组自己不压，避免自己躲自己
总线压缩 = {"贝斯", "铺底", "琶音", "合唱"}
自动配平上限 = 24.0


def hp2(x, f):
    sos = sg.butter(2, f / (SR / 2), "high", output="sos")
    return sg.sosfilt(sos, x, axis=0)


def 峰值搁架(x, f, db, kind="high"):
    b, a = sg.butter(1, f / (SR / 2), kind, output="ba")
    y = sg.lfilter(b, a, x, axis=0)
    return x + (10 ** (db / 20) - 1) * y


def 中频均衡(x, f, q, db):
    b, a = sg.iirpeak(f / (SR / 2), q)
    y = sg.lfilter(b, a, x, axis=0)
    return x + (10 ** (db / 20) - 1) * y


def 活动电平(x):
    """只在有声音的片段上算 RMS，避免被静音段拉低。"""
    mono = np.mean(x, axis=1)
    win = int(0.05 * SR)
    n = len(mono) // win
    if n < 4:
        return -60.0
    帧 = mono[: n * win].reshape(n, win)
    帧电平 = 20 * np.log10(np.sqrt(np.mean(帧 ** 2, axis=1)) + 1e-9)
    有效 = 帧电平[帧电平 > 帧电平.max() - 35]
    if len(有效) == 0:
        return -60.0
    # 取 75 分位，代表“正在演奏时”的电平，避免被稀疏的尾音拉低
    return float(20 * np.log10(np.percentile(10 ** (有效 / 20), 75) + 1e-9))


def 自动配平(分轨, 目标):
    增益, 未达 = {}, {}
    for 名, x in 分轨.items():
        if 名 not in 目标:
            增益[名] = 0.0
            continue
        当前 = 活动电平(x)
        g = float(np.clip(目标[名] - 当前, -自动配平上限, 自动配平上限))
        增益[名] = g
        if abs(目标[名] - (当前 + g)) > 0.5:
            未达[名] = round(目标[名] - (当前 + g), 1)
    return 增益, 未达


def 母带(mixd, 目标响度):
    mixd = hp2(mixd, 30)
    mixd = 峰值搁架(mixd, 90, -1.0, "low")
    mixd = 中频均衡(mixd, 260, 1.0, -0.6)
    mixd = 峰值搁架(mixd, 3800, 1.4, "high")
    mixd = 峰值搁架(mixd, 9000, 1.0, "high")
    mixd = comp(mixd, thresh_db=-15.0, ratio=1.9, attack=0.018, release=0.24, makeup_db=1.4)
    mixd = soft_clip(mixd, 1.1)
    mixd = limiter(mixd, ceiling_db=-1.0, lookahead=0.006)
    drive = 1.15
    for _ in range(5):
        L = lufs(mixd)
        if L >= 目标响度 - 0.3:
            break
        mixd *= db2lin(min(目标响度 - L, 3.0))
        mixd = soft_clip(mixd, drive)
        mixd = limiter(mixd, ceiling_db=-1.0, lookahead=0.006)
        drive += 0.3
    L = lufs(mixd)
    if L > 目标响度 + 0.3:
        mixd *= db2lin(目标响度 - L)
    # 真峰值保护：软削波会在峰值间产生过冲，4 倍过采样测得超过 -1.2 dBTP 时整体略降
    # （留 0.2 dB 余量，保证 ffmpeg 等其它真峰值算法测出来也不超过 -1 dBTP）
    tp = true_peak(mixd)
    if tp > db2lin(-1.2):
        比例 = db2lin(-1.2) / tp
        mixd *= 比例
        tp *= 比例  # 真峰值随统一增益线性变化，无需重复过采样
    return mixd, lufs(mixd), tp


def 侧链(分轨):
    drums = 分轨.get("鼓组")
    if drums is None:
        return None
    low = lp(np.mean(drums, axis=1), 110, 2)
    win = int(0.006 * SR)
    env = 滑动平均(np.abs(low), win)
    env /= (np.max(env) + 1e-9)
    rel = np.exp(-1.0 / (0.14 * SR))
    env = sg.lfilter([1 - rel], [1, -rel], env)
    env = np.clip(env / (np.max(env) + 1e-9), 0, 1) ** 0.8
    return 1.0 - (1.0 - 10 ** (-1.4 / 20)) * env


def 导出音频(x, 路径):
    """写 24bit WAV；再尝试转 320k MP3。返回 (wav, mp3或None, 失败原因或None)。"""
    import soundfile as sf
    sf.write(路径, x, SR, subtype="PCM_24")
    mp3 = 路径[:-4] + ".mp3"
    if os.path.exists(mp3):
        os.remove(mp3)  # 避免上一次渲染留下的旧 MP3 被当成本次产物
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", 路径,
                        "-codec:a", "libmp3lame", "-b:a", "320k", mp3], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except FileNotFoundError:
        return 路径, None, "缺少 ffmpeg（未加入 PATH）"
    except subprocess.CalledProcessError as e:
        if os.path.exists(mp3):
            os.remove(mp3)
        return 路径, None, f"MP3 编码失败（ffmpeg 返回码 {e.returncode}）"
    if not os.path.exists(mp3) or os.path.getsize(mp3) == 0:
        if os.path.exists(mp3):
            os.remove(mp3)
        return 路径, None, "ffmpeg 返回成功，但没有生成有效的 MP3"
    return 路径, mp3, None


def 安全文件名(名: str, 限长: int = 80) -> str:
    for ch in '<>:"/\\|?*':
        名 = 名.replace(ch, "-")
    if len(名) > 限长:
        摘要 = hashlib.md5(名.encode("utf-8")).hexdigest()[:8]
        名 = 名[:限长 - 9] + "_" + 摘要
    return 名


def 切试听(master, 分轨, 输出目录, 段落, 秒数=5.0, 乐器=None):
    """每条总线切一段干声试听（统一响度、峰值封顶 -1 dB）；片段内没内容的总线跳过。"""
    目录 = os.path.join(输出目录, "试听")
    os.makedirs(目录, exist_ok=True)
    起点 = 找试听起点(master, 段落, 秒数)
    起点 = min(起点, max(0.0, len(master) / SR - 秒数 - 1))
    片段 = []
    参考 = master[int(起点 * SR): int((起点 + 秒数) * SR)].copy()
    片段.append(("全曲参考", 参考))
    跳过 = []
    for 名, x in 分轨.items():
        seg = x[int(起点 * SR): int((起点 + 秒数) * SR)].copy()
        if len(seg) < int(秒数 * SR):
            seg = np.pad(seg, ((0, int(秒数 * SR) - len(seg)), (0, 0)))
        if np.max(np.abs(seg)) < 1e-4:
            跳过.append(名)
            continue
        标签 = 名
        if 乐器 and 乐器.get(名):
            标签 = f"{名}_{'+'.join(乐器[名])}"
        片段.append((标签, seg))
    结果 = []
    for i, (名, seg) in enumerate(片段):
        段 = np.asarray(seg, float)
        nf = int(0.01 * SR)
        段[:nf] *= np.linspace(0, 1, nf)[:, None]
        段[-nf:] *= np.linspace(1, 0, nf)[:, None]
        r = 20 * np.log10(np.sqrt(np.mean(段 ** 2)) + 1e-9)
        g = 10 ** ((-20.0 - r) / 20.0)
        pk = np.max(np.abs(段)) * g
        if 20 * np.log10(pk + 1e-9) > -1.0:
            g *= 10 ** ((-1.0 - 20 * np.log10(pk + 1e-9)) / 20.0)
        段 = 段 * g
        文件名 = f"{i:02d}_{安全文件名(名)}"
        导出音频(段, os.path.join(目录, 文件名 + ".wav"))
        结果.append((文件名, round(起点, 2)))
    return 结果, 跳过


def 找副歌(段落秒):
    for s in reversed(段落秒):
        名 = s["名称"].lower()
        if any(k in 名 for k in ("副歌", "高潮", "chorus", "drop")):
            return s["_秒"]
    return None


def 找最佳起点(master, 秒数: float) -> float:
    """没有副歌段落名时，选能量最高、长度刚好为 秒数 的窗口。"""
    总长 = len(master) / SR
    if 总长 <= 秒数:
        return 0.0
    mono = np.mean(master, axis=1)
    need = max(1, int(秒数 * SR))
    cs = np.concatenate(([0.0], np.cumsum(mono ** 2)))
    能量 = cs[need:] - cs[:-need]
    return float(np.argmax(能量) / SR)


def 找试听起点(master, 段落秒, 秒数: float) -> float:
    命名起点 = 找副歌(段落秒)
    if 命名起点 is not None:
        return min(命名起点, max(0.0, len(master) / SR - 秒数 - 1))
    return 找最佳起点(master, 秒数)


def 画图(master, 信息, 路径):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except Exception:
        return None
    字体候选 = (
        r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    )
    for cand in 字体候选:
        if os.path.exists(cand):
            font_manager.fontManager.addfont(cand)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=cand).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    mono = master.mean(axis=1)
    总时长 = len(mono) / SR
    step = max(1, len(mono) // 4000)
    chunks = mono[: len(mono) // step * step].reshape(-1, step)
    mins, maxs = chunks.min(axis=1), chunks.max(axis=1)
    tt = np.arange(len(chunks)) * step / SR

    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("#0b0d12")
    ax = fig.add_axes([0.05, 0.52, 0.92, 0.34])
    ax.set_facecolor("#0b0d12")
    颜色 = ["#4f6b8f", "#5b8f6a", "#c9a227", "#e0602c", "#4f8fbf", "#7d6bb5", "#d92b45"]
    for i, s in enumerate(信息.get("段落", [])):
        a, b = s["起"] * 4 * 60.0 / 信息["速度"], s["止"] * 4 * 60.0 / 信息["速度"]
        ax.axvspan(a, b, color=颜色[i % len(颜色)], alpha=0.13, lw=0)
        ax.text((a + b) / 2, 0.92, s["名称"], color="#e8e8ea", fontsize=10.5,
                ha="center", va="top", transform=ax.get_xaxis_transform())
        ax.axvline(a, color="#fff", alpha=0.3, lw=0.8, ls="--")
    ax.fill_between(tt, mins, maxs, color="#f2f2f4", lw=0, alpha=0.95)
    ax.set_xlim(0, 总时长)
    ax.set_ylim(-1.02, 1.02)
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(colors="#8b93a1", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#2a2f3a")
    ax.grid(axis="x", color="#20242e", lw=0.5)
    ax.set_title(f"《{信息['标题']}》 · {信息['速度']} BPM · {总时长/60:.1f} 分钟",
                 color="#f4f4f6", fontsize=15, pad=12, loc="left")

    hop = int(0.01 * SR)
    env = np.sqrt(滑动平均(mono ** 2, hop))[::hop]
    ax2 = fig.add_axes([0.05, 0.30, 0.92, 0.16], sharex=ax)
    ax2.set_facecolor("#0b0d12")
    ax2.plot(np.arange(len(env)) * 0.01, 20 * np.log10(env + 1e-9), color="#f0b429", lw=0.8)
    ax2.set_ylim(-45, 0)
    ax2.tick_params(colors="#8b93a1", labelsize=8)
    for sp in ax2.spines.values():
        sp.set_color("#2a2f3a")
    ax2.grid(color="#20242e", lw=0.5)

    ax3 = fig.add_axes([0.05, 0.07, 0.92, 0.19], sharex=ax)
    f2, t2, S = sg.spectrogram(mono, SR, nperseg=2048, noverlap=1536)
    Sdb = 10 * np.log10(S + 1e-12)
    ax3.pcolormesh(t2, f2, Sdb, shading="auto", cmap="magma",
                   vmin=np.max(Sdb) - 78, vmax=np.max(Sdb))
    ax3.set_ylim(40, 12000)
    ax3.set_yscale("log")
    ax3.tick_params(colors="#8b93a1", labelsize=8)
    ax3.set_xlabel("时间 (s)", color="#8b93a1", fontsize=9)
    for sp in ax3.spines.values():
        sp.set_color("#2a2f3a")
    fig.savefig(路径, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return 路径


def 写时间表(信息, 路径):
    速度 = 信息["速度"]
    小节秒 = 4 * 60.0 / 速度
    行 = []
    for s in 信息.get("段落", []):
        行.append((round(s["起"] * 小节秒, 3), f"{int(s['起'] * 小节秒 // 60):02d}:{s['起'] * 小节秒 % 60:06.3f}",
                   int(s["起"]) + 1, s["名称"], "段落"))
    # 只标到音乐本体结束（不含混响尾巴），没有段落表时也能正确截止
    音乐时长 = 信息.get("音乐时长", max(0.0, 信息["时长"] - 信息.get("尾巴", 0.0)))
    总小节 = int(round(音乐时长 / 小节秒))
    for bar in range(0, 总小节, 4):
        行.append((round(bar * 小节秒, 3), f"{int(bar * 小节秒 // 60):02d}:{bar * 小节秒 % 60:06.3f}",
                   bar + 1, "", "四小节重拍"))
    行.sort(key=lambda r: (r[0], r[4]))
    with open(路径, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["时间秒", "时间码", "小节", "段落", "类型"])
        w.writerows(行)
    return 行


def 体检(mixd, 信息, 段落秒, 未达标=None, 真峰值=None):
    """渲染后自检：每段响度、频段占比、总线配平，逐项给出“通过 / 注意”。"""
    结果 = {"段落响度": [], "频段占比": {}, "检查": []}
    L = float(lufs(mixd))
    tp = true_peak(mixd) if 真峰值 is None else 真峰值
    tp_db = 20 * np.log10(tp + 1e-9)
    结果["响度LUFS"] = round(L, 2)
    结果["真峰值dBTP"] = round(tp_db, 2)

    小节秒 = 4 * 60.0 / 信息["速度"]
    段 = []
    for s in 段落秒:
        a = int(round(s["起"] * 小节秒 * SR))
        b = min(len(mixd), int(round(s["止"] * 小节秒 * SR)))
        if b - a < int(0.4 * SR):
            continue
        段.append({"名称": s["名称"], "LUFS": round(float(lufs(mixd[a:b])), 1)})
    结果["段落响度"] = 段

    f, P = sg.welch(np.mean(mixd, axis=1), SR, nperseg=8192)
    tot = float(P.sum()) + 1e-20

    def 占比(lo, hi):
        return round(float(100 * P[(f >= lo) & (f < hi)].sum() / tot), 1)

    频 = {"20-120Hz": 占比(20, 120), "120-250Hz": 占比(120, 250), "250-2000Hz": 占比(250, 2000),
          "2k-8k": 占比(2000, 8000), "8k-20k": 占比(8000, 20000)}
    结果["频段占比"] = 频

    def 有词(名, 词表):
        名 = 名.lower()
        return any(w.lower() in 名 for w in 词表)

    副歌 = next((x for x in reversed(段) if 有词(x["名称"], ("副歌", "高潮", "chorus", "drop"))), None)
    主歌 = next((x for x in 段 if 有词(x["名称"], ("主歌", "verse"))), None)
    前奏 = next((x for x in 段 if 有词(x["名称"], ("前奏", "intro"))), None)
    尾声 = next((x for x in reversed(段) if 有词(x["名称"], ("尾声", "尾奏", "outro"))), None)

    检查 = []
    检查.append({"项目": "真峰值", "实测": f"{tp_db:.2f} dBTP",
                 "判定": "通过" if tp_db <= -0.9 else "注意", "说明": "不超过 -1 dBTP"})
    if 副歌 and 主歌:
        d = 副歌["LUFS"] - 主歌["LUFS"]
        检查.append({"项目": "副歌 vs 主歌", "实测": f"副歌高 {d:+.1f} dB",
                     "判定": "通过" if 1.9 <= d <= 4.1 else "注意", "说明": "目标 2–4 dB（±0.1 dB 容差）"})
    if 副歌 and 前奏:
        d = 副歌["LUFS"] - 前奏["LUFS"]
        检查.append({"项目": "前奏落差", "实测": f"比副歌低 {d:.1f} dB",
                     "判定": "通过" if d >= 4.0 else "注意", "说明": "目标 ≥4 dB"})
    if 副歌 and 尾声:
        d = 副歌["LUFS"] - 尾声["LUFS"]
        检查.append({"项目": "尾声落差", "实测": f"比副歌低 {d:.1f} dB",
                     "判定": "通过" if d >= 4.0 else "注意", "说明": "目标 ≥4 dB"})
    检查.append({"项目": "低频 20–120Hz", "实测": f"{频['20-120Hz']:.1f}%",
                 "判定": "通过" if 10 <= 频["20-120Hz"] <= 25 else "注意", "说明": "目标 10–25%"})
    检查.append({"项目": "中频 250–2000Hz", "实测": f"{频['250-2000Hz']:.1f}%",
                 "判定": "通过" if 45 <= 频["250-2000Hz"] <= 65 else "注意", "说明": "目标 45–65%"})
    检查.append({"项目": "高频 2–8kHz", "实测": f"{频['2k-8k']:.1f}%",
                 "判定": "通过" if 5 <= 频["2k-8k"] <= 15 else "注意", "说明": "目标 5–15%"})
    if 未达标:
        说明 = "，".join(f"{k} 差 {v:+.1f} dB" for k, v in 未达标.items())
        检查.append({"项目": "总线配平", "实测": 说明, "判定": "注意",
                     "说明": "已达配平上限，调整谱面分贝或降低该总线目标电平"})
    else:
        检查.append({"项目": "总线配平", "实测": "全部到位", "判定": "通过", "说明": "各总线达到目标电平"})
    结果["检查"] = 检查
    return 结果


def 打印体检(结果):
    print("体检：")
    print(f"  响度 {结果['响度LUFS']:.2f} LUFS，真峰值 {结果['真峰值dBTP']:.2f} dBTP")
    if 结果["段落响度"]:
        print("  段落 LUFS：" + " | ".join(f"{x['名称']} {x['LUFS']:.1f}" for x in 结果["段落响度"]))
    print("  频段：" + " | ".join(f"{k} {v:.1f}%" for k, v in 结果["频段占比"].items()))
    for c in 结果["检查"]:
        print(f"  [{c['判定']}] {c['项目']}：{c['实测']}（{c['说明']}）")


def 短版区间(副歌秒, 秒数, 小节秒, 总长):
    """短版从副歌起点开始，长度取最接近的整小节数，不超出曲长。"""
    需小节 = max(1, int(round(秒数 / 小节秒)))
    起 = round(副歌秒 / 小节秒) * 小节秒
    止 = min(总长, 起 + 需小节 * 小节秒)
    return 起, 止, 需小节


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--乐曲", required=True)
    ap.add_argument("--输出", default="成品")
    ap.add_argument("--响度", type=float, default=-13.0)
    ap.add_argument("--试听秒", type=float, default=5.0)
    ap.add_argument("--短版", type=float, default=0.0, help="额外导出 N 秒短视频版（从副歌起，按小节对齐）")
    ap.add_argument("--不试听", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.输出, exist_ok=True)
    曲目路径 = os.path.abspath(args.乐曲)
    spec = importlib.util.spec_from_file_location("用户乐曲", 曲目路径)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(曲目路径))
    spec.loader.exec_module(mod)
    曲 = getattr(mod, "曲", None)
    if 曲 is None:
        raise SystemExit("乐曲文件里需要有一个名为“曲”的 乐曲 实例")

    信息 = 曲.保存(args.输出)
    print(f"分轨完成：{信息['时长']:.1f}s，{len(信息['总线'])} 条总线")
    mid文件 = os.path.join(args.输出, f"{信息['标题']}.mid")
    曲.保存MIDI(mid文件)
    print("MIDI：", mid文件)
    if 信息.get("调外音"):
        print(f"调性提醒：{信息['调性']} 下有 {len(信息['调外音'])} 个调外音（详见 乐谱信息.json）")

    # 保留 float32，逐总线转 float64 处理，避免整张分轨字典内存翻倍
    with np.load(os.path.join(args.输出, "分轨.npz")) as 数据:
        分轨 = {k: 数据[k] for k in 数据.files}
    if not 分轨:
        raise SystemExit("乐曲里没有任何音符，无法渲染")
    n = max(len(v) for v in 分轨.values())

    增益, 未达 = 自动配平(分轨, 曲.目标电平)
    for k, g in 增益.items():
        print(f"  {k:4s} 自动增益 {g:+.1f} dB")

    侧 = 侧链(分轨)
    dry = np.zeros((n, 2))
    send = np.zeros(n)
    for 名, x in 分轨.items():
        if not np.any(x):
            continue
        高通 = 曲.总线高通.get(名, 总线高通.get(名, 60))
        x = hp2(x, 高通) * db2lin(增益.get(名, 0.0))
        压缩 = 曲.侧链压缩.get(名, 名 in 总线压缩)
        if 侧 is not None and 压缩 and len(侧) == len(x):
            x = x * 侧[:, None]
        dry += x
        send += np.mean(x, axis=1) * 曲.混响量.get(名, 0.3)

    ir = make_ir(rt60=2.6, predelay=0.03, seed=23, bright=0.7)
    wet = convolve_stereo(send, ir)
    wet = hp2(wet, 200)
    mixd = dry + wet * 0.6

    mid = (mixd[:, 0] + mixd[:, 1]) * 0.5
    side = (mixd[:, 0] - mixd[:, 1]) * 0.5 * 1.22
    mixd = np.stack([mid + side, mid - side], axis=1)

    mixd, L, tp_lin = 母带(mixd, args.响度)
    tp = 20 * np.log10(tp_lin + 1e-9)
    print(f"母带：{L:.2f} LUFS，真峰值 {tp:.2f} dBTP，采样峰值 {20*np.log10(np.max(np.abs(mixd))+1e-9):.2f} dBFS")

    # 只淡出混响尾巴；尾巴为 0 时只做 20ms 防点击淡出
    音乐尾 = int(round(信息.get("音乐时长", 信息["时长"]) * SR))
    尾巴样本 = max(0, len(mixd) - 音乐尾)
    fo = min(int(2.0 * SR), 尾巴样本) if 尾巴样本 > 0 else min(int(0.02 * SR), max(1, len(mixd) // 4))
    if fo > 0:
        mixd[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.3
    fi = int(0.012 * SR)
    mixd[:fi] *= np.linspace(0, 1, fi)[:, None]

    段落秒 = [{**s, "_秒": s["起"] * 4 * 60.0 / 信息["速度"]}
              for s in 信息.get("段落", [])]
    副歌 = 找副歌(段落秒)

    体检结果 = 体检(mixd, 信息, 段落秒, 未达, 真峰值=tp_lin)
    打印体检(体检结果)

    主文件 = os.path.join(args.输出, f"{信息['标题']}_{int(信息['速度'])}BPM.wav")
    wav, mp3, 失败原因 = 导出音频(mixd, 主文件)
    print("导出：", wav)
    if 失败原因:
        print(f"提示：{失败原因}；已保留 WAV")

    if args.短版 > 0:
        小节秒 = 4 * 60.0 / 信息["速度"]
        if 副歌 is None:
            副歌 = 找最佳起点(mixd, args.短版)
        起秒, 止秒, 需小节 = 短版区间(副歌, args.短版, 小节秒, len(mixd) / SR)
        起, 止 = int(round(起秒 * SR)), int(round(止秒 * SR))
        段 = mixd[起:止].copy()
        nf = int(0.01 * SR)
        段[:nf] *= np.linspace(0, 1, nf)[:, None]
        ff = min(int(1.2 * SR), max(1, len(段) // 4))
        段[-ff:] *= np.linspace(1, 0, ff)[:, None] ** 1.2
        短 = os.path.join(args.输出, f"{信息['标题']}_短版{int(args.短版)}秒.wav")
        _, _, 短失败 = 导出音频(段, 短)
        if 短失败:
            print(f"  短版 MP3：{短失败}")
        print(f"导出短版：{短}（实际 {止秒 - 起秒:.1f}s = {需小节} 小节，从 {起秒:.1f}s 起）")

    if not args.不试听:
        结果, 跳过 = 切试听(mixd, 分轨, args.输出, 段落秒, args.试听秒, 信息.get("乐器"))
        print(f"试听：{len(结果)} 段，每段 {args.试听秒:.0f} 秒 → {os.path.join(args.输出, '试听')}")
        if 跳过:
            print("  跳过（试听片段内没有内容）：" + "、".join(跳过))

    图 = 画图(mixd, 信息, os.path.join(args.输出, "波形与结构.png"))
    if 图:
        print("结构图：", 图)
    行 = 写时间表(信息, os.path.join(args.输出, "卡点时间表.csv"))
    print(f"时间表：{len(行)} 行")

    摘要 = {"标题": 信息["标题"], "速度": 信息["速度"], "时长": round(len(mixd) / SR, 2),
            "响度LUFS": round(L, 2), "真峰值dBTP": round(tp, 2),
            "峰值dBFS": round(20 * np.log10(np.max(np.abs(mixd)) + 1e-9), 2),
            "自动增益": {k: round(v, 1) for k, v in 增益.items()},
            "文件": [os.path.basename(wav)] + ([os.path.basename(mp3)] if mp3 else []) + [os.path.basename(mid文件)],
            "乐器": 信息.get("乐器", {}),
            "调性": 信息.get("调性"), "调外音": 信息.get("调外音", []),
            "体检": 体检结果}
    with open(os.path.join(args.输出, "生成报告.json"), "w", encoding="utf-8") as f:
        json.dump(摘要, f, ensure_ascii=False, indent=2)
    print("完成：", json.dumps({k: 摘要[k] for k in ("标题", "速度", "时长", "响度LUFS", "真峰值dBTP", "文件")},
                             ensure_ascii=False))



if __name__ == "__main__":
    main()
