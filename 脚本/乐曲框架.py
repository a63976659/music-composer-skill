"""
乐曲框架.py -- 用 Python 写总谱，导出分轨

最小用法：
    from 乐曲框架 import 乐曲, 和弦, 音阶
    s = 乐曲(速度=108, 标题="示例")
    s.鼓("电子", 小节=0)
    s.贝斯("F", 0, "八分")
    s.分解("卡林巴", "F", 0)
    阶 = 音阶("F", "五声", 5)
    s.旋律("口哨", [(0, 1, 阶[0]), (1, 1, 阶[2])], 小节=0)
    s.保存("工程目录")

所有时间以“拍”为单位，1 小节 = 4 拍。
除音频分轨外，还会记录 MIDI 事件，可一并导出 .mid。
"""
from __future__ import annotations

import json
import math
import os
import struct

import numpy as np

import 乐器库 as 音色
from 合成引擎 import SR, mtof, pad as _铺底

# ---------------------------------------------------------------- 乐理
音名 = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
        "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10,
        "Bb": 10, "B": 11}
和弦型 = {
    "": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "m7": [0, 3, 7, 10],
    "maj7": [0, 4, 7, 11], "6": [0, 4, 7, 9], "m6": [0, 3, 7, 9],
    "sus2": [0, 2, 7], "sus4": [0, 5, 7], "add9": [0, 4, 7, 14],
    "dim": [0, 3, 6], "aug": [0, 4, 8], "9": [0, 4, 7, 10, 14],
    "m9": [0, 3, 7, 10, 14], "maj9": [0, 4, 7, 11, 14], "7sus4": [0, 5, 7, 10],
    "6/9": [0, 4, 7, 9, 14], "m6/9": [0, 3, 7, 9, 14],
    "11": [0, 4, 7, 10, 14, 17], "13": [0, 4, 7, 10, 14, 21],
}
调式表 = {
    "大调": [0, 2, 4, 5, 7, 9, 11],
    "小调": [0, 2, 3, 5, 7, 8, 10],
    "五声": [0, 2, 4, 7, 9],        # 宫商角徵羽（大调五声，去掉 4、7 级）
    "五声小调": [0, 3, 5, 7, 10],   # 羽调式五声
    "和声小调": [0, 2, 3, 5, 7, 8, 11],
}


def 解析调性(名称: str | None):
    """把 "C" / "C大调" / "D五声" / "A小调" 解析成 (根音音级, 音程表, 原名)。"""
    if not 名称:
        return None
    s = 名称.strip()
    根 = None
    for i in range(len(s), 0, -1):
        if s[:i] in 音名:
            根 = 音名[s[:i]]
            调式 = s[i:] or "大调"
            break
    if 根 is None:
        raise ValueError(f"看不懂的调性：{名称}")
    if 调式 not in 调式表:
        raise ValueError(f"不支持的调式：{调式}（可选 {list(调式表)}）")
    return 根, 调式表[调式], s


def _vlq(value: int) -> bytes:
    """MIDI variable-length quantity。"""
    value = max(0, int(value))
    buf = [value & 0x7F]
    value >>= 7
    while value:
        buf.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(buf))


def 和弦部件(名称: str):
    """返回 (根音音级, 和弦类型, 斜杠低音音级或 None)，供和弦与贝斯共用。"""
    名称 = 名称.strip()
    低音 = None
    if "/" in 名称 and not 名称.endswith("6/9"):
        名称, 低音名 = 名称.split("/", 1)
        名称, 低音名 = 名称.strip(), 低音名.strip()
        if 低音名 not in 音名:
            raise ValueError(f"看不懂的低音：{低音名}（{名称}/{低音名}）")
        低音 = 音名[低音名]
    根 = None
    型 = ""
    for i in range(len(名称), 0, -1):
        if 名称[:i] in 音名:
            根 = 音名[名称[:i]]
            型 = 名称[i:]
            break
    if 根 is None:
        raise ValueError(f"看不懂的和弦：{名称}")
    if 型 not in 和弦型:
        可选 = ", ".join(k if k else "大三" for k in 和弦型)
        raise ValueError(f"不支持的和弦类型：{名称}（类型 {型!r}；支持：{可选}）")
    return 根, 型, 低音


def 和弦(名称: str, 八度: int = 3):
    """把 "Dm7" / "Bb" / "F#sus4" / "G/B" 解析成 MIDI 音高列表。

    斜杠和弦（"G/B"）把低音放在和弦下方，且作为返回列表的第一个音；
    看不懂的根音或和弦类型直接报错，不会悄悄当成大三和弦。
    """
    根, 型, 低音 = 和弦部件(名称)
    音高 = 根 + 12 * (八度 + 1)
    音 = [音高 + 音程 for 音程 in 和弦型[型]]
    if 低音 is not None:
        低 = 低音 + 12 * (八度 + 1)
        while 低 >= 音高:
            低 -= 12
        音 = [低] + [x for x in 音 if x != 低]
    return 音


def 音阶(根: str, 调式: str = "大调", 八度: int = 4, 数量: int = 8):
    """返回从根音起、逐级上行的 MIDI 音高列表，写旋律时按级数取音用。

    例：阶 = 音阶("D", "五声", 4)  →  D4 E4 F#4 A4 B4 D5 E5 F#5
    """
    根 = 根.strip()
    if 根 not in 音名:
        raise ValueError(f"看不懂的根音：{根}")
    if 调式 not in 调式表:
        raise ValueError(f"不支持的调式：{调式}（可选 {list(调式表)}）")
    级 = 调式表[调式]
    基 = 音名[根] + 12 * (八度 + 1)
    return [基 + 级[i % len(级)] + 12 * (i // len(级)) for i in range(数量)]


def 拍位(小节: float, 拍: float = 0.0) -> float:
    return 小节 * 4.0 + 拍


# ---------------------------------------------------------------- 鼓谱
鼓谱 = {
    "流行": dict(底鼓=[0, 2], 拍手=[1, 3], 踩镲=[i * 0.5 for i in range(8)], 开镲=[], 沙锤=[]),
    "电子": dict(底鼓=[0, 1, 2, 3], 拍手=[1, 3], 踩镲=[i * 0.25 for i in range(16)],
                 开镲=[0.5, 2.5], 沙锤=[]),
    "摇滚": dict(底鼓=[0, 1.5, 2], 军鼓=[1, 3], 踩镲=[i * 0.5 for i in range(8)],
                 开镲=[], 沙锤=[]),
    "半速": dict(底鼓=[0, 2.5], 军鼓=[2], 踩镲=[i * 0.5 for i in range(8)],
                 开镲=[], 沙锤=[]),
    "抒情": dict(底鼓=[0, 3], 军鼓=[], 踩镲=[i * 1.0 for i in range(4)],
                 开镲=[], 沙锤=[]),
    "骤停": dict(底鼓=[0, 2], 军鼓=[], 踩镲=[], 开镲=[], 沙锤=[i * 0.25 for i in range(16)]),
    "推进": dict(底鼓=[0, 1, 2, 3], 拍手=[1, 3], 踩镲=[i * 0.25 for i in range(16)],
                 开镲=[0.5, 2.5], 沙锤=[i * 0.25 for i in range(16)]),
}

打击电平 = {"底鼓": -7.0, "军鼓": -15.0, "拍手": -13.0, "踩镲": -24.0,
            "开镲": -22.0, "沙锤": -30.0, "通鼓": -15.0, "太鼓": -11.0,
            "镲片": -20.0, "锣": -15.0, "梆子": -22.0}


class 乐曲:
    def __init__(self, 速度: float = 100.0, 标题: str = "未命名", 尾巴: float = 6.0,
                 人性化: float = 0.0, 摇摆: float = 0.0, 调性: str | None = None):
        if not math.isfinite(速度) or 速度 <= 0:
            raise ValueError("速度必须是大于 0 的有限数")
        if not math.isfinite(尾巴) or 尾巴 < 0:
            raise ValueError("尾巴必须是大于等于 0 的有限数")
        if not 0 <= 人性化 <= 1:
            raise ValueError("人性化必须在 0–1 之间（0 = 关闭）")
        if not 0 <= 摇摆 <= 1:
            raise ValueError("摇摆必须在 0–1 之间（0 = 关闭）")
        self.速度 = float(速度)
        self.拍长 = 60.0 / self.速度
        self.小节长 = 4 * self.拍长
        self.尾巴 = float(尾巴)
        self.标题 = 标题
        self.人性化 = float(人性化)
        self.摇摆 = float(摇摆)
        self.调性 = 解析调性(调性)
        self.调性音级 = ({(self.调性[0] + x) % 12 for x in self.调性[1]} if self.调性 else set())
        self.调外音 = []
        self.事件 = []
        # 自定义总线覆盖：{"对位": 90} / {"对位": True}
        self.总线高通 = {}
        self.侧链压缩 = {}
        self._midi通道 = {}
        self._MIDI通道池 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
        self.缓冲 = {}
        self.结束 = 0.0
        self.段落表 = []
        self.上一音 = {}
        self.乐器 = {}
        self._鼓型中 = False
        self.目标电平 = {"鼓组": -19.0, "贝斯": -21.0, "主音": -17.0,
                         "琶音": -25.0, "铺底": -28.0, "合唱": -30.0, "音效": -26.0}
        self.混响量 = {"鼓组": 0.10, "贝斯": 0.0, "主音": 0.32, "琶音": 0.30,
                       "铺底": 0.50, "合唱": 0.50, "音效": 0.40}

    # ---------------------------------------------------------- 底层
    def _记乐器(self, 总线: str, 名: str):
        列 = self.乐器.setdefault(总线, [])
        if 名 not in 列:
            列.append(名)

    def _摇摆拍(self, 拍: float) -> float:
        """只摇摆八分反拍（x.5）：0 = 关闭，1 = 三连音摇摆。"""
        if self.摇摆 and abs((拍 % 1.0) - 0.5) < 1e-6:
            return 拍 + self.摇摆 * 0.25
        return 拍

    def _人性化(self, 小节: float, 拍: float, 盐: int = 0):
        """返回 (调整后拍, 调整后秒, 力度倍率)；所有随机数都由种子确定，可复现。"""
        拍 = self._摇摆拍(拍)
        基拍 = 拍位(小节, 拍)
        种子 = int(round((基拍 * 997 + 盐 * 31) % (2 ** 31)))
        rng = np.random.default_rng(种子)
        抖动 = self.人性化 * 0.012 * rng.uniform(-1, 1) if self.人性化 else 0.0
        力度倍 = 1.0 + self.人性化 * 0.12 * rng.uniform(-1, 1) if self.人性化 else 1.0
        return 拍, 基拍 * self.拍长 + 抖动, 力度倍

    def _取MIDI通道(self, 键) -> int:
        """鼓固定通道 10；其余按 GM 程序分配通道，同程序音色共用通道。"""
        if 键 == "鼓组":
            return 9
        if 键 not in self._midi通道:
            self._midi通道[键] = self._MIDI通道池[len(self._midi通道) % len(self._MIDI通道池)]
        return self._midi通道[键]

    def _记MIDI(self, 总线: str, midi: int, 起秒: float, 时长秒: float, 力度: float, 音色名: str):
        程序 = getattr(音色, "MIDI程序", {}).get(音色名, 0)
        self.事件.append({
            "起": max(0.0, float(起秒)), "止": max(0.0, float(起秒 + 时长秒)),
            "MIDI": int(np.clip(midi, 0, 127)),
            "力度": int(np.clip(round(力度 * 127), 1, 127)),
            "通道": self._取MIDI通道("鼓组" if 总线 == "鼓组" else 程序), "音色": 音色名,
        })

    def _检查调性(self, midi: int, 位置: float, 音色: str, 总线: str):
        if self.调性 and midi % 12 not in self.调性音级:
            self.调外音.append({"秒": round(float(位置), 3), "MIDI": int(midi),
                              "音色": 音色, "总线": 总线})

    def _扩容(self, 样本数: int):
        for 名, buf in self.缓冲.items():
            if len(buf) < 样本数:
                新 = np.zeros((样本数, 2), np.float32)
                新[:len(buf)] = buf
                self.缓冲[名] = 新

    def 加(self, 总线: str, 音频, 拍位置: float, 分贝: float = 0.0,
          声像: float = 0.0):
        if 音频 is None or len(音频) == 0:
            return
        x = np.asarray(音频, float).ravel() * (10 ** (分贝 / 20.0))
        起点 = int(round(拍位置 * self.拍长 * SR))
        if 起点 < 0:
            x = x[-起点:]
            起点 = 0
        终点 = 起点 + len(x)
        if 起点 >= 1e9:
            return
        if 总线 not in self.缓冲:
            self.缓冲[总线] = np.zeros((max(终点, SR * 10), 2), np.float32)
        if 终点 > len(self.缓冲[总线]):
            self._扩容(终点 + SR)
        角度 = (声像 + 1.0) * np.pi / 4.0
        buf = self.缓冲[总线]
        buf[起点:终点, 0] += (x * np.cos(角度)).astype(np.float32)
        buf[起点:终点, 1] += (x * np.sin(角度)).astype(np.float32)
        self.结束 = max(self.结束, 终点 / SR)

    # ---------------------------------------------------------- 旋律
    def 音(self, 音色名: str, 音高: int, 拍数: float, 小节: float = 0.0,
         拍: float = 0.0, 分贝: float = -8.0, 声像: float = 0.0,
         力度: float = 1.0, 滑音: float | None = None, 总线: str = "主音",
          齐奏: int = 1, 八度: int = 0, 齐奏归一: bool = False, **kw):
        if not math.isfinite(拍数) or 拍数 < 0:
            raise ValueError("拍数必须是大于等于 0 的有限数")
        if int(齐奏) != 齐奏 or 齐奏 < 1:
            raise ValueError("齐奏必须是大于等于 1 的整数")
        if not math.isfinite(力度) or 力度 < 0:
            raise ValueError("力度必须是大于等于 0 的有限数")
        fn = 音色.MELODIC.get(音色名)
        if fn is None:
            raise KeyError(f"没有这个音色：{音色名}（见 乐器库.MELODIC）")
        self._记乐器(总线, 音色名)
        midi = 音高 + 12 * 八度
        拍, 位置, 力度倍 = self._人性化(小节, 拍, int(midi))
        实际力度 = float(np.clip(力度 * 力度倍, 0.0, 2.0))
        键 = (音色名, 总线)
        上一 = self.上一音.get(键)
        if 滑音 is not None:
            起音 = 上一[0] if 上一 is not None and 位置 >= 上一[1] - 1e-9 else midi
        elif 上一 is not None and 0 <= 位置 - 上一[1] <= 0.3 * self.拍长:
            起音 = 上一[0]
        else:
            起音 = midi
        self.上一音[键] = (midi, 位置)
        self._检查调性(midi, 位置, 音色名, 总线)
        self._记MIDI(总线, midi, 位置, 拍数 * self.拍长, 实际力度, 音色名)
        kw = dict(kw)
        if 音色名 in getattr(音色, "力度音色", set()):
            kw.setdefault("vel", 实际力度)
        归一 = math.sqrt(齐奏) if 齐奏归一 else max(齐奏, 1) ** 0.4
        for k in range(齐奏):
            偏 = 0.0 if 齐奏 == 1 else (k - (齐奏 - 1) / 2) * 0.004
            sig = fn(float(mtof(起音)) * (1 + 偏), float(mtof(midi)) * (1 + 偏),
                      拍数 * self.拍长, amp=实际力度 / 归一, seed=int(位置 * 97) + k, **kw)
            延迟拍 = (0.006 * k / self.拍长) if 齐奏 > 1 else 0.0
            self.加(总线, sig, 拍位(小节, 拍) + 延迟拍,
                    分贝, 声像 + 0.08 * (k - (齐奏 - 1) / 2))

    def 旋律(self, 音色名: str, 音符, 小节: float = 0.0, 分贝: float = -8.0,
             声像: float = 0.0, 总线: str = "主音", 八度: int = 0, 齐奏: int = 1,
             齐奏归一: bool = False, **kw):
        """音符表：[(拍偏移, 拍数, MIDI), ...] 或 [(拍偏移, 拍数, MIDI, 力度), ...]"""
        for n in 音符:
            off, dur, midi = n[0], n[1], n[2]
            力度 = n[3] if len(n) > 3 else 1.0
            self.音(音色名, midi, dur, 小节, off, 分贝, 声像, 力度, 总线=总线,
                    八度=八度, 齐奏=齐奏, 齐奏归一=齐奏归一, **kw)

    # ---------------------------------------------------------- 伴奏
    def 分解(self, 音色名: str, 和弦名: str, 小节: float, 型=(0, 1, 2, 3, 2, 1),
            步长: float = 0.5, 分贝: float = -24.0, 声像: float = 0.3,
            八度: int = 0, 总线: str = "琶音"):
        if not math.isfinite(步长) or 步长 <= 0:
            raise ValueError("步长必须是大于 0 的有限数")
        if not 型:
            raise ValueError("分解型不能为空")
        音 = [x + 12 * 八度 for x in 和弦(和弦名, 3)]
        n = int(round(4.0 / 步长))
        for i in range(n):
            下标 = 型[i % len(型)]
            # 下标超出和弦音数时自动升八度：型=(0,1,2,3,2,1) 对三和弦是 根-三-五-高八度根-五-三
            音高 = 音[下标 % len(音)] + 12 * (下标 // len(音))
            力度 = 0.9 if i % 2 == 0 else 0.6
            self.音(音色名, 音高, 步长 * 0.95, 小节, i * 步长, 分贝, 声像, 力度,
                    总线=总线, 滑音=None)

    def 铺底(self, 和弦名: str, 小节: float, 持续: float = 1.0, 分贝: float = -24.0,
            八度: int = 0, 总线: str = "铺底"):
        if not math.isfinite(持续) or 持续 < 0:
            raise ValueError("持续必须是大于等于 0 的有限数")
        self._记乐器(总线, "铺底")
        音 = [x + 12 * 八度 for x in 和弦(和弦名, 3)]
        位置 = 拍位(小节, 0) * self.拍长
        for m in 音:
            self._检查调性(m, 位置, "铺底", 总线)
            self._记MIDI(总线, m, 位置, 持续 * self.小节长 * 0.98, 0.7, "铺底")
        sig = _铺底([float(mtof(m)) for m in 音], 持续 * self.小节长 * 0.98,
                    amp=0.8, attack=0.35, release=0.6, bright=0.55, seed=int(小节 * 7))
        self.加(总线, sig, 拍位(小节, 0), 分贝, -0.05)

    def 和声(self, 和弦名: str, 小节: float, 持续: float = 1.0, 分贝: float = -28.0,
            八度: int = 0, 总线: str = "合唱"):
        if not math.isfinite(持续) or 持续 < 0:
            raise ValueError("持续必须是大于等于 0 的有限数")
        self._记乐器(总线, "合唱")
        音 = [x + 12 * 八度 for x in 和弦(和弦名, 3)[:3]]
        位置 = 拍位(小节, 0) * self.拍长
        for m in 音:
            self._检查调性(m, 位置, "合唱", 总线)
            self._记MIDI(总线, m, 位置, 持续 * self.小节长 * 0.98, 0.65, "合唱")
        sig = 音色.合唱([float(mtof(m)) for m in 音], 持续 * self.小节长 * 0.98,
                       amp=0.8, attack=0.55, release=0.7, seed=int(小节 * 11))
        self.加(总线, sig, 拍位(小节, 0), 分贝, 0.0)

    def 贝斯(self, 和弦名: str, 小节: float, 型: str = "八分", 分贝: float = -11.0,
            八度: int = 0, 总线: str = "贝斯"):
        self._记乐器(总线, "贝斯")
        根音级, 和弦类型, 低音音级 = 和弦部件(和弦名)
        根 = 根音级 + 12 * (2 + 1) + 12 * 八度
        五 = 根 + 和弦型[和弦类型][2]  # 真正的和弦五度：dim=6、aug=8，其余多为 7
        if 低音音级 is not None:
            低音 = 低音音级 + 12 * 3 + 12 * 八度
            while 低音 >= 根:
                低音 -= 12
        else:
            低音 = 根
        if 型 == "八分":
            谱 = [(0, 0.45, 低音), (0.5, 0.45, 低音), (1, 0.45, 低音 + 12), (1.5, 0.45, 低音),
                  (2, 0.45, 五), (2.5, 0.45, 低音 + 12), (3, 0.45, 五), (3.5, 0.45, 低音 + 12)]
        elif 型 == "半":
            谱 = [(0, 1.8, 低音), (2, 1.6, 低音), (3.5, 0.4, 五)]
        elif 型 == "全":
            谱 = [(0, 3.7, 低音)]
        elif 型 == "进行":
            谱 = [(0, 0.9, 低音), (1, 0.9, 低音 + 12), (2, 0.9, 五), (3, 0.9, 低音)]
        else:
            谱 = [(0, 1.8, 低音), (2, 1.6, 五)]
        for i, (off, dur, m) in enumerate(谱):
            self.音("贝斯", m, dur, 小节, off, 分贝, 0.0, 1.0 if i == 0 else 0.85,
                    总线=总线)

    # ---------------------------------------------------------- 鼓与音效
    def 打击(self, 种类: str, 小节: float, 拍: float = 0.0, 分贝: float | None = None,
            声像: float = 0.0, 力度: float = 1.0, 频率: float | None = None):
        if not math.isfinite(力度) or 力度 < 0:
            raise ValueError("力度必须是大于等于 0 的有限数")
        fn = 音色.DRUMS.get(种类)
        if fn is None:
            raise KeyError(f"没有这个打击乐：{种类}")
        if not self._鼓型中:
            self._记乐器("鼓组", 种类)
        盐 = sum(ord(c) for c in 种类)
        拍, 位置, 力度倍 = self._人性化(小节, 拍, 盐)
        实际力度 = float(np.clip(力度 * 力度倍, 0.0, 2.0))
        kw = {}
        if 频率 is not None and 种类 in ("太鼓", "通鼓", "梆子"):
            kw["f"] = 频率
        sig = fn(amp=实际力度, seed=int(拍位(小节, 拍) * 31), **kw)
        self.加("鼓组", sig, 拍位(小节, 拍), 打击电平.get(种类, -12.0) if 分贝 is None else 分贝,
                声像)
        鼓音 = getattr(音色, "DRUM_MIDI", {}).get(种类, 60)
        self._记MIDI("鼓组", 鼓音, 位置, 0.1, 实际力度, 种类)

    def 鼓(self, 型: str, 小节: float, 力度: float = 1.0, 填充: bool = True):
        p = 鼓谱.get(型)
        if p is None:
            raise KeyError(f"没有这个鼓型：{型}（可选 {list(鼓谱)}）")
        self._记乐器("鼓组", f"鼓:{型}")
        渐强 = 型 == "推进"

        def 强(off: float) -> float:
            # “推进”按 4 小节一组渐强：第 1 小节 0.55 → 第 4 小节末尾 1.0
            if not 渐强:
                return 力度
            u = ((int(小节) % 4) * 4 + off) / 16.0
            return 力度 * (0.55 + 0.45 * u)

        self._鼓型中 = True
        try:
            for off in p["底鼓"]:
                self.打击("底鼓", 小节, off, 力度=强(off) * (1.0 if off in (0, 2) else 0.85))
            for off in p.get("拍手", []):
                self.打击("拍手", 小节, off, 力度=强(off))
            for off in p.get("军鼓", []):
                self.打击("军鼓", 小节, off, 力度=强(off) * 0.8)
            for i, off in enumerate(p["踩镲"]):
                acc = 1.0 if abs(off % 1.0) < 1e-6 else 0.55
                self.打击("踩镲", 小节, off, 力度=强(off) * acc, 声像=0.28)
            for off in p.get("开镲", []):
                self.打击("开镲", 小节, off, 力度=强(off) * 0.7, 声像=0.3)
            for off in p.get("沙锤", []):
                self.打击("沙锤", 小节, off, 力度=强(off) * 0.6, 声像=-0.3)
            if 填充 and int(小节) % 4 == 3:
                for i, off in enumerate((3.0, 3.25, 3.5, 3.75)):
                    self.打击("通鼓", 小节, off, 力度=强(off) * (0.5 + 0.1 * i),
                              频率=[200, 175, 150, 125][i], 声像=0.15 - 0.1 * i)
        finally:
            self._鼓型中 = False

    def 音效(self, 种类: str, 小节: float = 0, 拍: float = 0.0, 分贝: float = -18.0,
            声像: float = 0.0, 长度: float = 1.0, **kw):
        if not math.isfinite(长度) or 长度 <= 0:
            raise ValueError("长度必须是大于 0 的有限数")
        fn = 音色.FX.get(种类)
        if fn is None:
            raise KeyError(f"没有这个音效：{种类}")
        self._记乐器("音效", 种类)
        if 种类 in ("上升音", "呼啸", "嗡鸣"):
            sig = fn(长度 * self.拍长 * kw.pop("拍数", 4.0), **kw)
        else:
            sig = fn(**kw)
        self.加("音效", sig, 拍位(小节, 拍), 分贝, 声像)

    def 段落(self, 名称: str, 起始小节: float, 结束小节: float):
        if not math.isfinite(起始小节) or not math.isfinite(结束小节) or 起始小节 < 0 or 结束小节 <= 起始小节:
            raise ValueError("段落必须满足 0 <= 起始小节 < 结束小节")
        self.段落表.append({"名称": 名称, "起": float(起始小节), "止": float(结束小节)})

    # ---------------------------------------------------------- 导出
    def 保存(self, 目录: str):
        if not self.缓冲:
            raise ValueError("乐曲里没有任何音符，无法保存")
        os.makedirs(目录, exist_ok=True)
        总长 = int((self.结束 + self.尾巴) * SR)
        结果 = {}
        for 名, buf in self.缓冲.items():
            b = buf[:总长]
            if len(b) < 总长:
                补 = np.zeros((总长 - len(b), 2), np.float32)
                b = np.concatenate([b, 补], axis=0)
            结果[名] = np.ascontiguousarray(b, dtype=np.float32)
        np.savez_compressed(os.path.join(目录, "分轨.npz"), **结果)
        信息 = {
            "标题": self.标题, "速度": self.速度, "时长": round(总长 / SR, 3),
            "音乐时长": round(self.结束, 3), "尾巴": self.尾巴,
            "段落": self.段落表, "目标电平": self.目标电平, "混响量": self.混响量,
            "总线": list(结果.keys()), "乐器": self.乐器,
            "总线高通": self.总线高通, "侧链压缩": self.侧链压缩,
            "调性": self.调性[2] if self.调性 else None, "调外音": self.调外音,
        }
        with open(os.path.join(目录, "乐谱信息.json"), "w", encoding="utf-8") as f:
            json.dump(信息, f, ensure_ascii=False, indent=2)
        return 信息

    def 保存MIDI(self, 路径: str):
        """导出标准 MIDI File（格式 0，480 PPQ）；鼓在通道 10，其余按音色分配通道。"""
        ppq = 480
        tempo = int(round(60_000_000 / self.速度))
        tempo = max(1, min(tempo, 0xFFFFFF))
        事件 = [(0, 0, b"\xff\x51\x03" + tempo.to_bytes(3, "big"))]
        程序表 = getattr(音色, "MIDI程序", {})
        当前程序 = {}
        for e in sorted(self.事件, key=lambda x: (x["起"], x["通道"], x["MIDI"])):
            起 = int(round(e["起"] * self.速度 / 60.0 * ppq))
            止 = int(round(e["止"] * self.速度 / 60.0 * ppq))
            ch = e["通道"]
            prog = 程序表.get(e["音色"], 0)
            if ch != 9 and 当前程序.get(ch) != prog:
                事件.append((起, 0, bytes([0xC0 | ch, prog & 0x7F])))
                当前程序[ch] = prog
            事件.append((起, 1, bytes([0x90 | ch, e["MIDI"], e["力度"]])))
            事件.append((止, 0, bytes([0x80 | ch, e["MIDI"], 0])))
        事件.sort(key=lambda x: (x[0], x[1]))
        轨 = bytearray()
        上一 = 0
        for tick, _, msg in 事件:
            轨 += _vlq(tick - 上一) + msg
            上一 = tick
        轨 += _vlq(0) + b"\xff\x2f\x00"
        头 = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppq)
        with open(路径, "wb") as f:
            f.write(头 + b"MTrk" + struct.pack(">I", len(轨)) + 轨)
        return 路径
