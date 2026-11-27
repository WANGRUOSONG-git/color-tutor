"""调色参数定义：六大类练习的参数元数据。"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ParamDef:
    key: str
    name: str
    category: str
    minimum: float
    maximum: float
    default: float
    step: float = 1.0
    unit: str = ""
    hint: str = ""


CAT_TONE = "明暗与曝光"
CAT_COLOR = "色彩与白平衡"
CAT_CURVE = "曲线与通道"
CAT_DETAIL = "细节与质感"
CAT_EFFECT = "效果与风格"
CAT_ALL = "综合练习"

CATEGORIES = [CAT_TONE, CAT_COLOR, CAT_CURVE, CAT_DETAIL, CAT_EFFECT, CAT_ALL]

SINGLE_CATEGORIES = CATEGORIES[:5]


PARAM_DEFS: List[ParamDef] = [
    # 一、明暗与曝光
    ParamDef("exposure", "曝光", CAT_TONE, -3.0, 3.0, 0.0, 0.1, " EV", "整体线性提亮或压暗"),
    ParamDef("brightness", "亮度", CAT_TONE, -100, 100, 0, 1, "", "整体明暗，主要影响中间调"),
    ParamDef("contrast", "对比度", CAT_TONE, -100, 100, 0, 1, "", "拉开或压缩亮暗差"),
    ParamDef("highlights", "高光", CAT_TONE, -100, 100, 0, 1, "", "只调整画面亮部"),
    ParamDef("shadows", "阴影", CAT_TONE, -100, 100, 0, 1, "", "只调整画面暗部"),
    ParamDef("whites", "白色色阶", CAT_TONE, -100, 100, 0, 1, "", "定义白场切点"),
    ParamDef("blacks", "黑色色阶", CAT_TONE, -100, 100, 0, 1, "", "定义黑场切点"),

    # 二、色彩与白平衡
    ParamDef("temperature", "色温", CAT_COLOR, -100, 100, 0, 1, "", "负值偏蓝(冷)，正值偏黄(暖)"),
    ParamDef("tint", "色调", CAT_COLOR, -100, 100, 0, 1, "", "负值偏绿，正值偏洋红"),
    ParamDef("saturation", "饱和度", CAT_COLOR, -100, 100, 0, 1, "", "整体色彩鲜艳度"),
    ParamDef("vibrance", "自然饱和度", CAT_COLOR, -100, 100, 0, 1, "", "优先提升低饱和区域"),
    ParamDef("hue", "色相", CAT_COLOR, -180, 180, 0, 1, "°", "整体色彩相位旋转"),

    # 三、曲线与通道
    ParamDef("gamma", "伽马", CAT_CURVE, 0.4, 2.0, 1.0, 0.01, "", "大于 1 提亮中间调，小于 1 压暗"),
    ParamDef("curve", "曲线强度", CAT_CURVE, -100, 100, 0, 1, "", "正值增强对比，负值减弱"),
    ParamDef("red_gain", "红通道增益", CAT_CURVE, -100, 100, 0, 1, "", "单独调整红色通道"),
    ParamDef("green_gain", "绿通道增益", CAT_CURVE, -100, 100, 0, 1, "", "单独调整绿色通道"),
    ParamDef("blue_gain", "蓝通道增益", CAT_CURVE, -100, 100, 0, 1, "", "单独调整蓝色通道"),

    # 四、细节与质感
    ParamDef("clarity", "清晰度", CAT_DETAIL, -100, 100, 0, 1, "", "中频局部对比，增强通透感"),
    ParamDef("texture", "纹理", CAT_DETAIL, -100, 100, 0, 1, "", "细频表面纹理，正强化负平滑"),
    ParamDef("sharpen", "锐化", CAT_DETAIL, 0, 100, 0, 1, "", "边缘增强强度"),
    ParamDef("denoise", "降噪", CAT_DETAIL, 0, 100, 0, 1, "", "抑制画面噪点"),
    ParamDef("dehaze", "去朦胧", CAT_DETAIL, -100, 100, 0, 1, "", "去雾增通透，负值为加雾"),

    # 五、效果与风格
    ParamDef("vignette", "暗角", CAT_EFFECT, -100, 100, 0, 1, "", "负值压暗四角，正值提亮"),
    ParamDef("grain", "颗粒", CAT_EFFECT, 0, 100, 0, 1, "", "模拟胶片颗粒"),
    ParamDef("fade", "褪色", CAT_EFFECT, 0, 100, 0, 1, "", "抬黑压白，做旧胶片感"),
    ParamDef("color_grade", "色调分级", CAT_EFFECT, -100, 100, 0, 1, "", "正值高光偏暖阴影偏冷，负值相反"),
    ParamDef("bloom", "辉光", CAT_EFFECT, 0, 100, 0, 1, "", "高光溢出扩散"),
]


PARAMS: Dict[str, ParamDef] = {p.key: p for p in PARAM_DEFS}

# 评分用的“有效量程”：只取日常调色真正会用到的区间，而不是滑块的极限区间。
# 目标配方都在这些区间内，若仍用全量程算误差，轻微偏离也会被判成满分。
PRACTICE_SPANS: Dict[str, float] = {
    "exposure": 3.0, "brightness": 60, "contrast": 60,
    "highlights": 80, "shadows": 60, "whites": 60, "blacks": 40,
    "temperature": 60, "tint": 24, "saturation": 50,
    "vibrance": 40, "hue": 60,
    "gamma": 0.3, "curve": 40, "red_gain": 15, "green_gain": 15, "blue_gain": 15,
    "clarity": 50, "texture": 40, "sharpen": 50, "denoise": 60, "dehaze": 40,
    "vignette": 60, "grain": 40, "fade": 35, "color_grade": 40, "bloom": 40,
}


def score_span(key: str) -> float:
    """返回该参数在评分时使用的有效量程。"""
    return PRACTICE_SPANS.get(key, PARAMS[key].maximum - PARAMS[key].minimum)


def params_for(category: str) -> List[ParamDef]:
    """返回某一练习模式下参与评分与调节的参数。"""
    if category == CAT_ALL:
        return list(PARAM_DEFS)
    return [p for p in PARAM_DEFS if p.category == category]


def default_params() -> Dict[str, float]:
    return {p.key: p.default for p in PARAM_DEFS}


def clamp(value: float, p: ParamDef) -> float:
    return max(p.minimum, min(p.maximum, value))


def display_value(key: str, value: float) -> str:
    p = PARAMS[key]
    decimals = 2 if p.step < 0.1 else (1 if p.step < 1 else 0)
    return f"{value:.{decimals}f}{p.unit}"
