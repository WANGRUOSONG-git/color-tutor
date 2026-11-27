"""图像处理引擎：按参数对图像做真实调色，用于生成目标图与用户预览。"""

from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image, ImageFilter

from params import (
    CAT_TONE, CAT_COLOR, CAT_CURVE, CAT_DETAIL, CAT_EFFECT, CAT_ALL,
    ParamDef, PARAMS, default_params, params_for,
)


MAX_SIDE = 1200


def load_image(path: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return img.copy()


def to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float32) / 255.0


def to_image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), "RGB")


def _smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blur(arr: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0.2:
        return arr
    h, w = arr.shape[:2]
    pil = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), "RGB")
    r = max(0.4, radius * min(h, w) / 1000.0)
    out = pil.filter(ImageFilter.GaussianBlur(r))
    return np.asarray(out, dtype=np.float32) / 255.0


def _luma(arr: np.ndarray) -> np.ndarray:
    return arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722


def _rgb_to_hsv(arr: np.ndarray):
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.max(arr, axis=-1)
    mn = np.min(arr, axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    eps = 1e-8
    m = d > eps
    is_r = m & (mx == r)
    is_g = m & (mx == g) & ~is_r
    is_b = m & (mx == b) & ~is_r & ~is_g
    h[is_r] = (((g[is_r] - b[is_r]) / d[is_r]) % 6.0)
    h[is_g] = (b[is_g] - r[is_g]) / d[is_g] + 2.0
    h[is_b] = (r[is_b] - g[is_b]) / d[is_b] + 4.0
    h = h / 6.0
    s = np.where(mx > eps, d / np.maximum(mx, eps), 0.0)
    return np.stack([h, s, mx], axis=-1)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    h6 = h * 6.0
    i = np.floor(h6).astype(np.int64) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    cases = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = np.empty_like(hsv)
    for k in range(6):
        m = i == k
        out[m] = np.stack([cases[k][0][m], cases[k][1][m], cases[k][2][m]], axis=-1)
    return out


def apply_adjustments(image: Image.Image, params: Dict[str, float]) -> Image.Image:
    """把一组参数作用到图像上，返回新的 PIL 图像。"""
    arr = to_array(image).copy()
    p = {k: float(v) for k, v in params.items()}

    # 1. 曝光 / 白平衡 / 色阶（线性域）
    if p.get("exposure", 0):
        arr = arr * (2.0 ** p["exposure"])

    t = p.get("temperature", 0) / 100.0
    ti = p.get("tint", 0) / 100.0
    if t or ti:
        gains = np.array([
            1.0 + 0.30 * t + 0.12 * ti,
            1.0 - 0.10 * ti,
            1.0 - 0.30 * t + 0.12 * ti,
        ], dtype=np.float32)
        arr = arr * gains

    for key, amount in (("blacks", p.get("blacks", 0)), ("whites", p.get("whites", 0))):
        if amount:
            lum = _luma(arr)
            if key == "blacks":
                mask = 1.0 - _smoothstep(0.0, 0.35, lum)
            else:
                mask = _smoothstep(0.65, 1.0, lum)
            arr = arr + (amount / 100.0) * mask[..., None] * 0.35

    # 2. 高光 / 阴影 / 亮度 / 对比度
    lum = _luma(arr)
    hi = p.get("highlights", 0) / 100.0
    sh = p.get("shadows", 0) / 100.0
    if hi or sh:
        hi_mask = _smoothstep(0.45, 0.95, lum)
        sh_mask = 1.0 - _smoothstep(0.05, 0.55, lum)
        arr = arr + hi * hi_mask[..., None] * 0.45 + sh * sh_mask[..., None] * 0.45

    if p.get("brightness", 0):
        arr = arr + (p["brightness"] / 100.0) * 0.28

    if p.get("contrast", 0):
        arr = (arr - 0.5) * (1.0 + (p["contrast"] / 100.0) * 1.2) + 0.5

    # 3. 伽马与曲线
    if p.get("gamma", 1.0) != 1.0:
        arr = np.power(np.clip(arr, 0, 1), 1.0 / max(p["gamma"], 0.05))

    curve = p.get("curve", 0) / 100.0
    if curve:
        arr = arr + curve * arr * (1.0 - arr) * (arr - 0.5) * 4.0

    for key, amount in (("red_gain", p.get("red_gain", 0)),
                        ("green_gain", p.get("green_gain", 0)),
                        ("blue_gain", p.get("blue_gain", 0))):
        if amount:
            idx = {"red_gain": 0, "green_gain": 1, "blue_gain": 2}[key]
            arr[..., idx] = arr[..., idx] * (1.0 + amount / 100.0 * 0.6)

    # 4. 色相 / 饱和度 / 自然饱和度
    hue = p.get("hue", 0)
    sat = p.get("saturation", 0)
    vib = p.get("vibrance", 0)
    if hue or sat or vib:
        hsv = _rgb_to_hsv(np.clip(arr, 0, 1))
        if hue:
            hsv[..., 0] = (hsv[..., 0] + hue / 360.0) % 1.0
        if sat:
            hsv[..., 1] = hsv[..., 1] * (1.0 + sat / 100.0)
        if vib:
            hsv[..., 1] = hsv[..., 1] * (1.0 + (vib / 100.0) * (1.0 - hsv[..., 1]))
        hsv[..., 1] = np.clip(hsv[..., 1], 0, 1)
        arr = _hsv_to_rgb(hsv)

    # 5. 去朦胧（简化：对比度 + 饱和度联动）
    dehaze = p.get("dehaze", 0) / 100.0
    if dehaze:
        lum = _luma(arr)
        arr = arr + dehaze * (arr - lum[..., None]) * 0.5
        arr = (arr - 0.5) * (1.0 + dehaze * 0.35) + 0.5

    # 6. 纹理 / 清晰度（局部对比）
    texture = p.get("texture", 0) / 100.0
    if texture:
        detail = arr - _blur(arr, 2.5)
        arr = arr + texture * detail * 1.4

    clarity = p.get("clarity", 0) / 100.0
    if clarity:
        detail = arr - _blur(arr, 18.0)
        arr = arr + clarity * detail * 1.8

    # 7. 锐化 / 降噪
    sharpen = p.get("sharpen", 0) / 100.0
    if sharpen:
        detail = arr - _blur(arr, 1.3)
        arr = arr + sharpen * detail * 1.2

    denoise = p.get("denoise", 0) / 100.0
    if denoise:
        smooth = _blur(arr, 2.2)
        k = denoise * 0.65
        arr = arr * (1.0 - k) + smooth * k

    # 8. 色调分级 / 褪色 / 辉光
    grade = p.get("color_grade", 0) / 100.0
    if grade:
        lum = _luma(arr)
        warm = (lum[..., None] - 0.5) * grade * 0.30
        arr = arr + warm * np.array([1.0, 0.15, -1.0], dtype=np.float32)

    fade = p.get("fade", 0) / 100.0
    if fade:
        arr = arr * (1.0 - fade * 0.22) + fade * 0.11

    bloom = p.get("bloom", 0) / 100.0
    if bloom:
        lum = _luma(arr)
        mask = _smoothstep(0.65, 1.0, lum)
        glow = _blur(arr * mask[..., None], 22.0)
        arr = arr + bloom * glow * 1.5

    # 9. 暗角 / 颗粒
    vignette = p.get("vignette", 0) / 100.0
    if vignette:
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 1.4142
        mask = _smoothstep(0.35, 1.0, r)
        arr = arr * (1.0 + vignette * mask[..., None] * 0.7)

    grain = p.get("grain", 0) / 100.0
    if grain:
        rng = np.random.default_rng(20240517)
        noise = rng.normal(0.0, 1.0, arr.shape[:2]).astype(np.float32)
        arr = arr + (grain * 0.07) * noise[..., None]

    return to_image(arr)


# 精选调色配方：核心是「柔和光影 + 低饱和 + 小幅度」，保证成片比原图好看。
# 原则：不拉高饱和（多为 -5~-20），对比度控制在 ±15 内，靠曝光/高光/阴影/白色色阶立层次。
# 结构：(风格名, {参数键: 目标值})
STYLE_PRESETS = {
    CAT_TONE: [
        ("柔和提亮", {"exposure": 0.3, "brightness": 8, "contrast": -6,
                     "highlights": -20, "shadows": 18, "whites": 20, "blacks": -5}),
        ("通透清新", {"exposure": 0.25, "brightness": 5, "contrast": 5,
                     "highlights": -28, "shadows": 15, "whites": 18, "blacks": -8}),
        ("温润低对比", {"exposure": 0.15, "brightness": 4, "contrast": -10,
                      "highlights": -15, "shadows": 12, "whites": 8, "blacks": 10}),
        ("轻电影感", {"exposure": 0.0, "brightness": -2, "contrast": 14,
                     "highlights": -20, "shadows": -12, "whites": 10, "blacks": -12}),
    ],
    CAT_COLOR: [
        ("日系低饱和", {"temperature": -8, "tint": 3, "saturation": -12, "vibrance": 6, "hue": 0}),
        ("暖调柔和", {"temperature": 16, "tint": 2, "saturation": -6, "vibrance": 8, "hue": 0}),
        ("清冷干净", {"temperature": -18, "tint": -2, "saturation": -8, "vibrance": 5, "hue": 0}),
        ("复古褪色", {"temperature": 12, "tint": 5, "saturation": -18, "vibrance": -4, "hue": -3}),
    ],
    CAT_CURVE: [
        ("柔和 S 曲线", {"gamma": 1.06, "curve": 12, "red_gain": 2, "green_gain": 0, "blue_gain": -2}),
        ("提亮中间调", {"gamma": 1.18, "curve": 6, "red_gain": 1, "green_gain": 1, "blue_gain": 0}),
        ("轻压电影感", {"gamma": 0.9, "curve": 12, "red_gain": -2, "green_gain": 0, "blue_gain": 3}),
        ("低反差柔和", {"gamma": 1.04, "curve": -15, "red_gain": 1, "green_gain": 0, "blue_gain": 1}),
    ],
    CAT_DETAIL: [
        ("自然清晰", {"clarity": 10, "texture": 6, "sharpen": 22, "denoise": 8, "dehaze": 6}),
        ("柔焦朦胧", {"clarity": -12, "texture": -6, "sharpen": 8, "denoise": 15, "dehaze": -8}),
        ("细腻质感", {"clarity": 12, "texture": 10, "sharpen": 30, "denoise": 10, "dehaze": 5}),
        ("纯净通透", {"clarity": 6, "texture": 2, "sharpen": 15, "denoise": 40, "dehaze": 8}),
    ],
    CAT_EFFECT: [
        ("轻胶片", {"vignette": -15, "grain": 18, "fade": 12, "color_grade": 5, "bloom": 0}),
        ("暗角电影", {"vignette": -18, "grain": 8, "fade": 8, "color_grade": 9, "bloom": 4}),
        ("柔光梦幻", {"vignette": -8, "grain": 4, "fade": 10, "color_grade": 4, "bloom": 25}),
        ("旧时光", {"vignette": -12, "grain": 22, "fade": 18, "color_grade": 3, "bloom": 0}),
    ],
    CAT_ALL: [
        ("日系小清新", {
            "exposure": 0.3, "brightness": 6, "contrast": -8, "highlights": -22,
            "shadows": 18, "whites": 20, "temperature": -10, "tint": 3,
            "saturation": -12, "vibrance": 8, "gamma": 1.1, "clarity": -5,
            "fade": 10, "vignette": -10,
        }),
        ("复古胶片", {
            "exposure": 0.2, "brightness": 3, "contrast": 6, "highlights": -18,
            "shadows": 10, "whites": 12, "temperature": 14, "tint": 4,
            "saturation": -16, "vibrance": -4, "gamma": 0.98, "curve": 8,
            "clarity": 8, "grain": 20, "fade": 16, "vignette": -16, "color_grade": 6,
        }),
        ("青橙电影", {
            "exposure": 0.05, "brightness": 0, "contrast": 10, "highlights": -20,
            "shadows": -5, "whites": 12, "temperature": 6, "tint": -2,
            "saturation": -4, "vibrance": 5, "gamma": 1.06, "curve": 8,
            "clarity": 10, "dehaze": 5, "vignette": -12, "color_grade": 8,
        }),
        ("明亮通透", {
            "exposure": 0.28, "brightness": 5, "contrast": 3, "highlights": -26,
            "shadows": 16, "whites": 16, "blacks": -4, "temperature": 3,
            "saturation": -2, "vibrance": 8, "gamma": 1.10, "clarity": 6,
            "sharpen": 15, "dehaze": 6, "bloom": 3,
        }),
    ],
}


def random_target(category: str):
    """从精选配方中随机挑一套，加极小扰动，返回 (风格名, 参数字典)。

    扰动幅度控制在一档以内，保证处理后依然好看，同时每次略有不同。
    """
    rng = np.random.default_rng()
    presets = STYLE_PRESETS.get(category) or STYLE_PRESETS[CAT_ALL]
    name, preset = presets[int(rng.integers(0, len(presets)))]

    result = default_params()
    for key, value in preset.items():
        p = PARAMS[key]
        jitter_steps = int(rng.integers(-1, 2)) if p.step >= 1 else 0
        v = value + jitter_steps * p.step
        result[key] = round(float(np.clip(v, p.minimum, p.maximum)), 4)
    return name, result


def active_param_count(params: Dict[str, float]) -> int:
    return sum(1 for p in PARAMS.values() if params.get(p.key, p.default) != p.default)
