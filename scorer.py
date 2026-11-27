"""打分模块：对比软件目标参数与用户提交参数。"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from engine import to_array
from params import ParamDef, display_value, params_for, score_span


@dataclass
class ParamScore:
    key: str
    name: str
    target: float
    user: float
    diff: float
    score: float
    target_text: str
    user_text: str


@dataclass
class ScoreResult:
    total: float
    level: str
    items: List[ParamScore]
    similarity: float


def _level(total: float) -> str:
    if total >= 90:
        return "优秀"
    if total >= 75:
        return "良好"
    if total >= 60:
        return "及格"
    return "需练习"


def score_submission(target: Dict[str, float], user: Dict[str, float],
                     category: str, target_img=None, user_img=None) -> ScoreResult:
    """按练习模式下的参数计算得分。

    单项误差 = |目标 - 用户| / 该参数的有效量程（见 params.PRACTICE_SPANS）。
    误差 <= 4% 得满分，>= 45% 得 0 分，中间线性过渡。
    """
    items: List[ParamScore] = []
    for p in params_for(category):
        t = float(target.get(p.key, p.default))
        u = float(user.get(p.key, p.default))
        span = score_span(p.key)
        err = abs(t - u) / span if span else 0.0
        ratio = min(1.0, max(0.0, (err - 0.04) / 0.41))
        item_score = (1.0 - ratio) * 100.0
        items.append(ParamScore(
            key=p.key,
            name=p.name,
            target=t,
            user=u,
            diff=u - t,
            score=item_score,
            target_text=display_value(p.key, t),
            user_text=display_value(p.key, u),
        ))

    total = float(np.mean([i.score for i in items])) if items else 0.0

    similarity = 0.0
    if target_img is not None and user_img is not None:
        a = to_array(target_img)
        b = to_array(user_img)
        # 用 RMSE 而非 MSE：MSE 是平方量，典型差异只有 0.001 量级，
        # 乘系数后仍接近 0，会让肉眼可见的差异也算成 99% 相似。
        # RMSE 与原图像素同量纲，更接近人眼对差异的感知：
        # 完全相同=100%，平均差约 8/255≈79%，差约 25/255≈45%。
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        similarity = min(100.0, 100.0 * float(np.exp(-rmse * 8.0)))

    return ScoreResult(
        total=round(total, 1),
        level=_level(total),
        items=items,
        similarity=round(similarity, 1),
    )
