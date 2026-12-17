"""4.9-Final-3: Buca sınaması için önceden sabit kabul ölçütleri (sonuçlar görülmeden koda yazıldı)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BucaAcceptanceResult:
    iou_match: float
    circular_iou_median: float
    axis_diff_deg: float
    spearman_rho: float
    pass_iou: bool
    pass_axis: bool
    pass_spearman: bool
    passed_count: int


def axis_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    """180° modüler ana eksen açı farkı (0-90° aralığında)."""
    d = abs(float(a_deg) - float(b_deg)) % 180.0
    return min(d, 180.0 - d)


def evaluate_buca_acceptance(
    iou_match: float,
    circular_iou_median: float,
    model_axis_deg: float,
    effis_axis_deg: float,
    spearman_rho: float,
) -> BucaAcceptanceResult:
    """Önceden sabit 3 kabul ölçütünü değerlendirir:
    (i)   IoU_match > circular_iou_median
    (ii)  |ana_eksen_model - ana_eksen_EFFIS| <= 30°
    (iii) Spearman rho(tespit zamanı, model varış süresi) > 0.3
    """
    adiff = axis_angle_diff_deg(model_axis_deg, effis_axis_deg)
    p1 = bool(iou_match > circular_iou_median)
    p2 = bool(adiff <= 30.0)
    p3 = bool(spearman_rho > 0.3)
    return BucaAcceptanceResult(
        iou_match=float(iou_match),
        circular_iou_median=float(circular_iou_median),
        axis_diff_deg=adiff,
        spearman_rho=float(spearman_rho),
        pass_iou=p1,
        pass_axis=p2,
        pass_spearman=p3,
        passed_count=int(p1) + int(p2) + int(p3),
    )
