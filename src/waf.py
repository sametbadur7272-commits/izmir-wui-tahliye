"""Rüzgâr Düzeltme Faktörü (WAF) ve 10 m -> alev ortası rüzgâr zinciri.

Birincil kaynak:
- Andrews, P. L. (2012). Modeling wind adjustment factor and midflame wind speed for
  Rothermel's surface fire spread model. USDA Forest Service Gen. Tech. Rep. RMRS-GTR-266.
- Turner, J. A., & Lawson, B. D. (1978). Weather in the Canadian Forest Fire Danger Rating
  System (10 m -> 20 ft dönüşümü: U_20 = U_10 / 1.15; RMRS-GTR-266 s. 16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.rothermel import FT_TO_M

# 10 m rüzgârından 20 ft rüzgârına geçiş böleni (RMRS-GTR-266 s. 16, PDF s. 20)
U10_TO_U20_DIVISOR: float = 1.15  # 1 / 1.15 ≈ 0.869565 (≈ 0.87)

# BehavePlus korunaklı/açık geçiş eşiği (RMRS-GTR-266 s. 8, 14, PDF s. 12, 18)
SHELTERED_CROWN_FILL_THRESHOLD: float = 0.05

# Canlı yakıt nemi senaryo varsayımları (yüzde, %; 4.3b madde 4 - VARSAYIM)
LIVE_MOISTURE_PRESETS_PCT: dict[str, dict[str, float]] = {
    "kuru": {"m_herb_pct": 30.0, "m_wood_pct": 60.0},
    "tipik": {"m_herb_pct": 60.0, "m_wood_pct": 90.0},
}


@dataclass(frozen=True)
class WafResult:
    """WAF hesap sonucu."""

    waf: float
    is_sheltered: bool
    crown_fill: float
    fuel_depth_ft: float
    canopy_height_ft: float


@dataclass(frozen=True)
class WindChainResult:
    """10 m rüzgârdan alev ortası rüzgâra tek adımlı dönüşüm sonucu."""

    wind_10m_kmh: float
    wind_20ft_kmh: float
    waf: float
    midflame_wind_kmh: float
    is_sheltered: bool
    crown_fill: float


def unsheltered_waf(fuel_depth_ft: float) -> float:
    """Açık (korunaksız) yüzey yakıtı WAF değeri (RMRS-GTR-266 Denklem [1] ve [8], s. 8, 10).

    WAF = 1.83 / ln((20 + 0.36 * H) / (0.13 * H))
    H: yakıt yatağı derinliği (ft), H > 0.
    """
    if fuel_depth_ft <= 0.0:
        raise ValueError(f"Yakıt yatağı derinliği pozitif olmalıdır: {fuel_depth_ft}")
    ratio = (20.0 + 0.36 * fuel_depth_ft) / (0.13 * fuel_depth_ft)
    return 1.83 / math.log(ratio)


def crown_fill_portion(canopy_cover: float, crown_ratio: float) -> float:
    """Taç doluluk oranı f = CR * (CC / 3) (RMRS-GTR-266 Denklem [9] ve [10], s. 8, 11).

    canopy_cover (CC): tepe kapalılığı kesri [0, 1]
    crown_ratio (CR): taç oranı kesri [0, 1]
    """
    if not (0.0 <= canopy_cover <= 1.0):
        raise ValueError(f"canopy_cover [0, 1] aralığında olmalıdır: {canopy_cover}")
    if not (0.0 <= crown_ratio <= 1.0):
        raise ValueError(f"crown_ratio [0, 1] aralığında olmalıdır: {crown_ratio}")
    f_canopy = canopy_cover / 3.0
    return crown_ratio * f_canopy


def sheltered_waf(
    canopy_height_ft: float,
    canopy_cover: float,
    crown_ratio: float,
) -> float:
    """Korunaklı (örtü altı) yüzey yakıtı WAF değeri (RMRS-GTR-266 Denklem [2] ve [12], s. 8, 12).

    WAF = 0.555 / (sqrt(f * CH) * ln((20 + 0.36 * CH) / (0.13 * CH)))
    canopy_height_ft (CH): ağaç/tepe yüksekliği (ft), CH > 0.
    """
    if canopy_height_ft <= 0.0:
        raise ValueError(f"Tepe yüksekliği pozitif olmalıdır: {canopy_height_ft}")
    f_fill = crown_fill_portion(canopy_cover, crown_ratio)
    if f_fill <= 0.0:
        raise ValueError("Korunaklı WAF için taç doluluk oranı f > 0 olmalıdır.")
    ratio = (20.0 + 0.36 * canopy_height_ft) / (0.13 * canopy_height_ft)
    return 0.555 / (math.sqrt(f_fill * canopy_height_ft) * math.log(ratio))


def compute_waf(
    fuel_depth_ft: float,
    canopy_cover: float = 0.0,
    crown_ratio: float = 0.0,
    canopy_height_ft: float = 0.0,
) -> WafResult:
    """BehavePlus kuralına göre açık veya korunaklı WAF seçimi (RMRS-GTR-266 s. 8, 14).

    Taç doluluk oranı f = (CC / 3) * CR > 0.05 (%5) ise korunaklı WAF,
    aksi halde açık WAF uygulanır.
    """
    f_fill = crown_fill_portion(canopy_cover, crown_ratio)
    if f_fill > SHELTERED_CROWN_FILL_THRESHOLD:
        waf = sheltered_waf(canopy_height_ft, canopy_cover, crown_ratio)
        return WafResult(
            waf=waf,
            is_sheltered=True,
            crown_fill=f_fill,
            fuel_depth_ft=fuel_depth_ft,
            canopy_height_ft=canopy_height_ft,
        )
    waf = unsheltered_waf(fuel_depth_ft)
    return WafResult(
        waf=waf,
        is_sheltered=False,
        crown_fill=f_fill,
        fuel_depth_ft=fuel_depth_ft,
        canopy_height_ft=canopy_height_ft,
    )


def compute_waf_metric(
    fuel_depth_m: float,
    canopy_cover: float = 0.0,
    crown_ratio: float = 0.0,
    canopy_height_m: float = 0.0,
) -> WafResult:
    """Metre cinsinden yakıt derinliği ve tepe yüksekliği ile WAF hesabı."""
    fuel_depth_ft = fuel_depth_m / FT_TO_M
    canopy_height_ft = canopy_height_m / FT_TO_M if canopy_height_m > 0.0 else 0.0
    return compute_waf(
        fuel_depth_ft=fuel_depth_ft,
        canopy_cover=canopy_cover,
        crown_ratio=crown_ratio,
        canopy_height_ft=canopy_height_ft,
    )


def u10_to_midflame(
    wind_10m_kmh: float,
    fuel_depth_ft: float,
    canopy_cover: float = 0.0,
    crown_ratio: float = 0.0,
    canopy_height_ft: float = 0.0,
) -> WindChainResult:
    """10 m rüzgâr hızını tek zincirde alev ortası rüzgâr hızına dönüştürür.

    Adımlar:
    1) U_20 = U_10 / 1.15 (RMRS-GTR-266 s. 16; 0.87 çarpanı yalnızca bir kez uygulanır)
    2) WAF = compute_waf(...)
    3) U_mid = U_20 * WAF
    """
    if wind_10m_kmh < 0.0:
        raise ValueError(f"Rüzgâr hızı negatif olamaz: {wind_10m_kmh}")
    wind_20ft_kmh = wind_10m_kmh / U10_TO_U20_DIVISOR
    waf_res = compute_waf(
        fuel_depth_ft=fuel_depth_ft,
        canopy_cover=canopy_cover,
        crown_ratio=crown_ratio,
        canopy_height_ft=canopy_height_ft,
    )
    midflame_wind_kmh = wind_20ft_kmh * waf_res.waf
    return WindChainResult(
        wind_10m_kmh=wind_10m_kmh,
        wind_20ft_kmh=wind_20ft_kmh,
        waf=waf_res.waf,
        midflame_wind_kmh=midflame_wind_kmh,
        is_sheltered=waf_res.is_sheltered,
        crown_fill=waf_res.crown_fill,
    )
