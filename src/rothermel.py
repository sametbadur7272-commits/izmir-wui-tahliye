"""Rothermel (1972) + Albini (1976a) yüzey yangını yayılım hızı modeli.

Birincil kaynaklar:
- Andrews, P. L. (2018). The Rothermel surface fire spread model and associated developments:
  A comprehensive explanation. USDA Forest Service Gen. Tech. Rep. RMRS-GTR-371.
- Scott, J. H., & Burgan, R. E. (2005). Standard fire behavior fuel models: A comprehensive
  set for use with Rothermel's surface fire spread model. USDA FS Gen. Tech. Rep. RMRS-GTR-153.

İç hesap birimleri (RMRS-GTR-371 Tablo 5, s. 16):
- Yük: lb/ft² (tablolardaki ton/acre * 2000/43560)
- SAV (σ): ft²/ft³ = 1/ft
- Derinlik (δ): ft
- Isıl değer (h): Btu/lb
- Parçacık yoğunluğu (ρ_p): lb/ft³
- Nem (M_f, M_x): kesir (kuru ağırlık oranı, örn. 0.08 = %8)
- Alev ortası rüzgâr hızı (U): ft/min
- Yayılım hızı (R): ft/min
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

# Birim dönüşüm ve yakıt parçacığı sabitleri (RMRS-GTR-153 s. 2, 17; RMRS-GTR-371 Tablo 8, s. 32-35; Tablo 27, s. 94)
TON_AC_TO_LB_FT2: float = 2000.0 / 43560.0  # 0.045913682277...
FT_TO_M: float = 0.3048
KMH_TO_FTMIN: float = 1000.0 / 60.0 / FT_TO_M  # ~54.6806649
MPH_TO_FTMIN: float = 88.0  # 5280 / 60

SAV_10H_DEFAULT: float = 109.0  # 1/ft (RMRS-GTR-153 s. 2, 17)
SAV_100H_DEFAULT: float = 30.0  # 1/ft (RMRS-GTR-153 s. 2, 17)
HEAT_CONTENT_DEFAULT: float = 8000.0  # Btu/lb (RMRS-GTR-153 Tablo 7, s. 18)
PARTICLE_DENSITY_DEFAULT: float = 32.0  # lb/ft³ (RMRS-GTR-153 s. 2, 17)
ST_TOTAL_MINERAL_DEFAULT: float = 0.0555  # kesir (RMRS-GTR-153 s. 2, 17)
SE_EFF_MINERAL_DEFAULT: float = 0.0100  # kesir (RMRS-GTR-153 s. 2, 17)

# Altı SAV sınıfı sınırları (Albini 1976a; RMRS-GTR-371 Tablo 6a, s. 17)
_G_BOUNDS = (1200.0, 192.0, 96.0, 48.0, 16.0)


@dataclass(frozen=True)
class FuelModel:
    """Standart yakıt modeli parametreleri (RMRS-GTR-153 Tablo 7, s. 18)."""

    code: str
    number: int
    w0_1h_tac: float
    w0_10h_tac: float
    w0_100h_tac: float
    w0_herb_tac: float
    w0_wood_tac: float
    is_dynamic: bool
    sav_1h: float
    sav_herb: float
    sav_wood: float
    depth_ft: float
    mx_dead: float  # kesir (ör. 0.15 = %15)
    heat_content: float = HEAT_CONTENT_DEFAULT


# RMRS-GTR-153 Tablo 7 (s. 18) ve RMRS-GTR-371 Tablo 8b-8e (s. 32-35)
FUEL_MODELS: dict[str, FuelModel] = {
    "GR1": FuelModel("GR1", 101, 0.10, 0.00, 0.00, 0.30, 0.00, True, 2200.0, 2000.0, 9999.0, 0.4, 0.15, 8000.0),
    "GR2": FuelModel("GR2", 102, 0.10, 0.00, 0.00, 1.00, 0.00, True, 2000.0, 1800.0, 9999.0, 1.0, 0.15, 8000.0),
    "SH5": FuelModel("SH5", 145, 3.60, 2.10, 0.00, 0.00, 2.90, False, 750.0, 9999.0, 1600.0, 6.0, 0.15, 8000.0),
    "SH7": FuelModel("SH7", 147, 3.50, 5.30, 2.20, 0.00, 3.40, False, 750.0, 9999.0, 1600.0, 6.0, 0.15, 8000.0),
    "TU5": FuelModel("TU5", 165, 4.00, 4.00, 3.00, 0.00, 3.00, False, 1500.0, 9999.0, 750.0, 1.0, 0.25, 8000.0),
    "TL8": FuelModel("TL8", 188, 5.80, 1.40, 1.10, 0.00, 0.00, False, 1800.0, 9999.0, 9999.0, 0.3, 0.35, 8000.0),
}


@dataclass(frozen=True)
class RothermelResult:
    """Rothermel yüzey yangını yayılım hesabı ara ve sonuç değerleri (US birimleri)."""

    ros_ftmin: float
    ros_no_wind_no_slope_ftmin: float
    reaction_intensity: float  # Btu/(ft²·min)
    propagating_flux_ratio: float
    phi_w: float
    phi_s: float
    bulk_density: float  # lb/ft³
    packing_ratio: float
    opt_packing_ratio: float
    char_sav: float  # 1/ft
    heat_sink: float  # Btu/ft³
    wind_limit_applied: bool

    @property
    def ros_mmin(self) -> float:
        return self.ros_ftmin * FT_TO_M

    @property
    def ros_kmh(self) -> float:
        return self.ros_mmin * 60.0 / 1000.0


def _sav_subclass(sigma: float) -> int:
    """Albini (1976a) 6 SAV alt sınıfı (RMRS-GTR-371 Tablo 6a, s. 17)."""
    if sigma >= 1200.0:
        return 0
    if sigma >= 192.0:
        return 1
    if sigma >= 96.0:
        return 2
    if sigma >= 48.0:
        return 3
    if sigma >= 16.0:
        return 4
    return 5  # < 16 -> g_ij = 0


def _moisture_damping(mf: float, mx: float) -> float:
    """Nem sönümleme katsayısı η_M (Rothermel 1972 eq. 29, 64-65; RMRS-GTR-371 Tablo 6b, s. 18)."""
    if mx <= 0.0:
        return 0.0
    rm = min(max(mf / mx, 0.0), 1.0)
    return max(0.0, 1.0 - 2.59 * rm + 5.11 * (rm ** 2) - 3.52 * (rm ** 3))


def dynamic_curing_fraction(m_herb: float) -> float:
    """Dinamik canlı ot yük aktarım oranı T (Burgan 1979; RMRS-GTR-371 s. 36).
    T = -1.11 * M_herb + 1.33, 0 <= T <= 1.0 (M_herb <= 0.30 -> 1.0; >= 1.20 -> 0.0).
    """
    return min(1.0, max(0.0, -1.11 * m_herb + 1.33))


def compute_rothermel(
    fuel: FuelModel,
    m_1h: float,
    m_10h: float,
    m_100h: float,
    m_herb: float = 0.60,
    m_wood: float = 0.90,
    midflame_wind_ftmin: float = 0.0,
    slope_tan: float = 0.0,
    curing_fraction: float | None = None,
    wind_limit: Literal["none", "andrews2013", "rothermel1972"] = "none",
) -> RothermelResult:
    """Rothermel (1972) + Albini (1976a) çok sınıflı yüzey yangını yayılım hesabı (RMRS-GTR-371 Tablo 6a-6c, s. 17-19)."""
    # 1. Dinamik canlı ot yük aktarımı (RMRS-GTR-153 s. 6; RMRS-GTR-371 s. 30, 36)
    w_1h = fuel.w0_1h_tac * TON_AC_TO_LB_FT2
    w_10h = fuel.w0_10h_tac * TON_AC_TO_LB_FT2
    w_100h = fuel.w0_100h_tac * TON_AC_TO_LB_FT2
    w_herb_init = fuel.w0_herb_tac * TON_AC_TO_LB_FT2
    w_wood = fuel.w0_wood_tac * TON_AC_TO_LB_FT2

    if fuel.is_dynamic and w_herb_init > 0.0:
        t_cure = dynamic_curing_fraction(m_herb) if curing_fraction is None else min(1.0, max(0.0, curing_fraction))
        w_dead_herb = t_cure * w_herb_init
        w_live_herb = w_herb_init - w_dead_herb
    else:
        w_dead_herb = 0.0
        w_live_herb = w_herb_init

    # Bileşen listeleri: (w0, sav, mf)
    dead_classes = [
        (w_1h, fuel.sav_1h, m_1h),
        (w_dead_herb, fuel.sav_herb, m_1h),  # RMRS-GTR-153 s. 6: nemi 1-h ile aynı
        (w_10h, SAV_10H_DEFAULT, m_10h),
        (w_100h, SAV_100H_DEFAULT, m_100h),
    ]
    live_classes = [
        (w_live_herb, fuel.sav_herb, m_herb),
        (w_wood, fuel.sav_wood, m_wood),
    ]

    dead_classes = [(w, s, m) for w, s, m in dead_classes if w > 0.0]
    live_classes = [(w, s, m) for w, s, m in live_classes if w > 0.0]

    total_w0 = sum(w for w, _, _ in dead_classes) + sum(w for w, _, _ in live_classes)
    if total_w0 <= 0.0 or not dead_classes:
        return RothermelResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    # 2. Yüzey alanı ve ağırlık faktörleri (Tablo 6a, s. 17)
    rho_p = PARTICLE_DENSITY_DEFAULT
    a_dead = [s * w / rho_p for w, s, _ in dead_classes]
    a_live = [s * w / rho_p for w, s, _ in live_classes]
    sum_a_dead = sum(a_dead)
    sum_a_live = sum(a_live)
    a_total = sum_a_dead + sum_a_live

    f_dead_j = [a / sum_a_dead for a in a_dead]
    f_live_j = [a / sum_a_live for a in a_live] if sum_a_live > 0.0 else []
    f_dead = sum_a_dead / a_total
    f_live = sum_a_live / a_total

    # Alt sınıf g_ij faktörleri (Tablo 6a, s. 17)
    def _g_factors(classes: list[tuple[float, float, float]], f_j: list[float]) -> list[float]:
        sub_sums: dict[int, float] = {}
        for (_, s, _), fj in zip(classes, f_j):
            sc = _sav_subclass(s)
            if sc < 5:
                sub_sums[sc] = sub_sums.get(sc, 0.0) + fj
        return [0.0 if _sav_subclass(s) == 5 else sub_sums[_sav_subclass(s)] for _, s, _ in classes]

    g_dead_j = _g_factors(dead_classes, f_dead_j)
    g_live_j = _g_factors(live_classes, f_live_j) if live_classes else []

    # 3. Canlı yakıt söndürme nemi (M_x)_2 (Tablo 6a, s. 17; s. 20)
    num_mf_dead = sum(m * w * math.exp(-138.0 / s) for w, s, m in dead_classes)
    den_dead = sum(w * math.exp(-138.0 / s) for w, s, _ in dead_classes)
    mf_dead_fine = num_mf_dead / den_dead if den_dead > 0.0 else m_1h

    if live_classes:
        den_live = sum(w * math.exp(-500.0 / s) for w, s, _ in live_classes)
        w_ratio = den_dead / den_live if den_live > 0.0 else 0.0
        mx_live = max(fuel.mx_dead, 2.9 * w_ratio * (1.0 - mf_dead_fine / fuel.mx_dead) - 0.226)
    else:
        mx_live = fuel.mx_dead

    # 4. Ölü ve canlı karakteristik değerler (Tablo 6b, s. 18)
    wn_dead = sum(g * w * (1.0 - ST_TOTAL_MINERAL_DEFAULT) for (_, _, _), (w, _, _), g in zip(dead_classes, dead_classes, g_dead_j))
    wn_live = sum(g * w * (1.0 - ST_TOTAL_MINERAL_DEFAULT) for (w, _, _), g in zip(live_classes, g_live_j)) if live_classes else 0.0

    mf_dead_char = sum(fj * m for fj, (_, _, m) in zip(f_dead_j, dead_classes))
    mf_live_char = sum(fj * m for fj, (_, _, m) in zip(f_live_j, live_classes)) if live_classes else 0.0

    # Ölü yakıt sönme sınırına ulaşırsa veya aşarsa yangın yayılmaz (RMRS-GTR-371 s. 65-66)
    extinct_dead = mf_dead_char >= fuel.mx_dead - 1e-12
    if extinct_dead:
        eta_m_dead = 0.0
        eta_m_live = 0.0
    else:
        eta_m_dead = _moisture_damping(mf_dead_char, fuel.mx_dead)
        eta_m_live = _moisture_damping(mf_live_char, mx_live) if live_classes else 0.0

    eta_s = min(1.0, 0.174 * (SE_EFF_MINERAL_DEFAULT ** -0.19))

    sigma_dead = sum(fj * s for fj, (_, s, _) in zip(f_dead_j, dead_classes))
    sigma_live = sum(fj * s for fj, (_, s, _) in zip(f_live_j, live_classes)) if live_classes else 0.0
    sigma = f_dead * sigma_dead + f_live * sigma_live

    # 5. Yakıt yatağı özellikleri (Tablo 6b, s. 18)
    rho_b = total_w0 / fuel.depth_ft
    beta = rho_b / rho_p
    beta_op = 3.348 * (sigma ** -0.8189)
    rel_beta = beta / beta_op

    # 6. Isı kaynağı ve reaksiyon şiddeti (Tablo 6c, s. 19)
    gamma_max = (sigma ** 1.5) / (495.0 + 0.0594 * (sigma ** 1.5))
    a_exp = 133.0 * (sigma ** -0.7913)
    gamma = gamma_max * (rel_beta ** a_exp) * math.exp(a_exp * (1.0 - rel_beta))

    h = fuel.heat_content
    ir_dead = gamma * wn_dead * h * eta_m_dead * eta_s
    ir_live = gamma * wn_live * h * eta_m_live * eta_s if (live_classes and not extinct_dead) else 0.0
    i_r = ir_dead + ir_live

    xi = math.exp((0.792 + 0.681 * (sigma ** 0.5)) * (beta + 0.1)) / (192.0 + 0.2595 * sigma)

    # 7. Rüzgâr ve eğim katsayıları (Tablo 6b, s. 18; s. 25-26)
    c_w = 7.47 * math.exp(-0.133 * (sigma ** 0.55))
    b_w = 0.02526 * (sigma ** 0.54)
    e_w = 0.715 * math.exp(-3.59e-4 * sigma)

    u_eff = max(0.0, midflame_wind_ftmin)
    limit_hit = False
    if wind_limit == "andrews2013" and i_r > 0.0:
        u_cap = 96.8 * (i_r ** (1.0 / 3.0))
        if u_eff > u_cap:
            u_eff = u_cap
            limit_hit = True
    elif wind_limit == "rothermel1972":
        u_cap = 0.9 * i_r
        if u_eff > u_cap:
            u_eff = u_cap
            limit_hit = True

    phi_w = c_w * (u_eff ** b_w) * (rel_beta ** -e_w) if u_eff > 0.0 else 0.0
    phi_s = 5.275 * (beta ** -0.3) * (slope_tan ** 2) if slope_tan > 0.0 else 0.0

    # 8. Isı yutağı (Tablo 6c, s. 19)
    heat_sink_dead = f_dead * sum(fj * math.exp(-138.0 / s) * (250.0 + 1116.0 * m) for fj, (_, s, m) in zip(f_dead_j, dead_classes))
    heat_sink_live = (
        f_live * sum(fj * math.exp(-138.0 / s) * (250.0 + 1116.0 * m) for fj, (_, s, m) in zip(f_live_j, live_classes))
        if live_classes
        else 0.0
    )
    heat_sink = rho_b * (heat_sink_dead + heat_sink_live)

    r0 = (i_r * xi) / heat_sink if heat_sink > 0.0 else 0.0
    if extinct_dead:
        r0 = 0.0
    ros = r0 * (1.0 + phi_w + phi_s)

    return RothermelResult(
        ros_ftmin=ros,
        ros_no_wind_no_slope_ftmin=r0,
        reaction_intensity=i_r,
        propagating_flux_ratio=xi,
        phi_w=phi_w,
        phi_s=phi_s,
        bulk_density=rho_b,
        packing_ratio=beta,
        opt_packing_ratio=beta_op,
        char_sav=sigma,
        heat_sink=heat_sink,
        wind_limit_applied=limit_hit,
    )


def spread_rate_metric(
    fuel_code: str,
    m_1h_pct: float,
    m_10h_pct: float,
    m_100h_pct: float,
    wind_20ft_kmh: float = 0.0,
    waf: float = 0.4,
    slope_deg: float = 0.0,
    m_herb_pct: float = 60.0,
    m_wood_pct: float = 90.0,
    curing_fraction: float | None = None,
    wind_limit: Literal["none", "andrews2013", "rothermel1972"] = "none",
) -> RothermelResult:
    """Metrik girdilerle Rothermel yayılım hızı hesabı.

    Önerilen kaynaklı parametre aralıkları:
    - m_herb_pct: %30 (tam kurumuş) – %120 (yeşil); varsayılan %60 (2/3 kurumuş, Scott & Burgan 2005 Tablo 4, s. 8).
    - m_wood_pct: %60 (kuru/dormant) – %150 (yeşil); varsayılan %90 (Scott & Burgan 2005 Tablo 4, s. 8).
    - waf (Wind Adjustment Factor, U_midflame / U_20ft): açık alan ot/çalı 0.4–0.6,
      korunaklı orman altı 0.1–0.3 (Andrews 2012, RMRS-GTR-266).
    """
    fuel = FUEL_MODELS[fuel_code]
    u_mid_ftmin = wind_20ft_kmh * waf * KMH_TO_FTMIN
    slope_tan = math.tan(math.radians(max(0.0, slope_deg)))
    return compute_rothermel(
        fuel=fuel,
        m_1h=m_1h_pct / 100.0,
        m_10h=m_10h_pct / 100.0,
        m_100h=m_100h_pct / 100.0,
        m_herb=m_herb_pct / 100.0,
        m_wood=m_wood_pct / 100.0,
        midflame_wind_ftmin=u_mid_ftmin,
        slope_tan=slope_tan,
        curing_fraction=curing_fraction,
        wind_limit=wind_limit,
    )
