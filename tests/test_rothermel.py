"""Rothermel yüzey yangını yayılım modeli birim ve yayınlı referans testleri."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rothermel import (
    FUEL_MODELS,
    MPH_TO_FTMIN,
    TON_AC_TO_LB_FT2,
    FuelModel,
    compute_rothermel,
    spread_rate_metric,
)


def test_fuel_model_parameters_gtr153() -> None:
    """RMRS-GTR-153 Tablo 7 (s. 18) parametre doğrulaması."""
    assert FUEL_MODELS["GR1"].w0_herb_tac == 0.30
    assert FUEL_MODELS["GR2"].depth_ft == 1.0
    assert FUEL_MODELS["SH5"].w0_1h_tac == 3.60 and FUEL_MODELS["SH5"].depth_ft == 6.0
    assert FUEL_MODELS["SH7"].w0_10h_tac == 5.30 and FUEL_MODELS["SH7"].w0_100h_tac == 2.20
    assert FUEL_MODELS["TU5"].sav_1h == 1500.0 and FUEL_MODELS["TU5"].mx_dead == 0.25
    assert FUEL_MODELS["TL8"].w0_1h_tac == 5.80 and FUEL_MODELS["TL8"].mx_dead == 0.35


def test_behaveplus6_gr2_dynamic_fig10_fig11() -> None:
    """RMRS-GTR-371 Şekil 10 (s. 47) ve Şekil 11 (s. 48) BehavePlus6 referans değerleri.
    GR2, ölü nem %5, U_mid=6 mi/h, eğim %0:
    - Şekil 10 (dinamik aktarım): M_herb=90% -> 24.1 ft/min; M_herb=100% -> 6.5 ft/min (tol ±0.5)
    - Şekil 11 (curing=50% sabit): M_herb=90% -> 31.3 ft/min; M_herb=100% -> 29.1 ft/min (tol ±0.5)
    """
    u6 = 6.0 * MPH_TO_FTMIN
    r90 = compute_rothermel(FUEL_MODELS["GR2"], 0.05, 0.05, 0.05, m_herb=0.90, midflame_wind_ftmin=u6)
    r100 = compute_rothermel(FUEL_MODELS["GR2"], 0.05, 0.05, 0.05, m_herb=1.00, midflame_wind_ftmin=u6)
    assert abs(r90.ros_ftmin - 24.1) <= 0.5, f"GR2 dyn 90%: {r90.ros_ftmin}"
    assert abs(r100.ros_ftmin - 6.5) <= 0.5, f"GR2 dyn 100%: {r100.ros_ftmin}"

    r90_c50 = compute_rothermel(FUEL_MODELS["GR2"], 0.05, 0.05, 0.05, m_herb=0.90, midflame_wind_ftmin=u6, curing_fraction=0.50)
    r100_c50 = compute_rothermel(FUEL_MODELS["GR2"], 0.05, 0.05, 0.05, m_herb=1.00, midflame_wind_ftmin=u6, curing_fraction=0.50)
    assert abs(r90_c50.ros_ftmin - 31.3) <= 0.5, f"GR2 c50 90%: {r90_c50.ros_ftmin}"
    assert abs(r100_c50.ros_ftmin - 29.1) <= 0.5, f"GR2 c50 100%: {r100_c50.ros_ftmin}"


def test_wind_and_slope_factors_table22_table23() -> None:
    """RMRS-GTR-371 Tablo 22 (s. 79) ve Tablo 23 (s. 81) BehavePlus6 rüzgâr/eğim katsayıları."""
    # Tablo 22: 6 mi/h ve 12 mi/h rüzgâr katsayısı (GR2 için curing=100% -> char SAV=1820)
    for code, exp6, exp12 in [("TU5", 11.1, 25.1), ("TL8", 9.2, 25.0), ("GR2", 31.1, 85.2)]:
        m_herb = 0.30 if code == "GR2" else 0.90
        r6 = compute_rothermel(FUEL_MODELS[code], 0.06, 0.07, 0.08, m_herb=m_herb, midflame_wind_ftmin=6.0 * MPH_TO_FTMIN)
        r12 = compute_rothermel(FUEL_MODELS[code], 0.06, 0.07, 0.08, m_herb=m_herb, midflame_wind_ftmin=12.0 * MPH_TO_FTMIN)
        assert abs(r6.phi_w - exp6) <= 0.3, f"{code} phi_w(6): {r6.phi_w} vs {exp6}"
        assert abs(r12.phi_w - exp12) <= 0.5, f"{code} phi_w(12): {r12.phi_w} vs {exp12}"

    # Tablo 23: %20, %50, %100 eğim katsayısı
    for code, s20, s50, s100 in [("GR2", 1.5, 9.1, 36.5), ("TU5", 0.7, 4.3, 17.0), ("TL8", 0.6, 3.5, 13.9)]:
        for tan_s, exp in [(0.20, s20), (0.50, s50), (1.00, s100)]:
            res = compute_rothermel(FUEL_MODELS[code], 0.06, 0.07, 0.08, m_herb=0.30, slope_tan=tan_s)
            assert abs(res.phi_s - exp) <= 0.2, f"{code} phi_s({tan_s}): {res.phi_s} vs {exp}"


def test_table17_fuel_load_partition() -> None:
    """RMRS-GTR-371 Tablo 17 (s. 59): 2 ton/ac yük dağılımı (SAV1=2500, d=1, mx=0.20, mf=0.05, U=5 mi/h)."""
    u5 = 5.0 * MPH_TO_FTMIN
    cases = [(2.0, 0.0, 81.6), (1.0, 1.0, 40.2), (0.1, 1.9, 32.0)]
    for w1, w10, exp_ros in cases:
        fm = FuelModel("TST", 999, w1, w10, 0.0, 0.0, 0.0, False, 2500.0, 9999.0, 9999.0, 1.0, 0.20, 8000.0)
        res = compute_rothermel(fm, 0.05, 0.05, 0.05, midflame_wind_ftmin=u5)
        assert abs(res.ros_ftmin - exp_ros) <= 0.4, f"Table17 ({w1},{w10}): {res.ros_ftmin} vs {exp_ros}"


def test_behavioral_monotonicity_and_extinction() -> None:
    """Davranış testleri: rüzgâr/eğim arttıkça artar, nem arttıkça azalır, M_x'te sıfır, metrik dönüşüm."""
    for code in ["GR1", "GR2", "SH5", "SH7", "TU5", "TL8"]:
        base = spread_rate_metric(code, 6.0, 7.0, 8.0, wind_20ft_kmh=10.0, waf=0.4, slope_deg=0.0)
        hi_wind = spread_rate_metric(code, 6.0, 7.0, 8.0, wind_20ft_kmh=25.0, waf=0.4, slope_deg=0.0)
        hi_slope = spread_rate_metric(code, 6.0, 7.0, 8.0, wind_20ft_kmh=10.0, waf=0.4, slope_deg=25.0)
        hi_moist = spread_rate_metric(code, 12.0, 13.0, 14.0, wind_20ft_kmh=10.0, waf=0.4, slope_deg=0.0)
        mx_pct = FUEL_MODELS[code].mx_dead * 100.0
        extinct = spread_rate_metric(code, mx_pct, mx_pct, mx_pct, wind_20ft_kmh=20.0, waf=0.4, slope_deg=15.0)

        assert hi_wind.ros_mmin > base.ros_mmin > 0.0
        assert hi_slope.ros_mmin > base.ros_mmin
        assert hi_moist.ros_mmin < base.ros_mmin
        assert extinct.ros_mmin == 0.0
        assert math.isclose(base.ros_kmh, base.ros_mmin * 0.06, rel_tol=1e-9)
        assert math.isclose(TON_AC_TO_LB_FT2, 2000.0 / 43560.0, rel_tol=1e-12)


if __name__ == "__main__":
    test_fuel_model_parameters_gtr153()
    test_behaveplus6_gr2_dynamic_fig10_fig11()
    test_wind_and_slope_factors_table22_table23()
    test_table17_fuel_load_partition()
    test_behavioral_monotonicity_and_extinction()
    print("ALL ROTHERMEL TESTS PASSED")
