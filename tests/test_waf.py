"""WAF (RMRS-GTR-266) ve 10 m -> alev ortası rüzgâr zinciri birim testleri."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rothermel import FUEL_MODELS, FT_TO_M, KMH_TO_FTMIN, compute_rothermel, spread_rate_metric
from src.waf import (
    LIVE_MOISTURE_PRESETS_PCT,
    U10_TO_U20_DIVISOR,
    compute_waf,
    compute_waf_metric,
    crown_fill_portion,
    sheltered_waf,
    u10_to_midflame,
    unsheltered_waf,
)


def test_unsheltered_published_values_gtr266() -> None:
    """RMRS-GTR-266 Şekil 18 (s. 19) ve Tablo 4 (s. 15) açık WAF değerleri."""
    cases = [
        (0.4, 0.31),  # GR1
        (1.0, 0.36),  # GR2, TU5
        (6.0, 0.55),  # SH5, SH7 (0.547 -> 0.55)
        (0.3, 0.29),  # TL8
        (1.5, 0.39),  # GS2 (Tablo 4)
    ]
    for depth_ft, exp_waf in cases:
        got = unsheltered_waf(depth_ft)
        assert abs(got - exp_waf) <= 0.005, f"H={depth_ft}: {got:.4f} vs {exp_waf}"


def test_sheltered_published_values_gtr266() -> None:
    """RMRS-GTR-266 Şekil 5 (s. 7), Şekil 20 (s. 21) ve Tablo 11 (s. 33) korunaklı WAF."""
    # Şekil 20: FM2 (H=1.0 ft), CH=50 ft, CC=0.40, CR=0.1..0.9
    fig20_cases = [
        (0.1, False, 0.36),
        (0.3, False, 0.36),
        (0.5, True, 0.17),
        (0.7, True, 0.15),
        (0.9, True, 0.13),
    ]
    for cr, exp_shelt, exp_waf in fig20_cases:
        res = compute_waf(fuel_depth_ft=1.0, canopy_cover=0.40, crown_ratio=cr, canopy_height_ft=50.0)
        assert res.is_sheltered is exp_shelt, f"CR={cr}: {res.is_sheltered}"
        assert abs(res.waf - exp_waf) <= 0.006, f"Fig20 CR={cr}: {res.waf:.4f} vs {exp_waf}"

    # Şekil 5: CH=50 ft, CR=0.7, CC=20/40/80%
    for cc, exp_shelt, exp_waf in [(0.20, False, 0.36), (0.40, True, 0.15), (0.80, True, 0.10)]:
        res = compute_waf(fuel_depth_ft=1.0, canopy_cover=cc, crown_ratio=0.70, canopy_height_ft=50.0)
        assert res.is_sheltered is exp_shelt
        assert abs(res.waf - exp_waf) <= 0.006, f"Fig5 CC={cc}: {res.waf:.4f} vs {exp_waf}"


def test_metric_input_equivalence() -> None:
    """Metre girdisi ile ft girdisinin birebir eşdeğerliği."""
    depth_ft = 1.0
    ch_ft = 30.0
    res_ft = compute_waf(depth_ft, canopy_cover=0.60, crown_ratio=0.55, canopy_height_ft=ch_ft)
    res_m = compute_waf_metric(depth_ft * FT_TO_M, canopy_cover=0.60, crown_ratio=0.55, canopy_height_m=ch_ft * FT_TO_M)
    assert math.isclose(res_ft.waf, res_m.waf, rel_tol=1e-12)
    assert res_ft.is_sheltered == res_m.is_sheltered


def test_sheltered_threshold_f_gt_005() -> None:
    """CC 0.4-0.8, CR 0.4-0.7 aralığında her zaman f > 0.05 (korunaklı)."""
    for cc in (0.4, 0.6, 0.8):
        for cr in (0.4, 0.55, 0.7):
            f_val = crown_fill_portion(cc, cr)
            assert f_val > 0.05, f"cc={cc}, cr={cr} -> f={f_val}"


def test_wind_chain_no_double_087_scaling() -> None:
    """U10/1.15 -> U20 ve sonra WAF tek sefer uygulanmalı; 0.87 iki kez çarpılmamalı."""
    u10_kmh = 23.0
    res = u10_to_midflame(
        wind_10m_kmh=u10_kmh,
        fuel_depth_ft=FUEL_MODELS["GR2"].depth_ft,
    )
    assert math.isclose(res.wind_20ft_kmh, u10_kmh / U10_TO_U20_DIVISOR, rel_tol=1e-12)
    assert math.isclose(res.midflame_wind_kmh, (u10_kmh / 1.15) * res.waf, rel_tol=1e-12)

    # spread_rate_metric U20 alır; U_mid = U20 * WAF ile compute_rothermel aynı ROS'u vermelidir.
    ros_via_chain = spread_rate_metric(
        "GR2", 6.0, 7.0, 8.0, m_herb_pct=30.0, wind_20ft_kmh=res.wind_20ft_kmh, waf=res.waf
    )
    ros_direct_mid = compute_rothermel(
        FUEL_MODELS["GR2"], 0.06, 0.07, 0.08, m_herb=0.30, midflame_wind_ftmin=res.midflame_wind_kmh * KMH_TO_FTMIN
    )
    assert math.isclose(ros_via_chain.ros_ftmin, ros_direct_mid.ros_ftmin, rel_tol=1e-12)

    # Eğer 0.87 iki kez uygulansaydı hız düşerdi:
    ros_double_087 = spread_rate_metric(
        "GR2", 6.0, 7.0, 8.0, m_herb_pct=30.0, wind_20ft_kmh=res.wind_20ft_kmh / 1.15, waf=res.waf
    )
    assert ros_via_chain.ros_ftmin > ros_double_087.ros_ftmin


def test_live_moisture_presets() -> None:
    """Canlı nem VARSAYIM senaryoları."""
    assert LIVE_MOISTURE_PRESETS_PCT["kuru"] == {"m_herb_pct": 30.0, "m_wood_pct": 60.0}
    assert LIVE_MOISTURE_PRESETS_PCT["tipik"] == {"m_herb_pct": 60.0, "m_wood_pct": 90.0}


if __name__ == "__main__":
    test_unsheltered_published_values_gtr266()
    test_sheltered_published_values_gtr266()
    test_metric_input_equivalence()
    test_sheltered_threshold_f_gt_005()
    test_wind_chain_no_double_087_scaling()
    test_live_moisture_presets()
    print("ALL WAF TESTS PASSED")
