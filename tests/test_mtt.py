"""MTT çekirdeği (src/mtt.py) sentetik doğrulama ve birim testleri.

ÖNCEDEN TANIMLANAN TOLERANSLAR (4.4a madde 3 gereği test koşusundan önce sabitlenmiştir):
- TOL_TABLE24_MPH = 0.15 mi/h (RMRS-GTR-371 Tablo 24 s. 83 yuvarlanmış referans tablosu)
- TOL_ISO_8_MAX_REL = 0.090 (%9.0; 8-yön teorik sekizgen sınırı 1/cos(22.5°)-1 = %8.24)
- TOL_ISO_16_MAX_REL = 0.032 (%3.2; 16-yön teorik sınırı 1/cos(13.28°)-1 = %2.75)
- TOL_ELLIPSE_CARDINAL_REL = 1e-9 (eksen üzerindeki baş/yan-odak/geri ızgara noktalarında tam uyum)
- TOL_ELLIPSE_16_MAX_REL = 0.120 (%12.0; U_mid=2 m/s, LB≈1.51 elipsinde 0-360° 15° taraması)
- TOL_ELLIPSE_16_MEAN_REL = 0.040 (%4.0; 16-yön 15° taraması ortalama bağıl hata)
- TOL_SCALE_HOMOG_REL = 1e-10 (homojen alanda piksel boyutu ölçek değişmezliği)
- TOL_SCALE_HETEROG_REL = 0.030 (%3.0; iki bölgeli heterojen alanda 20 m vs 10 m tutarlılığı)
- TOL_SOLVER_ABS = 1e-11 (scipy CSR Dijkstra ile saf Python heapq Dijkstra eşdeğerliği)
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.mtt import (
    compute_elliptical_spread,
    directional_ros,
    run_mtt,
)

TOL_TABLE24_MPH = 0.15
TOL_ISO_8_MAX_REL = 0.090
TOL_ISO_16_MAX_REL = 0.032
TOL_ELLIPSE_CARDINAL_REL = 1e-9
TOL_ELLIPSE_16_MAX_REL = 0.120
TOL_ELLIPSE_16_MEAN_REL = 0.040
TOL_SCALE_HOMOG_REL = 1e-10
TOL_SCALE_HETEROG_REL = 0.030
TOL_SOLVER_ABS = 1e-11


def test_effective_wind_and_vector_combination_gtr371() -> None:
    """RMRS-GTR-371 Tablo 24 (s. 83) etkin rüzgâr hızı ve Bölüm 6.1 vektör toplamı."""
    # Tablo 24: rüzgâr=0 iken %20, %50, %100 eğim için etkin rüzgâr hızı (mi/h)
    cases = [
        ("GR2", 0.30, [(0.20, 0.7), (0.50, 2.6), (1.00, 6.7)]),
        ("TU5", 0.60, [(0.20, 0.6), (0.50, 2.6), (1.00, 8.6)]),
        ("TL8", 0.60, [(0.20, 0.8), (0.50, 3.0), (1.00, 8.0)]),
    ]
    for code, mh, slope_list in cases:
        for st, exp_mph in slope_list:
            p = compute_elliptical_spread(code, 0.06, 0.07, 0.08, m_herb=mh, slope_tan=st)
            assert abs(p.effective_wind_mph - exp_mph) <= TOL_TABLE24_MPH, (
                f"{code} slope={st}: {p.effective_wind_mph:.3f} vs {exp_mph}"
            )

    # Yamaç yukarı rüzgârda (aspect=180 -> upslope=0°, wind_from=180° -> wind_to=0°) skaler toplamla aynı olmalı
    aligned = compute_elliptical_spread(
        "TU5", 0.06, 0.07, 0.08, midflame_wind_kmh=10.0, wind_from_deg=180.0,
        slope_tan=0.40, aspect_downslope_deg=180.0,
    )
    assert math.isclose(aligned.phi_eff, aligned.phi_w + aligned.phi_s, rel_tol=1e-12)
    assert math.isclose(aligned.theta_head_deg, 0.0, abs_tol=1e-12)

    # Yamaca dik rüzgârda (upslope=0° Kuzey, wind_from=270° Batı -> wind_to=90° Doğu): Pisagor
    cross = compute_elliptical_spread(
        "TU5", 0.06, 0.07, 0.08, midflame_wind_kmh=10.0, wind_from_deg=270.0,
        slope_tan=0.40, aspect_downslope_deg=180.0,
    )
    assert math.isclose(cross.phi_eff, math.hypot(cross.phi_w, cross.phi_s), rel_tol=1e-12)
    assert 0.0 < cross.theta_head_deg < 90.0


def test_a_isotropic_circle_8_vs_16() -> dict[str, float]:
    """(a) Rüzgârsız düz, homojen: izokron daire; 8 ve 16 komşuluk yön hatası."""
    n = 121
    c0 = 60
    dx = 10.0
    ros = 5.0  # m/dk

    res8 = run_mtt(ros, 0.0, 0.0, dx, [(c0, c0)], grid_shape=(n, n), neighbors=8)
    res16 = run_mtt(ros, 0.0, 0.0, dx, [(c0, c0)], grid_shape=(n, n), neighbors=16)

    yy, xx = np.ogrid[:n, :n]
    dist_m = np.hypot((xx - c0) * dx, (c0 - yy) * dx)
    ring = (dist_m >= 400.0) & (dist_m <= 500.0)
    t_exact = dist_m[ring] / ros

    err8 = np.abs(res8.arrival_time_min[ring] - t_exact) / t_exact
    err16 = np.abs(res16.arrival_time_min[ring] - t_exact) / t_exact

    max8, mean8 = float(err8.max()), float(err8.mean())
    max16, mean16 = float(err16.max()), float(err16.mean())

    assert max8 <= TOL_ISO_8_MAX_REL, f"Iso 8 max rel err: {max8:.4f}"
    assert max16 <= TOL_ISO_16_MAX_REL, f"Iso 16 max rel err: {max16:.4f}"
    assert max16 < 0.4 * max8
    assert mean16 < 0.4 * mean8
    return {"iso_max8": max8, "iso_mean8": mean8, "iso_max16": max16, "iso_mean16": mean16}


def test_b_wind_ellipse_head_flank_back_and_15deg_sweep() -> tuple[dict[str, float], list[tuple[int, float, float, float, float]]]:
    """(b) Rüzgârlı düz, homojen: baş, yan, geri hız ve 0-360° 15°'de bir yön hatası."""
    n = 161
    c0 = 80
    dx = 10.0
    # Güney rüzgârı (180°) -> Kuzey'e (0°) yayılım; U_mid = 7.2 km/sa (2.0 m/s)
    p = compute_elliptical_spread(
        "GR2", 0.06, 0.07, 0.08, m_herb=0.30,
        midflame_wind_kmh=7.2, wind_from_deg=180.0, slope_tan=0.0,
    )

    res8 = run_mtt(p.ros_head_mmin, p.theta_head_rad, p.eccentricity, dx, [(c0, c0)], grid_shape=(n, n), neighbors=8)
    res16 = run_mtt(p.ros_head_mmin, p.theta_head_rad, p.eccentricity, dx, [(c0, c0)], grid_shape=(n, n), neighbors=16)

    # Baş (Kuzey, gamma=0°), Yan-odak (Doğu/Batı, gamma=90°/270°), Geri (Güney, gamma=180°): 50 piksel = 500 m
    k = 50
    dist_card = k * dx
    sim_head = dist_card / res16.arrival_time_min[c0 - k, c0]
    sim_flank_e = dist_card / res16.arrival_time_min[c0, c0 + k]
    sim_flank_w = dist_card / res16.arrival_time_min[c0, c0 - k]
    sim_back = dist_card / res16.arrival_time_min[c0 + k, c0]

    assert abs(sim_head - p.ros_head_mmin) / p.ros_head_mmin <= TOL_ELLIPSE_CARDINAL_REL
    assert abs(sim_flank_e - p.ros_flank_focus_mmin) / p.ros_flank_focus_mmin <= TOL_ELLIPSE_CARDINAL_REL
    assert abs(sim_flank_w - p.ros_flank_focus_mmin) / p.ros_flank_focus_mmin <= TOL_ELLIPSE_CARDINAL_REL
    assert abs(sim_back - p.ros_back_mmin) / p.ros_back_mmin <= TOL_ELLIPSE_CARDINAL_REL

    # Elips merkez yarı-genişliği (semi_minor = a = b / LB) kontrolü (T = 25 dk izokronu)
    t_iso = 25.0
    burned_cols = np.where(res16.arrival_time_min <= t_iso)[1]
    half_width_m = 0.5 * (burned_cols.max() - burned_cols.min()) * dx
    assert abs(half_width_m - p.semi_minor_mmin * t_iso) <= 1.5 * dx

    # 0°..345° (ve 360°) 15° adımla hata ölçümü (r ≈ 500 m)
    sweep_rows: list[tuple[int, float, float, float, float]] = []
    errs8: list[float] = []
    errs16: list[float] = []
    for deg in range(0, 361, 15):
        rad = math.radians(deg % 360)
        r_idx = c0 - int(round(50.0 * math.cos(rad)))
        c_idx = c0 + int(round(50.0 * math.sin(rad)))
        dx_m = (c_idx - c0) * dx
        dy_m = (c0 - r_idx) * dx
        d_true = math.hypot(dx_m, dy_m)
        az_true = math.atan2(dx_m, dy_m) % (2.0 * math.pi)
        r_ana = directional_ros(p.ros_head_mmin, p.theta_head_rad, p.eccentricity, az_true)
        t_ana = d_true / r_ana
        t8 = float(res8.arrival_time_min[r_idx, c_idx])
        t16 = float(res16.arrival_time_min[r_idx, c_idx])
        e8 = abs(t8 - t_ana) / t_ana
        e16 = abs(t16 - t_ana) / t_ana
        sweep_rows.append((deg, r_ana, d_true / t16, e8, e16))
        if deg < 360:
            errs8.append(e8)
            errs16.append(e16)

    max8, mean8 = max(errs8), sum(errs8) / len(errs8)
    max16, mean16 = max(errs16), sum(errs16) / len(errs16)

    assert max16 <= TOL_ELLIPSE_16_MAX_REL, f"Ellipse 16 max rel err: {max16:.4f}"
    assert mean16 <= TOL_ELLIPSE_16_MEAN_REL, f"Ellipse 16 mean rel err: {mean16:.4f}"
    assert max16 < 0.5 * max8

    summary = {
        "lw": p.lw_ratio,
        "ecc": p.eccentricity,
        "ros_head": p.ros_head_mmin,
        "ros_flank_focus": p.ros_flank_focus_mmin,
        "semi_minor": p.semi_minor_mmin,
        "ros_back": p.ros_back_mmin,
        "ell_max8": max8,
        "ell_mean8": mean8,
        "ell_max16": max16,
        "ell_mean16": mean16,
    }
    return summary, sweep_rows


def test_c_unburnable_barrier_impassable() -> None:
    """(c) Yanmaz bariyer (1 piksel duvar ve kapalı kutu) 8 ve 16 komşulukta aşılamaz."""
    for nbr in (8, 16):
        # 1) Boydan boya yatay 1 piksel yanmaz duvar (r = 20)
        rh = np.full((41, 41), 8.0, dtype=np.float64)
        rh[20, :] = 0.0
        res = run_mtt(rh, 0.0, 0.5, 10.0, [(25, 20)], neighbors=nbr)
        assert np.all(np.isinf(res.arrival_time_min[:21, :])), f"Barrier leaked on nbr={nbr}"
        assert np.all(np.isfinite(res.arrival_time_min[21:, :]))

        # 2) Kapalı yanmaz çerçeve + çapraz köşe testi
        rh_box = np.full((41, 41), 8.0, dtype=np.float64)
        rh_box[12, 12:29] = 0.0
        rh_box[28, 12:29] = 0.0
        rh_box[12:29, 12] = 0.0
        rh_box[12:29, 28] = 0.0
        res_box = run_mtt(rh_box, 0.0, 0.5, 10.0, [(20, 20)], neighbors=nbr)
        inside = np.zeros((41, 41), dtype=bool)
        inside[13:28, 13:28] = True
        assert np.all(np.isfinite(res_box.arrival_time_min[inside]))
        assert np.all(np.isinf(res_box.arrival_time_min[~inside])), f"Box barrier leaked on nbr={nbr}"


def test_d_meteorological_wind_from_direction() -> None:
    """(d) Rüzgâr yönü 'nereden estiği' -> yangın tam karşı yöne (itme yönüne) hızlı yayılır."""
    n = 51
    c0 = 25
    k = 15
    dx = 10.0

    # Kuzey rüzgârı (0°'dan) -> Güney'e (+row, 180°) yayılır
    p_n = compute_elliptical_spread("GR2", 0.06, 0.07, 0.08, m_herb=0.30, midflame_wind_kmh=10.0, wind_from_deg=0.0)
    assert math.isclose(p_n.theta_head_deg, 180.0, abs_tol=1e-9)
    t_n = run_mtt(p_n.ros_head_mmin, p_n.theta_head_rad, p_n.eccentricity, dx, [(c0, c0)], grid_shape=(n, n)).arrival_time_min
    assert t_n[c0 + k, c0] < t_n[c0 - k, c0]

    # Doğu rüzgârı (90°'dan) -> Batı'ya (-col, 270°) yayılır
    p_e = compute_elliptical_spread("GR2", 0.06, 0.07, 0.08, m_herb=0.30, midflame_wind_kmh=10.0, wind_from_deg=90.0)
    assert math.isclose(p_e.theta_head_deg, 270.0, abs_tol=1e-9)
    t_e = run_mtt(p_e.ros_head_mmin, p_e.theta_head_rad, p_e.eccentricity, dx, [(c0, c0)], grid_shape=(n, n)).arrival_time_min
    assert t_e[c0, c0 - k] < t_e[c0, c0 + k]

    # Karayel / Kuzeybatı rüzgârı (315°'den) -> Güneydoğu'ya (+row, +col, 135°) yayılır
    p_nw = compute_elliptical_spread("GR2", 0.06, 0.07, 0.08, m_herb=0.30, midflame_wind_kmh=10.0, wind_from_deg=315.0)
    assert math.isclose(p_nw.theta_head_deg, 135.0, abs_tol=1e-9)
    t_nw = run_mtt(p_nw.ros_head_mmin, p_nw.theta_head_rad, p_nw.eccentricity, dx, [(c0, c0)], grid_shape=(n, n)).arrival_time_min
    assert t_nw[c0 + k, c0 + k] < t_nw[c0 - k, c0 - k]


def test_e_pixel_size_consistency_and_solvers() -> dict[str, float]:
    """(e) Piksel boyutu değiştiğinde (25 m vs 10 m; 20 m vs 10 m) fiziksel varış süresi tutarlılığı."""
    p = compute_elliptical_spread("TU5", 0.06, 0.07, 0.08, midflame_wind_kmh=8.0, wind_from_deg=225.0)

    # 1) Homojen alan: (+500 m Doğu, +750 m Kuzey) noktasında 25 m vs 10 m ızgara
    t_25 = run_mtt(p.ros_head_mmin, p.theta_head_rad, p.eccentricity, 25.0, [(40, 40)], grid_shape=(81, 81)).arrival_time_min
    t_10 = run_mtt(p.ros_head_mmin, p.theta_head_rad, p.eccentricity, 10.0, [(100, 100)], grid_shape=(201, 201)).arrival_time_min
    val_25 = float(t_25[40 - 30, 40 + 20])
    val_10 = float(t_10[100 - 75, 100 + 50])
    homog_rel = abs(val_25 - val_10) / val_10
    assert homog_rel <= TOL_SCALE_HOMOG_REL, f"Homog scale diff: {homog_rel}"

    # 2) İki bölgeli heterojen alan: batı yarı hızlı (10 m/dk), doğu yarı yavaş (4 m/dk, sınır +200 m Doğu)
    rh20 = np.broadcast_to(np.where((np.arange(101)[None, :] - 50) * 20.0 < 200.0, 10.0, 4.0), (101, 101)).copy()
    rh10 = np.broadcast_to(np.where((np.arange(201)[None, :] - 100) * 10.0 < 200.0, 10.0, 4.0), (201, 201)).copy()
    t_het20 = run_mtt(rh20, math.radians(90.0), 0.6, 20.0, [(50, 50)], neighbors=16).arrival_time_min
    t_het10 = run_mtt(rh10, math.radians(90.0), 0.6, 10.0, [(100, 100)], neighbors=16).arrival_time_min
    # Hedef nokta: (+600 m Doğu, +280 m Kuzey)
    v_het20 = float(t_het20[50 - 14, 50 + 30])
    v_het10 = float(t_het10[100 - 28, 100 + 60])
    heterog_rel = abs(v_het20 - v_het10) / v_het10
    assert heterog_rel <= TOL_SCALE_HETEROG_REL, f"Heterog scale diff: {heterog_rel:.4f}"

    # 3) scipy vs heapq Dijkstra eşdeğerliği (51x51 heterojen ızgara)
    rng = np.random.default_rng(42)
    rh_rnd = rng.uniform(1.0, 12.0, size=(51, 51))
    rh_rnd[20, 10:40] = 0.0
    th_rnd = rng.uniform(0.0, 2.0 * math.pi, size=(51, 51))
    ec_rnd = rng.uniform(0.0, 0.8, size=(51, 51))
    r_sp = run_mtt(rh_rnd, th_rnd, ec_rnd, 15.0, [(25, 25)], neighbors=16, solver="scipy").arrival_time_min
    r_hq = run_mtt(rh_rnd, th_rnd, ec_rnd, 15.0, [(25, 25)], neighbors=16, solver="heapq").arrival_time_min
    fin = np.isfinite(r_sp)
    assert np.array_equal(fin, np.isfinite(r_hq))
    max_solver_diff = float(np.max(np.abs(r_sp[fin] - r_hq[fin])))
    assert max_solver_diff <= TOL_SOLVER_ABS

    return {"homog_rel": homog_rel, "heterog_rel": heterog_rel, "solver_diff": max_solver_diff}


def benchmark_500x500() -> dict[str, float]:
    """500x500 sentetik ızgarada 8 ve 16 komşuluk çalışma süresi ölçümü."""
    rng = np.random.default_rng(2025)
    rh = rng.uniform(2.0, 15.0, size=(500, 500))
    rh[200, 50:450] = 0.0  # kısmi yanmaz bariyer
    th = np.full((500, 500), math.radians(135.0), dtype=np.float64)
    ec = np.full((500, 500), 0.75, dtype=np.float64)

    t0 = time.perf_counter()
    res8 = run_mtt(rh, th, ec, 30.0, [(250, 250)], neighbors=8, solver="scipy")
    dt8_sp = time.perf_counter() - t0

    t0 = time.perf_counter()
    res16 = run_mtt(rh, th, ec, 30.0, [(250, 250)], neighbors=16, solver="scipy")
    dt16_sp = time.perf_counter() - t0

    t0 = time.perf_counter()
    res16_hq = run_mtt(rh, th, ec, 30.0, [(250, 250)], neighbors=16, solver="heapq")
    dt16_hq = time.perf_counter() - t0

    fin = np.isfinite(res16.arrival_time_min)
    assert np.max(np.abs(res16.arrival_time_min[fin] - res16_hq.arrival_time_min[fin])) <= TOL_SOLVER_ABS
    assert np.all(np.isfinite(res8.arrival_time_min[250, 250]))

    return {"t_500_nbr8_scipy_s": dt8_sp, "t_500_nbr16_scipy_s": dt16_sp, "t_500_nbr16_heapq_s": dt16_hq}


if __name__ == "__main__":
    test_effective_wind_and_vector_combination_gtr371()
    iso_stats = test_a_isotropic_circle_8_vs_16()
    ell_stats, sweep = test_b_wind_ellipse_head_flank_back_and_15deg_sweep()
    test_c_unburnable_barrier_impassable()
    test_d_meteorological_wind_from_direction()
    scale_stats = test_e_pixel_size_consistency_and_solvers()
    bench_stats = benchmark_500x500()

    print("ISO:", {k: round(v, 5) for k, v in iso_stats.items()})
    print("ELL:", {k: round(v, 5) for k, v in ell_stats.items()})
    print("SWEEP_15DEG (deg, R_ana, R_sim16, err8_pct, err16_pct):")
    for deg, r_ana, r_sim, e8, e16 in sweep:
        print(f"  {deg:3d},{r_ana:.4f},{r_sim:.4f},{e8*100:.2f},{e16*100:.2f}")
    print("SCALE:", scale_stats)
    print("BENCH_500x500:", {k: round(v, 4) for k, v in bench_stats.items()})
    print("ALL MTT TESTS PASSED")
