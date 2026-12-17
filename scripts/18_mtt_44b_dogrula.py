"""4.4b: MTT 16/32/64 komşuluk yön hatası, 1-piksel duvar ve 500x500 süre/bellek doğrulaması."""

from __future__ import annotations

import csv
import math
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.mtt import ellipse_eccentricity, length_to_width_ratio, run_mtt

OUT_CSV = ROOT / "outputs" / "tables" / "mtt_4_4b_yon_hatasi.csv"


def run_wall_tests() -> None:
    """1 piksel düz (yatay/dikey) ve çapraz duvar testleri (16, 32, 64)."""
    n = 41
    for nbr in (16, 32, 64):
        # 1) 1 piksel düz yatay duvar (r = 20)
        rh = np.full((n, n), 10.0, dtype=np.float64)
        rh[20, :] = 0.0
        t_arr = run_mtt(rh, 0.0, 0.7, 10.0, [(25, 20)], neighbors=nbr, solver="scipy").arrival_time_min
        assert np.all(np.isinf(t_arr[:21, :])), f"Düz duvar aşıldı: nbr={nbr}"
        assert np.all(np.isfinite(t_arr[21:, :]))

        # 2) 1 piksel çapraz duvar (r == c, tüm köşegen boyunca)
        rh_diag = np.full((n, n), 10.0, dtype=np.float64)
        for i in range(n):
            rh_diag[i, i] = 0.0
        # Ateşleme köşegenin alt-sol tarafında (30, 10); üst-sağ taraf (r <= c) yanmamalı
        t_diag = run_mtt(rh_diag, math.radians(45.0), 0.7, 10.0, [(30, 10)], neighbors=nbr, solver="scipy").arrival_time_min
        rr, cc = np.indices((n, n))
        assert np.all(np.isinf(t_diag[rr <= cc])), f"Çapraz duvar aşıldı: nbr={nbr}"
        assert np.all(np.isfinite(t_diag[rr > cc]))
    print("WALL_TESTS_OK (16, 32, 64: duz ve capraz 1-piksel duvar asilmadi)")


def run_directional_sweep() -> dict[tuple[float, int], dict[str, float]]:
    """201x201 homojen ızgara, U_E=[1.34, 2.0, 3.24, 4.9], baş yönü 0-45° (5° adım), 16/32/64."""
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    n = 201
    c0 = 100
    dx = 10.0
    ros_head = 10.0  # m/dk (bağıl hata R_H ölçeğinden bağımsızdır)

    yy, xx = np.indices((n, n))
    dx_m = (xx - c0) * dx
    dy_m = (c0 - yy) * dx
    dist_cells = np.hypot(xx - c0, c0 - yy)
    dist_m = dist_cells * dx
    az_grid = np.arctan2(dx_m, dy_m) % (2.0 * math.pi)

    # Merkeze en az 60 hücre, sınırdan güvenli uzaklıkta (<= 90 hücre)
    far_mask = (dist_cells >= 60.0) & (dist_cells <= 90.0)

    u_list = [1.34, 2.0, 3.24, 4.9]
    angles_deg = list(range(0, 46, 5))
    nbr_list = [16, 32, 64]

    summary: dict[tuple[float, int], dict[str, float]] = {}

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "u_e_mps", "lb_ratio", "eccentricity", "neighbors", "head_deg",
            "head_max_rel_err_pct", "all_max_rel_err_pct", "all_mean_rel_err_pct",
        ])
        f.flush()

        for u_e in u_list:
            lb = length_to_width_ratio(u_e, model="anderson1983")
            ecc = ellipse_eccentricity(lb)
            for nbr in nbr_list:
                best_head_max = 0.0
                best_all_max = 0.0
                for deg in angles_deg:
                    th_rad = math.radians(deg)
                    res = run_mtt(
                        ros_head, th_rad, ecc, dx, [(c0, c0)],
                        grid_shape=(n, n), neighbors=nbr, solver="scipy",
                    )
                    t_mtt = res.arrival_time_min

                    # Analitik elips varış süresi: t_ana = d / (R_H * (1-e) / (1 - e*cos(az - th)))
                    gamma = az_grid[far_mask] - th_rad
                    r_ana = ros_head * (1.0 - ecc) / (1.0 - ecc * np.cos(gamma))
                    t_ana = dist_m[far_mask] / r_ana
                    rel_err = np.abs(t_mtt[far_mask] - t_ana) / t_ana

                    # Baş yönü konisi (|gamma| <= 2.5°) içindeki uzak hücreler
                    ang_diff = np.abs((gamma + math.pi) % (2.0 * math.pi) - math.pi)
                    head_cone = ang_diff <= math.radians(2.5)
                    head_max = float(rel_err[head_cone].max()) * 100.0
                    all_max = float(rel_err.max()) * 100.0
                    all_mean = float(rel_err.mean()) * 100.0

                    best_head_max = max(best_head_max, head_max)
                    best_all_max = max(best_all_max, all_max)

                    writer.writerow([
                        f"{u_e:.2f}", f"{lb:.4f}", f"{ecc:.4f}", nbr, deg,
                        f"{head_max:.3f}", f"{all_max:.3f}", f"{all_mean:.3f}",
                    ])
                    f.flush()

                summary[(u_e, nbr)] = {
                    "lb": lb,
                    "ecc": ecc,
                    "head_max_pct": best_head_max,
                    "all_max_pct": best_all_max,
                }
    return summary


def run_bench_500() -> list[tuple[int, float, float]]:
    """500x500 ızgarada her komşuluk (16, 32, 64) için 1 kez süre ve tepe bellek (scipy)."""
    rng = np.random.default_rng(2025)
    rh = rng.uniform(2.0, 15.0, size=(500, 500))
    th = np.full((500, 500), math.radians(135.0), dtype=np.float64)
    ec = np.full((500, 500), 0.75, dtype=np.float64)

    rows: list[tuple[int, float, float]] = []
    for nbr in (16, 32, 64):
        tracemalloc.start()
        t0 = time.perf_counter()
        _ = run_mtt(rh, th, ec, 30.0, [(250, 250)], neighbors=nbr, solver="scipy")
        dt = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append((nbr, dt, peak_bytes / (1024.0 * 1024.0)))
    return rows


if __name__ == "__main__":
    run_wall_tests()
    summary = run_directional_sweep()
    print("SUMMARY (u_e, nbr -> lb, ecc, head_max_pct, all_max_pct):")
    for (u_e, nbr), vals in summary.items():
        print(
            f"  U_E={u_e:.2f} nbr={nbr:2d} | LB={vals['lb']:.3f} e={vals['ecc']:.4f} "
            f"| head_max={vals['head_max_pct']:.2f}% | all_max={vals['all_max_pct']:.2f}%"
        )
    bench = run_bench_500()
    print("BENCH_500x500 (nbr, sec, peak_MB):")
    for nbr, dt, mb in bench:
        print(f"  nbr={nbr:2d}: {dt:.3f} s, peak={mb:.1f} MB")
