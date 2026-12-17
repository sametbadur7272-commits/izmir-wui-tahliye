"""Minimum Travel Time (MTT) yangın yayılım çekirdeği (8 ve 16 komşuluk, Dijkstra, eliptik yayılım).

Birincil kaynaklar:
- Andrews, P. L. (2018). The Rothermel surface fire spread model and associated developments:
  A comprehensive explanation. USDA FS Gen. Tech. Rep. RMRS-GTR-371:
  * Etkin rüzgâr hızı (U_E): Bölüm 4.1 (s. 27 / PDF s. 35), Bölüm 5.4.3 Tablo 24 (s. 83 / PDF s. 91).
  * Rüzgâr + eğim vektör birleşimi: Bölüm 6.1 (s. 85-87 / PDF s. 93-95), Tablo 26 (s. 86 / PDF s. 94).
  * Ateşleme noktasından (arka odak) eliptik yönlü yayılım hızı: Bölüm 6.2 (s. 88-89 / PDF s. 96-97),
    Tablo 26 (s. 86 / PDF s. 94).
- Finney, M. A. (1998, rev. 2004). FARSITE: Fire Area Simulator—model development and evaluation.
  USDA FS Res. Pap. RMRS-RP-4:
  * Rüzgâr ve eğim vektörleme: s. 6-7 (PDF s. 8-9), Denklem [11]-[12].
  * Elips boy/en oranı (Anderson 1983 düzeltilmiş) ve eksenler: s. 7 (PDF s. 9), Denklem [13]-[17].
- Finney, M. A. (2002). Fire growth using minimum travel time methods. Canadian Journal of Forest
  Research, 32(8), 1420-1424. (Düzenli ızgara üzerinde Huygens/eliptik en kısa varış süresi - Dijkstra).

Koordinat ve açı kuralları:
- Izgara indeksleri (row, col): kuzey-yukarı raster; row güneye doğru (+row = Güney),
  col doğuya doğru (+col = Doğu) artar.
- Tüm azimut açıları Kuzey'den (0°) saat yönünde (90° = Doğu, 180° = Güney, 270° = Batı) ölçülür.
- Meteorolojik rüzgâr yönü (wind_from_deg): rüzgârın NEREDEN estiği (örn. 0° Kuzey'den Güney'e,
  270° Batı'dan Doğu'ya iter -> itme yönü (wind_from_deg + 180) % 360).
- Bakı (aspect_downslope_deg): yamaç iniş (downslope) azimutu; yamaç çıkış (upslope) yönü
  (aspect_downslope_deg + 180) % 360.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from src.rothermel import (
    FUEL_MODELS,
    FT_TO_M,
    KMH_TO_FTMIN,
    MPH_TO_FTMIN,
    FuelModel,
    compute_rothermel,
)

# 8 komşuluk (dr, dc) adımları
NEIGHBORS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)

# 16 komşuluk: 8 temel komşu + 8 "at hamlesi" (knight's move) ilkel vektörleri (R <= 2)
NEIGHBORS_16: tuple[tuple[int, int], ...] = NEIGHBORS_8 + (
    (-2, 1),
    (-1, 2),
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
)


def _octant_symmetries(base_pairs: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """(a, b) ilkel vektörlerinden 8-katlı ızgara simetrilerini üretir."""
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for a, b in base_pairs:
        for dr, dc in (
            (-b, a), (-a, b), (a, b), (b, a),
            (b, -a), (a, -b), (-a, -b), (-b, -a),
        ):
            if (dr, dc) not in seen:
                seen.add((dr, dc))
                out.append((dr, dc))
    return tuple(out)


# 32 komşuluk: R <= 3 tüm ilkel vektörler (16 + (1,3), (2,3) simetrileri -> 32 yön)
NEIGHBORS_32: tuple[tuple[int, int], ...] = NEIGHBORS_16 + _octant_symmetries(((1, 3), (2, 3)))

# 64 komşuluk: R <= 4 tüm ilkel vektörler (48) + R = 5 iç ara vektörler (2,5), (3,5) (+16 -> 64 yön)
NEIGHBORS_64: tuple[tuple[int, int], ...] = NEIGHBORS_32 + _octant_symmetries(
    ((1, 4), (3, 4), (2, 5), (3, 5))
)

NEIGHBOR_SETS: dict[int, tuple[tuple[int, int], ...]] = {
    8: NEIGHBORS_8,
    16: NEIGHBORS_16,
    32: NEIGHBORS_32,
    64: NEIGHBORS_64,
}


@dataclass(frozen=True)
class EllipticalSpreadParams:
    """Noktasal vektörel rüzgâr+eğim birleşimi ve elips yayılım parametreleri."""

    ros_0_mmin: float
    ros_head_mmin: float
    ros_back_mmin: float
    ros_flank_focus_mmin: float  # odak dikmesi (gamma = +-90°): R_H * (1 - e)
    semi_major_mmin: float  # b = (R_H + R_B) / 2
    semi_minor_mmin: float  # a = b / LB (elips merkezindeki yarı genişlik)
    theta_head_rad: float  # maksimum yayılım yönü (Kuzey=0, saat yönü, rad)
    theta_head_deg: float
    phi_w: float
    phi_s: float
    phi_eff: float
    effective_wind_ftmin: float
    effective_wind_mps: float
    effective_wind_mph: float
    lw_ratio: float  # LB = L / W >= 1.0
    eccentricity: float  # e = sqrt(LB^2 - 1) / LB in [0, 1)
    wind_limit_applied: bool


@dataclass(frozen=True)
class MttResult:
    """MTT Dijkstra varış süresi çıktısı."""

    arrival_time_min: np.ndarray  # (rows, cols), yanmayan/ulaşılamayan hücreler np.inf
    cell_size_m: float
    neighbors: int


def length_to_width_ratio(
    effective_wind_mps: float,
    model: Literal["anderson1983", "behaveplus"] = "anderson1983",
    max_lw: float = 8.0,
) -> float:
    """Etkin alev ortası rüzgâr hızından elips boy/en (LB = L/W) oranı.

    - 'anderson1983': Finney (1998, rev. 2004) RMRS-RP-4 Denklem [13], s. 7 (PDF s. 9):
      LB = 0.936 * exp(0.2566 * U) + 0.461 * exp(-0.1548 * U) - 0.397 (U: m/s), üst sınır 8.0.
    - 'behaveplus': Andrews (2018) RMRS-GTR-371 Tablo 26 (s. 86) ve Bölüm 6.2 (s. 88):
      Z = 1 + 0.25 * U_mph.
    """
    u_mps = max(0.0, effective_wind_mps)
    if model == "anderson1983":
        lb = 0.936 * math.exp(0.2566 * u_mps) + 0.461 * math.exp(-0.1548 * u_mps) - 0.397
        return min(max_lw, max(1.0, lb))
    if model == "behaveplus":
        u_mph = (u_mps / FT_TO_M) * 60.0 / MPH_TO_FTMIN
        return min(max_lw, max(1.0, 1.0 + 0.25 * u_mph))
    raise ValueError(f"Bilinmeyen elips modeli: {model}")


def ellipse_eccentricity(lw_ratio: float) -> float:
    """Elips dışmerkezliği e = sqrt(LB^2 - 1) / LB (RMRS-GTR-371 Tablo 26, s. 86; s. 88)."""
    if lw_ratio <= 1.0:
        return 0.0
    return math.sqrt(lw_ratio * lw_ratio - 1.0) / lw_ratio


def directional_ros(
    ros_head: float,
    theta_head_rad: float,
    eccentricity: float,
    ray_azimuth_rad: float,
) -> float:
    """Ateşleme noktasından (arka odak) ray_azimuth_rad yönündeki yayılım hızı.

    R(gamma) = R_H * (1 - e) / (1 - e * cos(gamma)), gamma = ray_azimuth_rad - theta_head_rad
    Kaynak: RMRS-GTR-371 Tablo 26 (s. 86 / PDF s. 94) ve Bölüm 6.2 (s. 88 / PDF s. 96).
    """
    if ros_head <= 0.0:
        return 0.0
    if eccentricity <= 0.0:
        return ros_head
    gamma = ray_azimuth_rad - theta_head_rad
    return ros_head * (1.0 - eccentricity) / (1.0 - eccentricity * math.cos(gamma))


def compute_elliptical_spread(
    fuel: FuelModel | str,
    m_1h: float,
    m_10h: float,
    m_100h: float,
    m_herb: float = 0.60,
    m_wood: float = 0.90,
    midflame_wind_kmh: float = 0.0,
    wind_from_deg: float = 0.0,
    slope_tan: float = 0.0,
    aspect_downslope_deg: float = 180.0,
    lw_model: Literal["anderson1983", "behaveplus"] = "anderson1983",
    apply_wind_limit: bool = False,
) -> EllipticalSpreadParams:
    """Rothermel + rüzgâr/eğim vektör toplamı + elips parametrelerini hesaplar.

    Kaynaklar:
    - Rüzgâr + eğim vektör birleşimi: RMRS-GTR-371 Bölüm 6.1, Tablo 26 (s. 85-87 / PDF s. 93-95);
      RMRS-RP-4 s. 6-7 (PDF s. 8-9), Denklem [11]-[12].
    - Etkin rüzgâr hızı U_E: phi_E = C * U_E^B * (beta / beta_op)^(-E) denkleminin tersi:
      U_E = [phi_E * (beta / beta_op)^E / C]^(1 / B) (RMRS-GTR-371 s. 27, Tablo 24 s. 83;
      not: RMRS-GTR-371 s. 27/86'daki '^-B' baskı hatasıdır, cebirsel tersi '^(1/B)'dir).
    - Elips eksenleri: RMRS-RP-4 Denklem [13]-[17] (s. 7 / PDF s. 9) ve RMRS-GTR-371 s. 88-89.
    """
    fm = FUEL_MODELS[fuel] if isinstance(fuel, str) else fuel
    u_ftmin = midflame_wind_kmh * KMH_TO_FTMIN

    # R_0, phi_w (yalnız rüzgâr) ve phi_s (yalnız eğim) için Rothermel hesabı
    base = compute_rothermel(
        fuel=fm,
        m_1h=m_1h,
        m_10h=m_10h,
        m_100h=m_100h,
        m_herb=m_herb,
        m_wood=m_wood,
        midflame_wind_ftmin=u_ftmin,
        slope_tan=slope_tan,
        wind_limit="none",
    )
    if base.ros_no_wind_no_slope_ftmin <= 0.0:
        return EllipticalSpreadParams(
            ros_0_mmin=0.0,
            ros_head_mmin=0.0,
            ros_back_mmin=0.0,
            ros_flank_focus_mmin=0.0,
            semi_major_mmin=0.0,
            semi_minor_mmin=0.0,
            theta_head_rad=0.0,
            theta_head_deg=0.0,
            phi_w=0.0,
            phi_s=0.0,
            phi_eff=0.0,
            effective_wind_ftmin=0.0,
            effective_wind_mps=0.0,
            effective_wind_mph=0.0,
            lw_ratio=1.0,
            eccentricity=0.0,
            wind_limit_applied=False,
        )

    r0_ftmin = base.ros_no_wind_no_slope_ftmin
    phi_w = base.phi_w
    phi_s = base.phi_s

    # Rüzgâr itme yönü (nereden -> nereye) ve yamaç çıkış (upslope) birim vektörleri
    wind_to_rad = math.radians((wind_from_deg + 180.0) % 360.0)
    upslope_rad = math.radians((aspect_downslope_deg + 180.0) % 360.0)

    # Doğu (x) ve Kuzey (y) bileşenleri (RMRS-GTR-371 s. 85-86: D_S + D_W vektör toplamı)
    phi_ex = phi_s * math.sin(upslope_rad) + phi_w * math.sin(wind_to_rad)
    phi_ey = phi_s * math.cos(upslope_rad) + phi_w * math.cos(wind_to_rad)
    phi_eff = math.hypot(phi_ex, phi_ey)

    theta_head_rad = math.atan2(phi_ex, phi_ey) % (2.0 * math.pi) if phi_eff > 0.0 else 0.0

    # Rothermel rüzgâr katsayılarından etkin rüzgâr hızı U_E (ft/min)
    sigma = base.char_sav
    rel_beta = base.packing_ratio / base.opt_packing_ratio
    c_coef = 7.47 * math.exp(-0.133 * (sigma**0.55))
    b_coef = 0.02526 * (sigma**0.54)
    e_coef = 0.715 * math.exp(-3.59e-4 * sigma)

    if phi_eff > 0.0 and c_coef > 0.0 and rel_beta > 0.0:
        u_eff_ftmin = ((phi_eff * (rel_beta**e_coef)) / c_coef) ** (1.0 / b_coef)
    else:
        u_eff_ftmin = 0.0

    wind_limit_hit = False
    if apply_wind_limit and base.reaction_intensity > 0.0:
        u_max = 0.9 * base.reaction_intensity
        if u_eff_ftmin > u_max:
            u_eff_ftmin = u_max
            phi_eff = c_coef * (u_eff_ftmin**b_coef) * (rel_beta ** (-e_coef))
            wind_limit_hit = True

    rh_ftmin = r0_ftmin * (1.0 + phi_eff)
    r0_mmin = r0_ftmin * FT_TO_M
    rh_mmin = rh_ftmin * FT_TO_M

    u_eff_mps = u_eff_ftmin * FT_TO_M / 60.0
    u_eff_mph = u_eff_ftmin / MPH_TO_FTMIN

    lw = length_to_width_ratio(u_eff_mps, model=lw_model)
    ecc = ellipse_eccentricity(lw)

    rb_mmin = rh_mmin * (1.0 - ecc) / (1.0 + ecc)
    r_flank_focus = rh_mmin * (1.0 - ecc)
    semi_major = 0.5 * (rh_mmin + rb_mmin)
    semi_minor = semi_major / lw

    return EllipticalSpreadParams(
        ros_0_mmin=r0_mmin,
        ros_head_mmin=rh_mmin,
        ros_back_mmin=rb_mmin,
        ros_flank_focus_mmin=r_flank_focus,
        semi_major_mmin=semi_major,
        semi_minor_mmin=semi_minor,
        theta_head_rad=theta_head_rad,
        theta_head_deg=math.degrees(theta_head_rad),
        phi_w=phi_w,
        phi_s=phi_s,
        phi_eff=phi_eff,
        effective_wind_ftmin=u_eff_ftmin,
        effective_wind_mps=u_eff_mps,
        effective_wind_mph=u_eff_mph,
        lw_ratio=lw,
        eccentricity=ecc,
        wind_limit_applied=wind_limit_hit,
    )


def _step_azimuth_and_dist(dr: int, dc: int, cell_size_m: float) -> tuple[float, float]:
    """(dr, dc) ızgara adımı için azimut (Kuzey'den saat yönünde, rad) ve mesafe (m)."""
    dx_east = float(dc) * cell_size_m
    dy_north = float(-dr) * cell_size_m
    az = math.atan2(dx_east, dy_north) % (2.0 * math.pi)
    dist = math.hypot(dx_east, dy_north)
    return az, dist


def _segment_cells_and_corners(
    dr: int,
    dc: int,
) -> tuple[list[tuple[int, int, float]], list[tuple[tuple[int, int], tuple[int, int]]]]:
    """(0,0) -> (dr,dc) doğru parçasının geçtiği tüm hücreleri (ağırlıklarıyla) ve köşe çiftlerini döndürür.

    Her hücre (r, c) merkezi etrafında [r-0.5, r+0.5] x [c-0.5, c+0.5] birim karesidir.
    Ağırlıkların toplamı 1.0'dır. Doğru bir ızgara köşesinden (aynı anda satır ve sütun sınırından)
    geçerse, o köşeye komşu iki yan hücre çifti çapraz 1-piksel duvar kontrolü için döndürülür.
    """
    abs_dr, abs_dc = abs(dr), abs(dc)
    t_row = [(k + 0.5) / abs_dr for k in range(abs_dr)]
    t_col = [(m + 0.5) / abs_dc for m in range(abs_dc)]

    raw_ts = sorted([0.0, 1.0] + t_row + t_col)
    ts: list[float] = [raw_ts[0]]
    for t in raw_ts[1:]:
        if t - ts[-1] > 1e-12:
            ts.append(t)

    cells: list[tuple[int, int, float]] = []
    for i in range(len(ts) - 1):
        w = ts[i + 1] - ts[i]
        t_mid = 0.5 * (ts[i] + ts[i + 1])
        r_cell = int(math.floor(t_mid * dr + 0.5))
        c_cell = int(math.floor(t_mid * dc + 0.5))
        cells.append((r_cell, c_cell, w))

    corners: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for i in range(len(cells) - 1):
        r1, c1, _ = cells[i]
        r2, c2, _ = cells[i + 1]
        if r1 != r2 and c1 != c2:
            # Köşeden geçiş: (r1, c2) ve (r2, c1) yan hücreleri
            corners.append(((r1, c2), (r2, c1)))

    return cells, corners


def _build_directed_edges(
    ros_head: np.ndarray,
    theta_head: np.ndarray,
    ecc: np.ndarray,
    cell_size_m: float,
    neighbors: Literal[8, 16, 32, 64],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Izgara üzerindeki yönlü kenarları ve tam çizgi integrali seyahat sürelerini (dk) üretir."""
    rows, cols = ros_head.shape
    offsets = NEIGHBOR_SETS[neighbors]
    burnable = ros_head > 0.0
    node_ids = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)

    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []

    for dr, dc in offsets:
        az, dist_m = _step_azimuth_and_dist(dr, dc, cell_size_m)

        # Kaynak dilimi [r_start:r_end, c_start:c_end]
        r_start = max(0, -dr)
        r_end = rows - max(0, dr)
        c_start = max(0, -dc)
        c_end = cols - max(0, dc)
        if r_end <= r_start or c_end <= c_start:
            continue

        cells, corners = _segment_cells_and_corners(dr, dc)

        def _sl(off_r: int, off_c: int) -> tuple[slice, slice]:
            return (slice(r_start + off_r, r_end + off_r), slice(c_start + off_c, c_end + off_c))

        valid = np.ones((r_end - r_start, c_end - c_start), dtype=bool)
        for off_r, off_c, _ in cells:
            valid &= burnable[_sl(off_r, off_c)]
        for (p1r, p1c), (p2r, p2c) in corners:
            valid &= burnable[_sl(p1r, p1c)] | burnable[_sl(p2r, p2c)]

        if not np.any(valid):
            continue

        # Tüm geçilen hücrelerde yönlü hız integrali: dt = dist_m * sum(w_k / R_k(az))
        inv_r_sum = np.zeros(int(np.count_nonzero(valid)), dtype=np.float64)
        for off_r, off_c, w_k in cells:
            sl = _sl(off_r, off_c)
            e_s = ecc[sl][valid]
            rh_s = ros_head[sl][valid]
            th_s = theta_head[sl][valid]
            r_k = rh_s * (1.0 - e_s) / (1.0 - e_s * np.cos(az - th_s))
            inv_r_sum += w_k / r_k

        dt = dist_m * inv_r_sum
        src_parts.append(node_ids[_sl(0, 0)][valid])
        dst_parts.append(node_ids[_sl(dr, dc)][valid])
        w_parts.append(dt)

    if not src_parts:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.concatenate(src_parts),
        np.concatenate(dst_parts),
        np.concatenate(w_parts),
    )


def run_mtt(
    ros_head_mmin: np.ndarray | float,
    theta_head_rad: np.ndarray | float,
    eccentricity: np.ndarray | float,
    cell_size_m: float,
    ignitions: Sequence[tuple[int, int]],
    grid_shape: tuple[int, int] | None = None,
    neighbors: Literal[8, 16, 32, 64] = 16,
    solver: Literal["scipy", "heapq"] = "scipy",
) -> MttResult:
    """Minimum Travel Time (Dijkstra en kısa varış süresi) koşusu.

    Parametreler:
    - ros_head_mmin: (rows, cols) veya skaler baş yangın hızı (m/dk). <=0 yanmaz bariyerdir.
    - theta_head_rad: (rows, cols) veya skaler maksimum yayılım yönü (Kuzey'den saat yönü, rad).
    - eccentricity: (rows, cols) veya skaler elips dışmerkezliği [0, 1).
    - cell_size_m: piksel boyutu (m, >0).
    - ignitions: [(row, col), ...] başlangıç ateşleme pikselleri.
    - neighbors: 8, 16, 32 veya 64 komşuluk.
    - solver: 'scipy' (CSR C-Dijkstra) veya 'heapq' (saf Python ikili yığın Dijkstra).
    """
    if cell_size_m <= 0.0:
        raise ValueError(f"cell_size_m pozitif olmalıdır: {cell_size_m}")
    if neighbors not in NEIGHBOR_SETS:
        raise ValueError(f"neighbors 8, 16, 32 veya 64 olmalıdır: {neighbors}")

    if isinstance(ros_head_mmin, np.ndarray):
        shape = ros_head_mmin.shape
        rh = np.asarray(ros_head_mmin, dtype=np.float64)
    else:
        if grid_shape is None:
            raise ValueError("Skaler girdi kullanıldığında grid_shape (rows, cols) verilmelidir.")
        shape = grid_shape
        rh = np.full(shape, float(ros_head_mmin), dtype=np.float64)

    th = np.broadcast_to(np.asarray(theta_head_rad, dtype=np.float64), shape).copy()
    ec = np.broadcast_to(np.asarray(eccentricity, dtype=np.float64), shape).copy()

    rows, cols = shape
    n_nodes = rows * cols

    valid_ign: list[int] = []
    for r, c in ignitions:
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(f"Ateşleme pikseli ızgara dışında: ({r}, {c}) vs {shape}")
        if rh[r, c] > 0.0:
            valid_ign.append(r * cols + c)

    if not valid_ign:
        return MttResult(
            arrival_time_min=np.full(shape, np.inf, dtype=np.float64),
            cell_size_m=cell_size_m,
            neighbors=neighbors,
        )

    src_idx, dst_idx, weights = _build_directed_edges(rh, th, ec, cell_size_m, neighbors)
    graph = csr_matrix((weights, (src_idx, dst_idx)), shape=(n_nodes, n_nodes))

    if solver == "scipy":
        dist_1d = dijkstra(
            csgraph=graph,
            directed=True,
            indices=valid_ign,
            min_only=True,
        )
    elif solver == "heapq":
        indptr = graph.indptr
        indices = graph.indices
        data = graph.data
        dist_1d = np.full(n_nodes, np.inf, dtype=np.float64)
        heap: list[tuple[float, int]] = []
        for u0 in valid_ign:
            if dist_1d[u0] > 0.0:
                dist_1d[u0] = 0.0
                heapq.heappush(heap, (0.0, int(u0)))
        while heap:
            d_u, u = heapq.heappop(heap)
            if d_u > dist_1d[u]:
                continue
            for edge_pos in range(indptr[u], indptr[u + 1]):
                v = int(indices[edge_pos])
                nd = d_u + float(data[edge_pos])
                if nd < dist_1d[v]:
                    dist_1d[v] = nd
                    heapq.heappush(heap, (nd, v))
    else:
        raise ValueError(f"Bilinmeyen solver: {solver}")

    return MttResult(
        arrival_time_min=dist_1d.reshape(shape),
        cell_size_m=cell_size_m,
        neighbors=neighbors,
    )
