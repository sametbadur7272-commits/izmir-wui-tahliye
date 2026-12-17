"""Aşama 4.7 birim testleri: hane bazlı WASET, WRSET ve config parametreleri."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "m26", ROOT / "scripts" / "26_waset_wrset_hane.py"
)
m26 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(m26)


def test_config_parameters() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["evacuation"]["t_uyari_min"] == [0, 15, 30, 60]
    assert cfg["evacuation"]["t_prep_min"] == [0, 15, 30]


def test_household_waset_ignores_unrelated_segments() -> None:
    # Kenar 0: başka bir yol (5 dk'da kesiliyor), Kenar 1 ve 2: hanenin kendi yolu (45 dk ve 80 dk)
    edge_varis = np.array([5.0, 80.0, 45.0, np.nan], dtype=np.float64)
    waset_h1 = m26.compute_household_waset(np.array([1, 2], dtype=np.int32), edge_varis)
    assert abs(waset_h1 - 45.0) < 1e-9

    # Yalnızca NaN (ufuk üstü) segmentlerden oluşan yol -> NaN
    waset_cens = m26.compute_household_waset(np.array([3], dtype=np.int32), edge_varis)
    assert math.isnan(waset_cens)

    # Boş yol -> NaN
    waset_empty = m26.compute_household_waset(np.empty(0, dtype=np.int32), edge_varis)
    assert math.isnan(waset_empty)


def test_household_wrset_and_margin() -> None:
    wrset = m26.compute_household_wrset(t_uyari_min=30.0, t_prep_min=15.0, t_seyahat_min=6.5)
    assert abs(wrset - 51.5) < 1e-9
    # WASET=45.0 < WRSET=51.5 -> marj < 0 (sağlanmayan hane)
    assert (45.0 - wrset) < 0.0
    # WASET=60.0 >= WRSET=51.5 -> marj >= 0 (sağlanan hane)
    assert (60.0 - wrset) >= 0.0


if __name__ == "__main__":
    test_config_parameters()
    test_household_waset_ignores_unrelated_segments()
    test_household_wrset_and_margin()
    print("ALL WASET/WRSET TESTS PASSED")
