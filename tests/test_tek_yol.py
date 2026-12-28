"""Tek yol kontrolünün ağ mantığı: köprünün arkasındaki parça ana ağa girmemeli."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("geopandas")
s = importlib.util.spec_from_file_location("tek_yol", Path(__file__).resolve().parent.parent / "scripts" / "59_yildizlar_tek_yol_kontrolu.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


def test_koprunun_arkasi_disarida():
    kare = [("a", "b", 1.0), ("b", "c", 1.0), ("c", "d", 1.0), ("a", "d", 1.0)]
    assert m.ana_ag(kare + [("d", "x", 1.0), ("x", "y", 1.0)]) == {"a", "b", "c", "d"}


def test_ikinci_yol_eklenince_iceride():
    kare = [("a", "b", 1.0), ("b", "c", 1.0), ("c", "d", 1.0), ("a", "d", 1.0)]
    assert "x" in m.ana_ag(kare + [("d", "x", 1.0), ("a", "x", 1.0)])
    assert "x" in m.ana_ag(kare + [("d", "x", 1.0), ("d", "x", 2.0)])
