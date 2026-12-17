"""Aşama 2 tüm betiklerini sırayla çalıştıran ana orkestratör."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = [
    "01_calisma_alani.py",
    "01b_wui_ek_analiz.py",
    "02_yol_agi.py",
    "02b_yol_agi_ek.py",
    "02c_yakakoy_inceleme.py",
    "03_bina_nufus.py",
    "04_arazi_yakit.py",
    "04b_ek_analizler.py",
]


def main() -> None:
    py = sys.executable
    for name in SCRIPTS:
        path = ROOT / "scripts" / name
        print(f"\n=== ÇALIŞTIRILIYOR: {name} ===")
        res = subprocess.run([py, str(path)], cwd=str(ROOT), check=False)
        if res.returncode != 0:
            raise SystemExit(f"HATA: {name} çıkış kodu {res.returncode}")
    print("\nTüm Aşama 2 betikleri başarıyla tamamlandı.")


if __name__ == "__main__":
    main()
