"""Aşama 4.1b hazırlık: ERA5-Land yaz (2010-2025, Haz-Ağu) aylık indirme betiği.
CDS cost limit nedeniyle istekler yıl x ay (48 parça) olarak gönderilir.
"""

from __future__ import annotations

import calendar
import time
import zipfile
from pathlib import Path
import cdsapi

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "raw" / "era5"

YEARS = [str(y) for y in range(2010, 2026)]
MONTHS = ["06", "07", "08"]

# [North, West, South, East] = çalışma alanları + 3 km tampon + 0.1 derece pay
AREA_N_W_S_E = [38.67, 27.01, 38.17, 27.49]
MAX_ATTEMPTS = 3


def _ensure_netcdf(target: Path) -> None:
    """CDS yanıtı zip olarak geldiyse içindeki .nc dosyasını çıkarır."""
    if zipfile.is_zipfile(target):
        tmp_zip = target.with_suffix(".zip")
        if tmp_zip.exists():
            tmp_zip.unlink()
        target.rename(tmp_zip)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            nc_names = [n for n in zf.namelist() if n.endswith(".nc")]
            if not nc_names:
                raise RuntimeError(f"Zip içinde .nc bulunamadı: {tmp_zip.name}")
            zf.extract(nc_names[0], target.parent)
            extracted = target.parent / nc_names[0]
            if target.exists():
                target.unlink()
            extracted.rename(target)
        tmp_zip.unlink()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(quiet=True)

    tasks = [(y, m) for y in YEARS for m in MONTHS]
    total = len(tasks)
    failed: list[tuple[str, str]] = []

    for idx, (year, month) in enumerate(tasks, start=1):
        target = OUT_DIR / f"era5_land_izmir_{year}_{month}.nc"
        if target.exists() and target.stat().st_size > 0 and not zipfile.is_zipfile(target):
            print(f"[{idx}/{total}] Mevcut, atlanıyor: {target.name} ({target.stat().st_size} B)", flush=True)
            continue

        n_days = calendar.monthrange(int(year), int(month))[1]
        request = {
            "variable": [
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "2m_temperature",
                "2m_dewpoint_temperature",
            ],
            "year": [year],
            "month": [month],
            "day": [f"{d:02d}" for d in range(1, n_days + 1)],
            "time": [f"{h:02d}:00" for h in range(24)],
            "area": AREA_N_W_S_E,
            "data_format": "netcdf",
            "download_format": "unarchived",
        }

        success = False
        last_err = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                tmp_target = target.with_suffix(".part")
                if tmp_target.exists():
                    tmp_target.unlink()
                client.retrieve("reanalysis-era5-land", request, str(tmp_target))
                if target.exists():
                    target.unlink()
                tmp_target.rename(target)
                _ensure_netcdf(target)
                size = target.stat().st_size
                print(f"[{idx}/{total}] İndirildi: {target.name} ({size} B)", flush=True)
                success = True
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                print(f"[{idx}/{total}] Hata (deneme {attempt}/{MAX_ATTEMPTS}) {target.name}: {last_err}", flush=True)
                if attempt < MAX_ATTEMPTS:
                    time.sleep(5)

        if not success:
            failed.append((target.name, last_err))

    print("\n--- İNDİRME ÖZETİ ---", flush=True)
    print(f"Başarılı: {total - len(failed)}/{total}", flush=True)
    print(f"Başarısız: {len(failed)}", flush=True)
    for name, err in failed:
        print(f"  BAŞARISIZ: {name} -> {err}", flush=True)


if __name__ == "__main__":
    main()
