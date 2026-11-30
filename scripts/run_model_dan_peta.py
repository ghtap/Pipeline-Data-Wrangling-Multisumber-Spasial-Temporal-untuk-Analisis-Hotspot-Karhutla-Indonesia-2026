"""
Jalankan ulang HANYA Tahap 10 (klasifikasi) + Tahap 11 (level risiko & peta), memakai fitur yang sudah tersimpan
(data/interim/07_features.parquet) — tidak perlu mengulang seluruh pipeline (±8 menit -> beberapa menit).

    python scripts/run_model_dan_peta.py            # data asli
    python scripts/run_model_dan_peta.py --demo     # data demo
Hasil: outputs/peta_risiko_interaktif.html, outputs/figures/peta_risiko_*.png, outputs/tables/tingkat_risiko_uji.csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from pipeline import config as C  # noqa: E402
from pipeline.utils import QC  # noqa: E402
from pipeline import s10_classification, s11_risk_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    C.set_mode("demo" if a.demo else "real")
    f = C.P.interim / "07_features.parquet"
    if not f.exists():
        sys.exit(f"{f} belum ada. Jalankan dulu: python scripts/run_pipeline.py" + (" --demo" if a.demo else ""))
    df = pd.read_parquet(f)
    feats = json.loads((C.P.qc / "selected_features.json").read_text(encoding="utf-8"))["selected_features"]
    qc = QC()
    old = C.P.qc / "qc_report.json"
    if old.exists():                                   # pertahankan catatan tahap 1-9
        qc.data["stages"].update(json.loads(old.read_text(encoding="utf-8")).get("stages", {}))
    s10_classification.run(df, feats, qc)
    s11_risk_map.run(qc)
    qc.save()
    print("\nSelesai. Buka:", C.P.out / "peta_risiko_interaktif.html")


if __name__ == "__main__":
    main()
