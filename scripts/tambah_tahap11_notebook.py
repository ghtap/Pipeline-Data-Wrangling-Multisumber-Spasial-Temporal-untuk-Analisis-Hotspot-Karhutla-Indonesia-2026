"""
tambah_tahap11_notebook.py — menambahkan bagian "Tahap 11: Level Risiko & Peta" ke notebook TANPA menghapus hasil/isian lama.
Tutup tab notebook dulu. Cadangan: Data_Wrangling_Karhutla_2026.bak11.ipynb
    python scripts/tambah_tahap11_notebook.py
"""
import shutil
from pathlib import Path

import nbformat

NB = Path(__file__).resolve().parents[1] / "notebooks" / "Data_Wrangling_Karhutla_2026.ipynb"
nb = nbformat.read(NB, as_version=4)
if any("Tahap 11" in c.source for c in nb.cells if c.cell_type == "markdown"):
    raise SystemExit("Tahap 11 sudah ada di notebook.")
shutil.copy2(NB, NB.with_suffix(".bak11.ipynb"))

md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
new = [
    md("""## Tahap 11 — Level Risiko (rendah / sedang / tinggi) & Peta Prakiraan Hotspot
Peluang prediksi LightGBM diubah menjadi tiga level. **Tinggi** = peluang ≥ ambang F1-terbaik di data validasi; **sedang** = peluang ≥ ambang
yang masih menangkap ≥ 90% kejadian di validasi; **rendah** = sisanya. Level diuji pada data September: laju hotspot sebenarnya per level harus naik.
Tanggal 24–30 September berstatus *prakiraan* (fitur ada, kunci jawaban 7 hari ke depan belum ada).
Peta interaktif (geser tanggal, arahkan kursor): buka `outputs/peta_risiko_interaktif.html` di browser."""),
    code("""
from pipeline import s11_risk_map
r11 = s11_risk_map.run(qc)          # membaca data/interim/10_prediksi.parquet yang dibuat Tahap 10
print("Ambang:", r11.get("thresholds"))
display(pd.read_csv(C.P.tables / "tingkat_risiko_uji.csv"))
display(pd.read_csv(C.P.tables / "daftar_risiko_tertinggi_prakiraan.csv").head(10))
"""),
    code("""show("risiko_laju_per_level.png"); show("peta_risiko_uji_prediksi_vs_kenyataan.png"); show("peta_risiko_prakiraan_terakhir.png")"""),
    md("""**Interpretasi level risiko:** *ISI — apakah laju hotspot sebenarnya naik dari rendah ke sedang ke tinggi, berapa % kejadian tertangkap oleh level tinggi,
bagaimana sebaran level pada peta, dan keterbatasannya (peluang bukan kepastian, pergeseran prevalensi, hotspot ≠ kebakaran terkonfirmasi).*"""),
]
i = next((k for k, c in enumerate(nb.cells) if c.cell_type == "code" and "qc.save()" in c.source), len(nb.cells))   # sebelum sel penyimpanan QC
nb.cells[i:i] = new
nbformat.write(nb, NB)
print("Tahap 11 ditambahkan sebelum 'Penutup'. Jalankan sel Tahap 10 lalu sel Tahap 11 (atau Run All).")
