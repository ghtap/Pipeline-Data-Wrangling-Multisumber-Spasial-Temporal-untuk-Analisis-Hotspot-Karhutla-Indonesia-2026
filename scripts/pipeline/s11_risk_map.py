"""
TAHAP 11 — Level Risiko (rendah / sedang / tinggi) & Peta Prakiraan Hotspot

Mengubah peluang prediksi LightGBM (Tahap 10) menjadi tiga level yang mudah dibaca, lalu menampilkannya di peta.
Aturan level (ditetapkan dari data VALIDASI, bukan dari data uji):
  tinggi : peluang >= ambang F1-terbaik di validasi            (ambang peringatan model)
  sedang : peluang >= ambang yang masih menangkap >= 90% kejadian di validasi, tapi di bawah 'tinggi'
  rendah : sisanya
Levelnya DIUJI pada data September: laju hotspot sebenarnya per level harus naik (rendah < sedang < tinggi).
Catatan: level = peluang menurut model, bukan kepastian kebakaran; hotspot = deteksi satelit.
Tanggal 24-30 September berstatus PRAKIRAAN (fitur ada, kunci jawaban 7 hari ke depan belum ada).
"""
from __future__ import annotations
import json

import numpy as np
import pandas as pd

from . import config as C
from .utils import QC, log, save_fig, save_json

LEVELS = ["rendah", "sedang", "tinggi"]
COLORS = {"rendah": "#5fb878", "sedang": "#f2c230", "tinggi": "#d9432f"}
MIN_RECALL_LOW = 0.90


def derive_thresholds(val: pd.DataFrame) -> dict:
    from sklearn.metrics import precision_recall_curve
    y, p = val["y"].astype(int).to_numpy(), val["prob"].to_numpy()
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    high = float(th[int(np.nanargmax(f1))])
    ok = rc[:-1] >= MIN_RECALL_LOW
    low = float(th[ok][-1]) if ok.any() else high / 2
    if low >= high:
        low = high / 2
    return {"tinggi_min": high, "sedang_min": low, "dasar": "ambang F1 terbaik & recall>=90% pada data validasi"}


def assign_level(prob: np.ndarray, thr: dict) -> np.ndarray:
    """0 = rendah, 1 = sedang, 2 = tinggi"""
    return np.select([prob >= thr["tinggi_min"], prob >= thr["sedang_min"]], [2, 1], default=0).astype("int8")


def level_report(test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, name in enumerate(LEVELS):
        s = test[test["level"] == k]
        rows.append({"level": name, "n_sel_hari": len(s), "persen_dari_total": round(100 * len(s) / max(len(test), 1), 2),
                     "laju_hotspot_aktual_persen": round(100 * float(s["y"].mean()), 2) if len(s) else np.nan,
                     "kejadian_positif": int(s["y"].sum())})
    tab = pd.DataFrame(rows)
    tot = max(float(test["y"].sum()), 1.0)
    tab["persen_kejadian_tertangkap"] = (100 * tab["kejadian_positif"] / tot).round(2)
    return tab



# ---------------------------------------------------------------- bentuk pulau & batas provinsi (geoBoundaries)
def load_outlines():
    """Baca batas wilayah dari data/raw_sample/boundary (geoBoundaries ADM1), sederhanakan, dan kembalikan
    (polygons, labels). polygons = [(is_target, [x0,y0,x1,y1,...]), ...]; labels = [(nama, lon, lat)].
    Bila file/geopandas tidak ada -> (None, None) dan peta tetap jalan tanpa garis pantai."""
    import io
    import zipfile
    try:
        import geopandas as gpd
    except ImportError:
        log.warning("geopandas belum terpasang -> peta tanpa bentuk pulau")
        return None, None
    files = sorted(C.P.boundary_dir.rglob("*.zip")) + sorted(C.P.boundary_dir.rglob("*.geojson"))
    if not files:
        log.warning("Tidak ada file batas wilayah di %s -> peta tanpa bentuk pulau", C.P.boundary_dir)
        return None, None
    f = files[0]
    try:
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z:
                gj = [n for n in z.namelist() if n.lower().endswith(".geojson") and "adm1" in n.lower()]
                gj.sort(key=lambda n: "simplified" not in n.lower())          # utamakan versi sederhana (lebih kecil)
                gdf = gpd.read_file(io.BytesIO(z.read(gj[0])))
        else:
            gdf = gpd.read_file(f)
        name_col = next((c for c in ("shapeName", "NAME_1", "province", "provinsi", "name") if c in gdf.columns), None)
        gdf = gdf.cx[95:120, -9.5:7.5].copy()                                  # sekitar Sumatera-Kalimantan-Jawa
        gdf["geometry"] = gdf.geometry.simplify(0.02, preserve_topology=True)
        canon = gdf[name_col].astype(str).str.strip().str.lower().map(C.PROVINCE_SYNONYMS) if name_col else None
        polys, labels = [], []
        for i, row in gdf.iterrows():
            tgt = bool(canon is not None and canon.loc[i] in C.PROVINCES)
            geoms = list(row.geometry.geoms) if row.geometry.geom_type == "MultiPolygon" else [row.geometry]
            for g in geoms:
                if g.is_empty or g.geom_type != "Polygon" or g.area < 0.0005:
                    continue
                polys.append((int(tgt), np.round(np.asarray(g.exterior.coords), 3).ravel().tolist()))
            if tgt:
                pt = row.geometry.representative_point()
                labels.append((canon.loc[i], round(float(pt.x), 3), round(float(pt.y), 3)))
        log.info("Bentuk pulau dimuat: %d poligon dari %s", len(polys), f.name)
        return polys, labels
    except Exception as e:                                                      # jangan gagalkan pipeline karena peta dasar
        log.warning("Gagal membaca batas wilayah (%s) -> peta tanpa bentuk pulau", e)
        return None, None


HTML_MAX_POINTS = 400_000      # batas titik FIRMS yang ditanam di HTML (menjaga ukuran file)


def load_firms_points(date_min, date_max):
    """Titik hotspot FIRMS bersih (Tahap 3) pada rentang [date_min, date_max + 7 hari] untuk ditampilkan di peta."""
    path = C.P.interim / "03_firms_clean.parquet"
    if not path.exists():
        log.warning("03_firms_clean.parquet tidak ada -> peta tanpa titik FIRMS")
        return None
    f = pd.read_parquet(path)
    f = f[f["acq_date"].between(pd.Timestamp(date_min), pd.Timestamp(date_max) + pd.Timedelta(days=C.HORIZON))]
    if len(f) > HTML_MAX_POINTS and "confidence" in f.columns:
        f = f[f["confidence"] != "low"]
    if len(f) > HTML_MAX_POINTS:
        f = f.sample(HTML_MAX_POINTS, random_state=C.RANDOM_STATE)
    return f.rename(columns={"acq_date": "date"})[["date", "lon", "lat"]].reset_index(drop=True)


# ---------------------------------------------------------------- gambar statis (sel grid digambar sebagai kotak penuh)
def _lattice(ref: pd.DataFrame):
    res = C.GRID_RES
    lon0, lat0 = float(ref["lon"].min()), float(ref["lat"].min())
    nx = int(np.rint((ref["lon"].max() - lon0) / res)) + 1
    ny = int(np.rint((ref["lat"].max() - lat0) / res)) + 1
    return lon0, lat0, nx, ny


def _raster(sub: pd.DataFrame, ll, values) -> np.ndarray:
    lon0, lat0, nx, ny = ll
    arr = np.full((ny, nx), np.nan, dtype="float32")
    ix = np.rint((sub["lon"].to_numpy() - lon0) / C.GRID_RES).astype(int)
    iy = np.rint((sub["lat"].to_numpy() - lat0) / C.GRID_RES).astype(int)
    arr[iy, ix] = np.asarray(values, dtype="float32")
    return arr


def _panel(ax, outlines, ll, arr, cmap, vmin, vmax, ref, title, alpha=1.0):
    from matplotlib.collections import PolyCollection
    lon0, lat0, nx, ny = ll
    res = C.GRID_RES
    if outlines:
        for tgt, fc, ec, lw in ((0, "#e9ecf1", "#c3cad6", 0.5), (1, "#d6deea", "none", 0.0)):
            rings = [np.asarray(r).reshape(-1, 2) for t, r in outlines[0] if t == tgt]
            if rings:
                ax.add_collection(PolyCollection(rings, facecolors=fc, edgecolors=ec, linewidths=lw, zorder=0))
    ax.imshow(np.ma.masked_invalid(arr), extent=[lon0 - res / 2, lon0 + (nx - 0.5) * res, lat0 - res / 2, lat0 + (ny - 0.5) * res],
              origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", zorder=2, alpha=alpha)
    if outlines:
        rings = [np.asarray(r).reshape(-1, 2) for t, r in outlines[0] if t == 1]
        if rings:
            ax.add_collection(PolyCollection(rings, facecolors="none", edgecolors="#44516b", linewidths=0.9, zorder=3))
        for name, lon, lat in outlines[1]:
            ax.text(lon, lat, name, fontsize=6.5, ha="center", color="#33415c", zorder=4)
    ax.set_xlim(ref["lon"].min() - 1.2, ref["lon"].max() + 1.2)
    ax.set_ylim(ref["lat"].min() - 1.2, ref["lat"].max() + 1.2)
    ax.set_facecolor("#eaf1f8")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("bujur")
    ax.set_ylabel("lintang")


def _level_legend(ax, d):
    from matplotlib.patches import Patch
    h = [Patch(color=COLORS[LEVELS[k]], label=f"{LEVELS[k]} ({int((d['level'] == k).sum()):,})") for k in range(3)]
    ax.legend(handles=h, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)


def plot_maps(pred: pd.DataFrame, outlines=None, fp=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    ll = _lattice(pred)
    lvl_cmap = ListedColormap([COLORS[x] for x in LEVELS])
    # (a) hari uji dengan hotspot aktual terbanyak: prediksi vs kenyataan
    test = pred[pred["split"] == "test"]
    day = test.groupby("date")["y"].sum().idxmax()
    d = test[test["date"] == day]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    _panel(axes[0], outlines, ll, _raster(d, ll, d["level"]), lvl_cmap, -0.5, 2.5, pred, f"Prediksi level risiko — {day:%d %b %Y}")
    _level_legend(axes[0], d)
    if fp is not None and len(fp):
        nxt = fp[(fp["date"] > day) & (fp["date"] <= day + pd.Timedelta(days=C.HORIZON))]
        _panel(axes[1], outlines, ll, _raster(d, ll, d["level"]), lvl_cmap, -0.5, 2.5, pred,
               f"Kenyataan: {len(nxt):,} titik hotspot FIRMS dalam 7 hari berikutnya (titik hitam) di atas peta risiko", alpha=0.55)
        axes[1].scatter(nxt["lon"], nxt["lat"], s=3, c="#0b0b0b", edgecolors="white", linewidths=0.25, zorder=5)
    else:
        n_act = int((d["y"] == 1).sum())
        _panel(axes[1], outlines, ll, _raster(d, ll, d["y"]), ListedColormap(["#dfe3ea", "#111111"]), -0.5, 1.5, pred,
               f"Kenyataan: sel dengan hotspot dalam 7 hari berikutnya ({n_act:,} sel, hitam)")
    fig.tight_layout()
    save_fig(fig, "peta_risiko_uji_prediksi_vs_kenyataan.png")
    # (b) prakiraan tanggal terakhir
    fc = pred[pred["split"] == "forecast"]
    if len(fc):
        last = fc["date"].max()
        d2 = fc[fc["date"] == last]
        fig, ax = plt.subplots(figsize=(9, 6.4))
        _panel(ax, outlines, ll, _raster(d2, ll, d2["level"]), lvl_cmap, -0.5, 2.5, pred,
               f"PRAKIRAAN risiko hotspot 7 hari setelah {last:%d %b %Y}")
        _level_legend(ax, d2)
        save_fig(fig, "peta_risiko_prakiraan_terakhir.png")
    return day


def plot_level_rate(tab: pd.DataFrame):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    b = ax.bar(tab["level"], tab["laju_hotspot_aktual_persen"], color=[COLORS[x] for x in tab["level"]])
    for r, v in zip(b, tab["laju_hotspot_aktual_persen"]):
        ax.text(r.get_x() + r.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("% sel-hari yang benar-benar ada hotspot (7 hari)")
    ax.set_title("Validasi level risiko pada data uji (September)", fontsize=10)
    save_fig(fig, "risiko_laju_per_level.png")


# ---------------------------------------------------------------- peta interaktif (HTML mandiri, tanpa internet)
HTML = r"""<!doctype html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Peta Prakiraan Risiko Hotspot Karhutla</title><style>
:root{--bg:#fff;--fg:#1d2433;--mut:#5d6677;--card:#f4f6fa;--line:#d8dde6;--sea:#eaf1f8;--land:#e4e8ef;--landT:#d3dbe8;--line2:#c3cad6;--lineT:#5b6a86;--lbl:#33415c}
@media(prefers-color-scheme:dark){:root{--bg:#12151c;--fg:#e8ebf2;--mut:#9aa3b5;--card:#1b202b;--line:#2e3545;--sea:#141a25;--land:#262d3b;--landT:#323b4f;--line2:#3a4357;--lineT:#8a98b5;--lbl:#b4bfd3}}
body{margin:0;font:14px/1.45 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:14px 18px;border-bottom:1px solid var(--line)}h1{margin:0;font-size:18px}.sub{color:var(--mut);font-size:12px;margin-top:2px}
main{display:flex;flex-wrap:wrap;gap:14px;padding:14px 18px}#mapw{flex:1 1 640px;position:relative;min-width:0}
canvas{display:block;width:100%;background:var(--sea);border:1px solid var(--line);border-radius:8px;cursor:grab}canvas:active{cursor:grabbing}
#zc{position:absolute;top:10px;left:10px;display:flex;flex-direction:column;gap:4px}#zc button{width:32px;height:32px;font-size:18px;padding:0;line-height:1}
#tip{position:absolute;pointer-events:none;background:#111c;color:#fff;padding:6px 9px;border-radius:6px;font-size:12px;display:none;white-space:nowrap;z-index:5}
aside{flex:0 0 270px}.box{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:12px}
.row{display:flex;align-items:center;gap:8px;margin:5px 0}.sw{width:12px;height:12px;border-radius:3px}.n{margin-left:auto;font-variant-numeric:tabular-nums}
input[type=range]{width:100%}button,select{font:inherit;padding:4px 8px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer}
.tag{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;font-weight:600}.fc{background:#fde7c4;color:#7a4b00}.ts{background:#d8ecff;color:#0b4a8f}
.small{font-size:12px;color:var(--mut)}</style></head><body>
<header><h1>Peta Prakiraan Risiko Hotspot Karhutla — 6 Provinsi</h1>
<div class="sub">Peluang ada hotspot dalam 7 hari setelah tanggal yang dipilih (model LightGBM, grid ±5 km). Geser tanggal, scroll untuk zoom, seret untuk menggeser, arahkan kursor ke sel.</div></header>
<main><div id="mapw"><canvas id="cv" width="1400" height="800"></canvas>
<div id="zc"><button id="zi" title="perbesar">+</button><button id="zo" title="perkecil">−</button><button id="zr" title="atur ulang tampilan">⟲</button></div><div id="tip"></div></div>
<aside>
<div class="box"><b id="dlabel"></b> <span id="dtag" class="tag"></span><input id="sl" type="range" min="0" value="0">
<div class="row"><button id="play">▶ Putar</button><select id="prov"></select></div>
<label class="small"><input type="checkbox" id="tr"> tampilkan kejadian aktual (lingkaran hitam)</label>
<div style="margin-top:8px"><label class="small"><input type="checkbox" id="fp"> tampilkan <b>titik hotspot FIRMS</b> (lokasi tepat)</label>
<select id="fm" style="margin-top:4px;width:100%"><option value="0">pada hari yang dipilih</option><option value="1" selected>7 hari setelah tanggal ini</option></select>
<div class="small" id="fpn"></div></div></div>
<div class="box"><b>Jumlah sel per level</b><div id="leg"></div></div>
<div class="box small" id="thr"></div>
<div class="box small">Level adalah peluang menurut model, bukan kepastian kebakaran. Hotspot = deteksi satelit, belum tentu kebakaran terkonfirmasi.
Tanggal berstatus <b>prakiraan</b> belum memiliki kunci jawaban.</div></aside></main>
<script>
const D=__DATA__;const NAMES=["rendah","sedang","tinggi"],COL=["#5fb878","#f2c230","#d9432f"],NOD="#9aa3b2";
const $=id=>document.getElementById(id);
const cv=$("cv"),ctx=cv.getContext("2d"),tip=$("tip"),sl=$("sl"),prov=$("prov"),N=D.lat.length,RES=D.res;
sl.max=D.dates.length-1;
prov.innerHTML='<option value="-1">Semua provinsi</option>'+D.provinces.map((p,i)=>`<option value="${i}">${p}</option>`).join("");
let V={s:1,ox:0,oy:0},W=1400,H=800,DPR=1,fitS=1,drag=null;
function addDays(s,k){const d=new Date(s+"T00:00:00Z");d.setUTCDate(d.getUTCDate()+k);return d.toISOString().slice(0,10)}
const pcache={};function pts(d){if(!D.pts||!(d in D.pts))return null;return pcache[d]||(pcache[d]=Int32Array.from(D.pts[d].split(","),Number))}
const cache={};function probs(i){return cache[i]||(cache[i]=Int32Array.from(D.probs[i].split(","),Number))}
const BK=.2,bk=new Map();for(let c=0;c<N;c++){const k=Math.floor(D.lon[c]/BK)*10000+Math.floor(D.lat[c]/BK);let a=bk.get(k);if(!a){a=[];bk.set(k,a)}a.push(c)}
function bounds(pf){let a=1e9,b=-1e9,c=1e9,d=-1e9;for(let i=0;i<N;i++){if(pf>=0&&D.prov[i]!==pf)continue;const x=D.lon[i],y=D.lat[i];if(x<a)a=x;if(x>b)b=x;if(y<c)c=y;if(y>d)d=y}return[a,b,c,d]}
function fit(pf){const[a,b,c,d]=bounds(pf),pad=.7;fitS=Math.min(W/(b-a+2*pad),H/(d-c+2*pad));V.s=fitS;V.ox=W/2-V.s*(a+b)/2;V.oy=H/2+V.s*(c+d)/2}
function resize(){const w=$("mapw").getBoundingClientRect().width||980;DPR=Math.min((window.devicePixelRatio||1),2);cv.width=Math.round(w*DPR);cv.height=Math.round(Math.max(420,w*.58)*DPR);cv.style.height=(cv.height/DPR)+"px";W=cv.width;H=cv.height;fit(+prov.value)}
function lvl(p){return p<0?-1:(p>=D.thr.tinggi?2:(p>=D.thr.sedang?1:0))}
function path(ring){ctx.beginPath();for(let k=0;k<ring.length;k+=2){const x=V.ox+ring[k]*V.s,y=V.oy-ring[k+1]*V.s;k?ctx.lineTo(x,y):ctx.moveTo(x,y)}ctx.closePath()}
function draw(){const i=+sl.value,pf=+prov.value,showT=$("tr").checked,pr=probs(i),tr=D.truth[i];
const cs=getComputedStyle(document.documentElement),g=n=>cs.getPropertyValue(n).trim();
ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,W,H);
for(const[t,ring]of D.outline){path(ring);ctx.fillStyle=t?g("--landT"):g("--land");ctx.fill();if(!t){ctx.strokeStyle=g("--line2");ctx.lineWidth=.6*DPR;ctx.stroke()}}
const sz=RES*V.s,groups=[[],[],[],[]],cnt=[0,0,0,0];
for(let c=0;c<N;c++){if(pf>=0&&D.prov[c]!==pf)continue;const L=lvl(pr[c]/1000),gi=L<0?3:L;cnt[gi]++;
const x=V.ox+D.lon[c]*V.s,y=V.oy-D.lat[c]*V.s;if(x<-sz||y<-sz||x>W+sz||y>H+sz)continue;groups[gi].push(c)}
const cols=[COL[0],COL[1],COL[2],NOD];
for(let gi=3;gi>=0;gi--){ctx.fillStyle=cols[gi];for(const c of groups[gi])ctx.fillRect(V.ox+D.lon[c]*V.s-sz/2,V.oy-D.lat[c]*V.s-sz/2,sz+.7,sz+.7)}
ctx.lineWidth=1.2*DPR;ctx.strokeStyle=g("--lineT");for(const[t,ring]of D.outline){if(t){path(ring);ctx.stroke()}}
if(showT&&!D.fc[i]){ctx.strokeStyle="#000";ctx.lineWidth=Math.max(1,DPR);const r=Math.max(2.5*DPR,sz*.9);
for(let gi=0;gi<3;gi++)for(const c of groups[gi])if(tr[c]==="1"){ctx.beginPath();ctx.arc(V.ox+D.lon[c]*V.s,V.oy-D.lat[c]*V.s,r,0,6.3);ctx.stroke()}}
if($("fp").checked){const m=+$("fm").value,ds=m?[1,2,3,4,5,6,7].map(k=>addDays(D.dates[i],k)):[D.dates[i]];let nP=0;
const r=Math.max(1.8*DPR,Math.min(sz*.45,5*DPR));ctx.beginPath();
for(const d of ds){const a=pts(d);if(!a)continue;for(let q=0;q<a.length;q+=2){const x=V.ox+a[q]/1000*V.s,y=V.oy-a[q+1]/1000*V.s;if(x<-6||y<-6||x>W+6||y>H+6)continue;ctx.moveTo(x+r,y);ctx.arc(x,y,r,0,6.3);nP++}}
ctx.fillStyle="#0b0b0b";ctx.fill();ctx.strokeStyle="rgba(255,255,255,.9)";ctx.lineWidth=.8*DPR;ctx.stroke();
$("fpn").textContent=nP.toLocaleString("id-ID")+" titik terlihat · data FIRMS tersedia "+ds.filter(d=>D.pts&&d in D.pts).length+" dari "+ds.length+" hari"}else $("fpn").textContent="";
ctx.fillStyle=g("--lbl");ctx.font=(12*DPR)+"px system-ui";ctx.textAlign="center";
for(const[n,lo,la]of D.labels)ctx.fillText(n,V.ox+lo*V.s,V.oy-la*V.s);
const f=D.fc[i];$("dlabel").textContent=D.dates[i];
const tg=$("dtag");tg.textContent=f?"PRAKIRAAN":"ada kunci jawaban";tg.className="tag "+(f?"fc":"ts");$("tr").disabled=f;
$("leg").innerHTML=[2,1,0,3].filter(L=>L<3||cnt[3]>0).map(L=>`<div class="row"><span class="sw" style="background:${cols[L]}"></span>${L<3?NAMES[L]:"tidak ada data"}<span class="n">${cnt[L].toLocaleString("id-ID")}</span></div>`).join("");
$("thr").innerHTML=`<b>Aturan level</b><br>tinggi: peluang ≥ ${(D.thr.tinggi*100).toFixed(1)}%<br>sedang: ${(D.thr.sedang*100).toFixed(1)}% – ${(D.thr.tinggi*100).toFixed(1)}%<br>rendah: &lt; ${(D.thr.sedang*100).toFixed(1)}%<br><span class="small">ditetapkan dari data validasi (Agustus)</span>`}
function ptr(e){const r=cv.getBoundingClientRect(),k=W/r.width;return{mx:(e.clientX-r.left)*k,my:(e.clientY-r.top)*k,r}}
cv.addEventListener("mousedown",e=>{drag={x:e.clientX,y:e.clientY}});
window.addEventListener("mouseup",()=>{drag=null});
cv.addEventListener("mousemove",e=>{const{mx,my,r}=ptr(e);
if(drag){const k=W/r.width;V.ox+=(e.clientX-drag.x)*k;V.oy+=(e.clientY-drag.y)*k;drag={x:e.clientX,y:e.clientY};tip.style.display="none";draw();return}
const lon=(mx-V.ox)/V.s,lat=(V.oy-my)/V.s,pf=+prov.value,rad=Math.max(RES*.75,5*DPR/V.s);let b=-1,bd=rad*rad;const kx=Math.floor(lon/BK),ky=Math.floor(lat/BK);
for(let a=-1;a<=1;a++)for(let c=-1;c<=1;c++){const arr=bk.get((kx+a)*10000+(ky+c));if(!arr)continue;
for(const q of arr){if(pf>=0&&D.prov[q]!==pf)continue;const dx=D.lon[q]-lon,dy=D.lat[q]-lat,d=dx*dx+dy*dy;if(d<bd){bd=d;b=q}}}
if(b<0){tip.style.display="none";return}
const i=+sl.value,p=probs(i)[b]/1000,t=D.truth[i][b],L=lvl(p);
tip.innerHTML=`<b>${D.provinces[D.prov[b]]}</b> · ${D.cell[b]}<br>`+(L<0?"tidak ada data":`peluang ${(p*100).toFixed(1)}% → <b>${NAMES[L]}</b>`)+(t==="-"?"<br>(prakiraan)":`<br>aktual 7 hari: ${t==="1"?"ADA hotspot":"tidak ada"}`);
const w=$("mapw").getBoundingClientRect();tip.style.left=(e.clientX-w.left+12)+"px";tip.style.top=(e.clientY-w.top+12)+"px";tip.style.display="block"});
cv.addEventListener("mouseleave",()=>{tip.style.display="none"});
function zoomAt(mx,my,f){const lon=(mx-V.ox)/V.s,lat=(V.oy-my)/V.s;V.s=Math.min(fitS*60,Math.max(fitS*.5,V.s*f));V.ox=mx-lon*V.s;V.oy=my+lat*V.s;draw()}
cv.addEventListener("wheel",e=>{e.preventDefault();const{mx,my}=ptr(e);zoomAt(mx,my,Math.exp(-e.deltaY*.0015))},{passive:false});
$("zi").onclick=()=>zoomAt(W/2,H/2,1.5);$("zo").onclick=()=>zoomAt(W/2,H/2,1/1.5);
$("zr").onclick=()=>{fit(+prov.value);draw()};cv.addEventListener("dblclick",()=>{fit(+prov.value);draw()});
$("fp").onchange=draw;$("fm").onchange=draw;sl.oninput=draw;prov.onchange=()=>{fit(+prov.value);draw()};$("tr").onchange=draw;
let timer=null;$("play").onclick=function(){if(timer){clearInterval(timer);timer=null;this.textContent="▶ Putar";return}
this.textContent="⏸ Jeda";timer=setInterval(()=>{sl.value=(+sl.value+1)%D.dates.length;draw()},700)};
window.addEventListener("resize",()=>{resize();draw()});
resize();sl.value=D.dates.length-1;draw();
</script></body></html>"""


def _pts_dict(fp) -> dict:
    """Titik FIRMS per tanggal -> teks 'lon,lat,lon,lat,...' (dalam seperseribu derajat, hemat ukuran)."""
    if fp is None or not len(fp):
        return {}
    out = {}
    for d, g in fp.groupby("date"):
        a = np.rint(g[["lon", "lat"]].to_numpy() * 1000).astype("int64").ravel()
        out[pd.Timestamp(d).strftime("%Y-%m-%d")] = ",".join(map(str, a))
    return out


def build_html(pred: pd.DataFrame, thr: dict, outlines=None, fp=None) -> str:
    cells = pd.Index(sorted(pred["cell_id"].unique()))
    meta = pred.drop_duplicates("cell_id").set_index("cell_id").loc[cells]
    provs = sorted(meta["province"].dropna().unique())
    pmap = {p: i for i, p in enumerate(provs)}
    dates = sorted(pred[pred["split"].isin(["test", "forecast"])]["date"].unique())
    probs, truth, fc = [], [], []
    for d in dates:
        s = pred[pred["date"] == d]
        ci = cells.get_indexer(s["cell_id"])
        pv = np.full(len(cells), -1, dtype="int32")
        pv[ci] = np.round(s["prob"].to_numpy() * 1000).astype("int32")
        tv = np.full(len(cells), "-", dtype="<U1")
        yy = s["y"].to_numpy()
        tv[ci] = np.where(np.isnan(yy), "-", np.where(yy == 1, "1", "0"))
        probs.append(",".join(map(str, pv)))
        truth.append("".join(tv))
        fc.append(bool((s["split"] == "forecast").all()))
    data = {"cell": cells.tolist(), "lat": meta["lat"].round(4).tolist(), "lon": meta["lon"].round(4).tolist(),
            "prov": [pmap.get(p, 0) for p in meta["province"]], "provinces": provs,
            "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates], "probs": probs, "truth": truth, "fc": fc,
            "thr": {"tinggi": thr["tinggi_min"], "sedang": thr["sedang_min"]}, "res": C.GRID_RES,
            "pts": _pts_dict(fp),
            "outline": [[t, r] for t, r in outlines[0]] if outlines and outlines[0] else [],
            "labels": [list(x) for x in outlines[1]] if outlines and outlines[1] else []}
    return HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")))


# ---------------------------------------------------------------- orkestrasi
def run(qc: QC) -> dict:
    path = C.P.interim / "10_prediksi.parquet"
    if not path.exists():
        log.warning("10_prediksi.parquet tidak ada -> jalankan Tahap 10 dulu. Tahap 11 dilewati.")
        return {}
    pred = pd.read_parquet(path)
    thr = derive_thresholds(pred[pred["split"] == "val"])
    pred["level"] = assign_level(pred["prob"].to_numpy(), thr)
    save_json(thr, C.P.qc / "ambang_level_risiko.json")
    qc.add("11_risk_map", "ambang", thr)

    test = pred[pred["split"] == "test"]
    tab = level_report(test)
    tab.to_csv(C.P.tables / "tingkat_risiko_uji.csv", index=False)
    qc.add("11_risk_map", "laju_per_level_uji", tab.to_dict("records"))
    laju = tab["laju_hotspot_aktual_persen"].tolist()
    qc.add("11_risk_map", "level_naik_monoton", bool(laju[0] <= laju[1] <= laju[2]))

    outlines = load_outlines()
    outlines = outlines if outlines[0] else None
    show = pred[pred["split"].isin(["test", "forecast"])]
    fp = load_firms_points(show["date"].min(), show["date"].max())
    if fp is not None:
        qc.add("11_risk_map", "titik_firms_di_peta", len(fp))
    plot_level_rate(tab)
    day = plot_maps(pred, outlines, fp)
    qc.add("11_risk_map", "tanggal_peta_uji", day)

    fc = pred[pred["split"] == "forecast"]
    if len(fc):
        last = fc[fc["date"] == fc["date"].max()].sort_values("prob", ascending=False).head(30)
        last[["cell_id", "province", "lat", "lon", "prob", "level"]].assign(
            level=lambda x: x["level"].map(dict(enumerate(LEVELS)))).to_csv(C.P.tables / "daftar_risiko_tertinggi_prakiraan.csv", index=False)
        cnt = fc[fc["date"] == fc["date"].max()]["level"].value_counts().to_dict()
        qc.add("11_risk_map", "sebaran_level_prakiraan_terakhir", {LEVELS[k]: int(v) for k, v in cnt.items()})

    html = build_html(pred, thr, outlines, fp)
    out = C.P.out / "peta_risiko_interaktif.html"
    out.write_text(html, encoding="utf-8")
    qc.add("11_risk_map", "peta_interaktif", f"{out.name} ({out.stat().st_size / 1e6:.1f} MB)")
    log.info("Peta interaktif: %s", out)
    return {"thresholds": thr, "level_report": tab}
