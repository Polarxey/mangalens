import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
STATIC = BASE / "static"

PIPE = joblib.load(BASE / "model" / "xgb_adaptasi.joblib")
META = json.loads((BASE / "meta.json").read_text(encoding="utf-8"))
JUDUL = pd.DataFrame(json.loads((BASE / "titles.json").read_text(encoding="utf-8")))

THRESHOLD = float(META["threshold"])
THRESHOLD_F1 = float(META["threshold_f1"])
GENRES = list(META["genres"])
TAGS = list(META["tags"])

KOLOM = list(PIPE.named_steps["pre"].feature_names_in_)
PRE = PIPE.named_steps["pre"]
CLF = PIPE.named_steps["clf"]

app = FastAPI(title="Mangalens", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def persen(x, desimal=1):
    return f"{x * 100:.{desimal}f}".replace(".", ",") + "%"


def angka(x, desimal=3):
    return f"{x:.{desimal}f}".replace(".", ",")


def ribuan(n):
    return f"{int(n):,}".replace(",", ".")


def kunci_kolom(teks):
    return "".join(c if c.isalnum() else "_" for c in str(teks).strip())[:40]


def build_row(chapters, volumes, tahun, status, genres, tags, author):
    ch = float(chapters) if chapters and float(chapters) > 0 else np.nan
    vo = float(volumes) if volumes and float(volumes) > 0 else np.nan
    baris = {
        "chapters": ch,
        "volumes": vo,
        "start_year": float(tahun),
        "is_ongoing": 1 if str(status).upper() == "RELEASING" else 0,
        "chapters_missing": 0 if ch > 0 else 1,
        "volumes_missing": 0 if vo > 0 else 1,
        "has_author": 1 if str(author).strip() else 0,
        "n_genres": len([g for g in (genres or []) if str(g).strip()]),
        "status": str(status).upper() or "UNKNOWN",
        "author": str(author).strip() or "UNKNOWN",
    }
    diisi = {"g_" + kunci_kolom(g) for g in (genres or [])}
    diisi |= {"t_" + kunci_kolom(t) for t in (tags or [])}
    for c in KOLOM:
        if c.startswith("g_") or c.startswith("t_"):
            baris[c] = int(c in diisi)
        elif c not in baris:
            baris[c] = 0
    return pd.DataFrame([{c: baris[c] for c in KOLOM}])[KOLOM]


def sebutan(n):
    n = n.replace("num__", "").replace("status__status_", "status = ")
    n = n.replace("author__author", "pengarang (riwayat adaptasi)")
    if n.startswith("g_"):
        n = "genre " + n[2:]
    elif n.startswith("t_"):
        n = "tag " + n[2:]
    return n.replace("_", " ")


def explain(frame, jumlah=4):
    xt = PRE.transform(frame)
    if hasattr(xt, "toarray"):
        xt = xt.toarray()
    nilai = np.asarray(shap.TreeExplainer(CLF).shap_values(xt))
    if nilai.ndim == 3:
        nilai = nilai[:, :, 1]
    kontribusi = nilai[0]
    urut = np.argsort(-np.abs(kontribusi))[:jumlah]
    nama = list(PRE.get_feature_names_out())
    return [
        {
            "fitur": sebutan(nama[i]),
            "dorongan": "menaikkan" if kontribusi[i] > 0 else "menurunkan",
            "pengaruh": angka(float(kontribusi[i])),
        }
        for i in urut
    ]


def prediksi_angka(chapters, volumes, tahun, status, genres, tags, author):
    frame = build_row(chapters, volumes, tahun, status, genres, tags, author)
    prob = float(PIPE.predict_proba(frame)[0, 1])
    return {
        "prob": round(prob, 4),
        "persen": persen(prob, 1),
        "ambang": persen(THRESHOLD, 0),
        "putusan": "BERPOTENSI" if prob >= THRESHOLD else "KECIL PELUANG",
        "lolos": prob >= THRESHOLD,
        "faktor": explain(frame),
    }


class Input(BaseModel):
    chapters: float | None = Field(default=0, ge=-1, le=99999)
    volumes: float | None = Field(default=0, ge=-1, le=9999)
    tahun: int = Field(default=2015, ge=1950, le=2018)
    status: str = "FINISHED"
    genres: list[str] = []
    tags: list[str] = []
    author: str = ""


@app.get("/")
def halaman():
    f = STATIC / "index.html"
    if not f.exists():
        raise HTTPException(500, "index.html tidak ada")
    return FileResponse(f, media_type="text/html; charset=utf-8")


@app.get("/api/info")
def info():
    m = META["metrics"]
    return {
        "pr_auc": angka(m["pr_auc"]),
        "f1": angka(m["f1"]),
        "precision": angka(m["precision"]),
        "recall": angka(m["recall"]),
        "n_latih": ribuan(m["n_total"]),
        "ambang": persen(THRESHOLD, 0),
        "ambang_f1": persen(THRESHOLD_F1, 0),
        "n_cari": ribuan(len(JUDUL)),
    }


@app.get("/api/sampul")
def sampul():
    p = STATIC / "sampul.json"
    if not p.exists():
        return JSONResponse([])
    data = json.loads(p.read_text(encoding="utf-8"))
    bisa = set(JUDUL["judul"] + " (" + JUDUL["tahun"].astype(str) + ")")
    hasil = []
    for judul, r in data.items():
        k = f"{r['judul']} ({r['tahun']})"
        hasil.append({**r, "kunci": k, "bisa": k in bisa})
    return JSONResponse(hasil)


@app.get("/api/cari")
def cari(q: str = ""):
    if len(q.strip()) < 2:
        return JSONResponse([])
    hit = JUDUL[JUDUL["judul"].str.lower().str.contains(q.strip().lower(), regex=False)]
    return JSONResponse([
        {"kunci": f"{r.judul} ({r.tahun})", "judul": r.judul, "tahun": int(r.tahun)}
        for r in hit.head(8).itertuples()
    ])


@app.get("/api/pilih")
def pilih(kunci: str):
    baris = JUDUL[JUDUL["judul"] + " (" + JUDUL["tahun"].astype(str) + ")" == kunci]
    if baris.empty:
        raise HTTPException(404, "judul tidak ada di daftar uji")
    r = baris.iloc[0]
    out = prediksi_angka(r["chapters"], r["volumes"], int(r["tahun"]),
                         r["status"], list(r["genres"]), list(r["tags"]), r["author"])
    out.update({
        "judul": r["judul"],
        "tahun": int(r["tahun"]),
        "kenyataan": "sudah diadaptasi" if int(r["diuji"]) == 1 else "belum diadaptasi",
        "cocok": out["lolos"] == (int(r["diuji"]) == 1),
        "masukan": {
            "chapters": None if not r["chapters"] else int(r["chapters"]),
            "volumes": None if not r["volumes"] else int(r["volumes"]),
            "status": r["status"],
            "genres": list(r["genres"]),
            "tags": list(r["tags"])[:6],
            "author": r["author"],
        },
    })
    return JSONResponse(out)


@app.post("/api/prediksi")
def prediksi(inp: Input):
    if inp.status not in ("FINISHED", "RELEASING", "CANCELLED", "HIATUS"):
        inp.status = "FINISHED"
    g = [x for x in inp.genres if x in GENRES]
    t = [x for x in inp.tags if x in TAGS]
    return JSONResponse(prediksi_angka(inp.chapters, inp.volumes, inp.tahun,
                                       inp.status, g, t, inp.author))


@app.get("/api/pilihan")
def pilihan():
    return {"genres": GENRES, "tags": TAGS}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    print(f"jalan di port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
