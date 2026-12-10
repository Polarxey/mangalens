(function () {
"use strict";
const ambilAsli = window.fetch.bind(window);

let DATA = null;

const SIAP = (async () => {
  const [model, judul, sampul, meta] = await Promise.all([
    ambilAsli("model.json").then(r => r.json()),
    ambilAsli("titles.json").then(r => r.json()),
    ambilAsli("sampul.json").then(r => r.json()).catch(() => ({})),
    ambilAsli("meta.json").then(r => r.json()),
  ]);

  const posisi = {};
  model.kolom.forEach((c, i) => { posisi[c] = i; });

  const tag = [];
  const genre = [];
  model.kolom.forEach((c, i) => {
    if (c.startsWith("num__g_")) genre.push([c.slice(5), i]);
    else if (c.startsWith("num__t_")) tag.push([c.slice(5), i]);
  });

  DATA = {
    model,
    judul,
    sampul,
    posisi,
    genre,
    tag,
    status: model.status,
    meta,
    awal: Math.log(model.base_score / (1 - model.base_score)),
    petaAuthor: new Map(model.author_cat.map((a, i) => [a, model.author_enc[i]])),
    faktor: null,
  };
  return DATA;
})();

function kunciKolom(teks) {
  return String(teks).trim().replace(/[^A-Za-z0-9]/g, "_").slice(0, 40);
}

function angka(x, d = 3) {
  return x.toFixed(d).replace(".", ",");
}

function persen(x, d = 1) {
  return (x * 100).toFixed(d).replace(".", ",") + "%";
}

function susunVektor(inp) {
  const d = DATA;
  const x = new Float64Array(d.model.kolom.length);

  const ch = inp.chapters && Number(inp.chapters) > 0 ? Number(inp.chapters) : null;
  const vo = inp.volumes && Number(inp.volumes) > 0 ? Number(inp.volumes) : null;
  const genreDipilih = (inp.genres || []).filter(Boolean);
  const tagDipilih = (inp.tags || []).filter(Boolean);

  const nilai = {
    chapters: ch,
    volumes: vo,
    start_year: Number(inp.tahun),
    is_ongoing: String(inp.status).toUpperCase() === "RELEASING" ? 1 : 0,
    chapters_missing: ch ? 0 : 1,
    volumes_missing: vo ? 0 : 1,
    has_author: String(inp.author || "").trim() ? 1 : 0,
    n_genres: genreDipilih.length,
  };
  for (const [c, v] of Object.entries(nilai)) {
    x[d.posisi["num__" + c]] = v === null ? d.model.median[c] : v;
  }

  const isiGenre = new Set(genreDipilih.map(g => "g_" + kunciKolom(g)));
  const isiTag = new Set(tagDipilih.map(t => "t_" + kunciKolom(t)));
  for (const [nama, i] of d.genre) x[i] = isiGenre.has(nama) ? 1 : 0;
  for (const [nama, i] of d.tag) x[i] = isiTag.has(nama) ? 1 : 0;

  const s = String(inp.status || "").toUpperCase();
  const kolomStatus = d.status.includes(s)
    ? "status__status_" + s
    : "status__status_infrequent_sklearn";
  if (kolomStatus in d.posisi) x[d.posisi[kolomStatus]] = 1;

  const a = String(inp.author || "").trim();
  x[d.posisi["author__author"]] = d.petaAuthor.has(a) ? d.petaAuthor.get(a) : d.model.author_prior;

  return x;
}

function hitung(x) {
  let margin = DATA.awal;
  for (const t of DATA.model.trees) {
    let i = 0;
    while (t[i][0] >= 0) {
      const n = t[i];
      const v = x[n[0]];
      if (Number.isNaN(v)) i = n[4];
      else i = v < n[1] ? n[2] : n[3];
    }
    margin += t[i][5];
  }
  return 1 / (1 + Math.exp(-margin));
}

function potong(input) {
  const ch = input.chapters && Number(input.chapters) > 0 ? Number(input.chapters) : 0;
  const vo = input.volumes && Number(input.volumes) > 0 ? Number(input.volumes) : 0;
  return {
    chapters: ch,
    volumes: vo,
    tahun: Number(input.tahun || input.start_year || 2015),
    status: String(input.status || "FINISHED").toUpperCase(),
    genres: (input.genres || []).filter(g => g && DATA.model.kolom.includes("num__g_" + kunciKolom(g))),
    tags: (input.tags || []).filter(t => t && DATA.model.kolom.includes("num__t_" + kunciKolom(t))),
    author: String(input.author || ""),
  };
}

function jawab(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}

function ramalan(input, faktor) {
  const bersih = potong(input);
  const p = hitung(susunVektor(bersih));
  return {
    prob: Math.round(p * 10000) / 10000,
    persen: persen(p, 1),
    ambang: persen(0.4, 0),
    putusan: p >= 0.4 ? "BERPOTENSI" : "KECIL PELUANG",
    lolos: p >= 0.4,
    faktor: faktor || [],
  };
}

async function faktorJudul(k) {
  if (!DATA.faktor) {
    DATA.faktor = await ambilAsli("factors.json").then(r => r.json()).catch(() => ({}));
  }
  const f = DATA.faktor[k] || [];
  return f.map(([fitur, arah, nilai]) => ({ fitur, dorongan: arah === "naik" ? "menaikkan" : "menurunkan", pengaruh: nilai }));
}

function kunciJudul(r) {
  return r.judul + " (" + r.tahun + ")";
}

window.fetch = function (url, opsi) {
  const alamat = String(url);
  if (!alamat.includes("/api/")) return ambilAsli(url, opsi);

  return (async () => {
    await SIAP;
    const u = new URL(alamat, location.href);
    const jalur = u.pathname;

    if (jalur.endsWith("/api/info")) {
      return jawab({
        pr_auc: angka(0.544554874122933),
        f1: angka(0.5289256198347108),
        precision: angka(0.5209302325581395),
        recall: angka(0.5371702637889688),
        n_latih: "42.182",
        ambang: persen(0.4, 0),
        ambang_f1: persen(0.25913873314857483, 0),
        n_cari: DATA.judul.length.toLocaleString("id-ID"),
      });
    }

    if (jalur.endsWith("/api/pilihan")) {
      return jawab({ genres: DATA.meta.genres, tags: DATA.meta.tags });
    }

    if (jalur.endsWith("/api/sampul")) {
      const bisa = new Set(DATA.judul.map(kunciJudul));
      const hasil = Object.entries(DATA.sampul).map(([, r]) => {
        const k = r.judul + " (" + r.tahun + ")";
        return { ...r, kunci: k, bisa: bisa.has(k) };
      });
      return jawab(hasil);
    }

    if (jalur.endsWith("/api/cari")) {
      const q = (u.searchParams.get("q") || "").trim().toLowerCase();
      if (q.length < 2) return jawab([]);
      const hasil = [];
      for (const r of DATA.judul) {
        if (r.judul.toLowerCase().includes(q)) {
          hasil.push({ kunci: kunciJudul(r), judul: r.judul, tahun: r.tahun });
          if (hasil.length >= 8) break;
        }
      }
      return jawab(hasil);
    }

    if (jalur.endsWith("/api/pilih")) {
      const k = u.searchParams.get("kunci") || "";
      const r = DATA.judul.find(x => kunciJudul(x) === k);
      if (!r) return jawab({ detail: "judul tidak ada di daftar uji" }, 404);
      const o = ramalan(r, await faktorJudul(k));
      o.judul = r.judul;
      o.tahun = r.tahun;
      o.kenyataan = r.diuji === 1 ? "sudah diadaptasi" : "belum diadaptasi";
      o.cocok = o.lolos === (r.diuji === 1);
      o.masukan = {
        chapters: r.chapters ? Math.round(r.chapters) : null,
        volumes: r.volumes ? Math.round(r.volumes) : null,
        status: r.status,
        genres: r.genres,
        tags: r.tags.slice(0, 6),
        author: r.author,
      };
      return jawab(o);
    }

    if (jalur.endsWith("/api/prediksi")) {
      let isi = {};
      try { isi = JSON.parse(opsi && opsi.body ? opsi.body : "{}"); } catch (e) { isi = {}; }
      return jawab(ramalan(isi, []));
    }

    return ambilAsli(url, opsi);
  })();
};

})();
