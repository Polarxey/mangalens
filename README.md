# Mangalens · Prediksi Adaptasi Anime

Situs yang memperkirakan peluang sebuah manga mendapat adaptasi anime dari
ciri-cirinya. Dibuat oleh Dzaki Maulay Hassan (231344038), D4 Teknik
Telekomunikasi, Politeknik Negeri Bandung.

**Situs:** https://polarxey.github.io/mangalens/

## Cara kerjanya

Model XGBoost dengan 300 pohon, dilatih pada 42.182 judul manga Jepang terbit
1950 sampai 2018 (sumber: AniList GraphQL). Setiap judul diwakili 219 ciri:
8 angka (jumlah chapter, volume, tahun terbit, dan penanda kelengkapan data),
18 genre, 191 tag, serta status dan pengarang.

Model diekspor ke JSON dan dijalankan di browser pengunjung memakai
`docs/model.js`, sehingga situs ini murni statis: tidak perlu server, tidak ada
biaya, dan tidak pernah tidur. Hasilnya sudah diuji sama dengan versi Python,
selisih di bawah 1e-6 pada 100 judul.

Kinerja pada 8.437 judul uji: PR-AUC 0,545, F1 0,529, presisi 0,521,
recall 0,537. Tebakan buta hanya 0,049.

## Isi repositori

| Berkas | Isi |
| --- | --- |
| `docs/index.html` | Halaman situs |
| `docs/model.js` | Mesin prediksi di browser |
| `docs/model.json` | 300 pohon hasil ekspor model |
| `docs/titles.json` | 6.031 judul untuk pencarian |
| `docs/factors.json` | Ciri paling berpengaruh tiap judul |
| `docs/covers/`, `docs/fonts/` | Sampul dan huruf yang dipakai halaman |

Situs disajikan langsung dari folder `docs/` lewat GitHub Pages.

## Menjalankan di laptop

Karena halaman mengambil berkas JSON, ia perlu disajikan lewat HTTP, bukan
dibuka dengan klik dua kali:

```
cd docs
python -m http.server 8000
```

Lalu buka http://127.0.0.1:8000
