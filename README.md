# Analisis Sentimen Multibahasa Komentar YouTube Menggunakan XLM-RoBERTa
**Studi kasus video Maudy Ayunda “Mindfulness in the Age of Bad News”**

IS794 Deep Learning · Kelas A · Kelompok Spongebob · Universitas Multimedia Nusantara · Semester Ganjil 2026/2027

[**Buka aplikasi**](https://oj8s8nthjbqgd7uwicdj5o.streamlit.app/) · [**Model Weighted**](https://huggingface.co/nurainidwi/xlm-roberta-maudy-best) · [**Notebook penelitian**](notebooks/penelitian.ipynb) · [**Dataset CSV**](https://drive.google.com/file/d/1GmdqvjIo-G5fIdZgUz5qKCHc55ABWdxG/view?usp=sharing) · [**Video sumber**](https://youtu.be/r1DSH9AQXLU) · [**Hasil eksperimen**](#results)

## Overview

Bagaimana model sentimen mengenali komentar netral ketika sebagian besar contoh latih berlabel negatif? Kami meneliti pertanyaan ini pada **8.423 komentar** dari satu video Maudy Ayunda. Penonton menulis dalam bahasa Indonesia, bahasa Inggris, dan campuran keduanya. Slang, emoji, serta sindiran membuat sentimen sulit dikenali hanya dari kata-kata yang muncul.

Kami menggunakan [XLM-RoBERTa dari CardiffNLP](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual) untuk menghasilkan label otomatis (*pseudo-label*). Dari titik awal yang sama, kami melatih dua model dengan fungsi *loss* berbeda. **Baseline** memberikan bobot yang sama kepada setiap contoh, sedangkan **Weighted** memberi bobot lebih besar kepada kelas yang lebih jarang muncul.

Pada 843 komentar uji, **Weighted mengenali 79 dari 100 komentar berlabel netral**, dibandingkan 68 pada Baseline. Kami memilih Weighted untuk aplikasi karena *macro-F1* dan *macro recall* lebih tinggi. Konsekuensinya, jumlah prediksi yang sesuai dengan label otomatis turun dari 766 menjadi 761.

> **Batas interpretasi** — Semua metrik mengukur kesesuaian dengan *pseudo-label* CardiffNLP. Penelitian ini belum menguji prediksi terhadap anotasi manusia yang independen.

### Key Features

- Masukkan URL video YouTube publik dengan komentar aktif. Pilih 100, 500, 1.000 komentar terbaru, atau seluruh komentar utama yang dapat diakses. Aplikasi melewati balasan dalam utas.
- Bandingkan jumlah komentar yang diambil, tersaring, dan dianalisis. Grafik serta tabel memakai jumlah komentar unik setelah pembersihan sebagai penyebut persentase.
- Tinjau prediksi negatif, netral, dan positif beserta skor model. Saring daftar komentar berdasarkan sentimen dan unduh hasil dalam format CSV.
- Lihat distribusi bahasa Indonesia, Inggris, campuran, dan tidak terdeteksi. Aplikasi mendeteksi bahasa dari teks asli agar normalisasi slang dan pengubahan emoji tidak memengaruhi masukan detektor.

## Key Contributions

1. **Perbandingan pada data uji yang sama.** Kami mengukur pengaruh pembobotan kelas pada 843 komentar, termasuk perubahan *precision* dan *recall* kelas netral yang hanya mencakup 11,88% data bersih.
2. **Analisis perbedaan prediksi.** Kami menelusuri perpindahan antarkelas dan memeriksa contoh sindiran serta ungkapan daerah untuk mengidentifikasi kasus yang memerlukan penilaian manusia.
3. **Penerapan pada video pilihan pengguna.** Aplikasi menggabungkan YouTube Data API v3, model Weighted dari Hugging Face, dan deteksi bahasa Lingua dalam satu alur yang dapat digunakan tanpa melatih ulang model.

## Project Architecture / Research Workflow

### Alur penelitian

```mermaid
flowchart TD
    A["8.617 komentar dari video Maudy Ayunda"] --> B["Normalisasi dan deduplikasi"]
    B --> C["8.423 komentar bersih"]
    C --> D["Analisis bahasa dengan Lingua"]
    C --> E["Pelabelan otomatis dengan CardiffNLP"]
    E --> F["Pembagian terstratifikasi"]
    F --> G["Baseline · cross-entropy"]
    F --> H["Weighted · weighted cross-entropy"]
    G --> I["Evaluasi pada 843 komentar uji"]
    H --> I
    I --> J["Model Weighted dan tokenizer di Hugging Face"]
```

### Alur aplikasi

```mermaid
flowchart TD
    A["URL video dan cakupan komentar"] --> B["YouTube Data API v3"]
    B --> C["Komentar utama unik setelah pembersihan"]
    C --> D["Teks asli untuk Lingua"]
    C --> E["Teks ternormalisasi untuk XLM-RoBERTa"]
    F["Model Weighted dari Hugging Face"] --> E
    D --> G["Gabungkan bahasa dan sentimen per komentar"]
    E --> G
    G --> H["Dashboard Streamlit dan ekspor CSV"]
```

Lingua memperkirakan bahasa setiap kata dengan dua kandidat, Indonesia dan Inggris. Kategori campuran berlaku jika **masing-masing bahasa mencapai minimal 20%** dari kata yang berhasil diklasifikasikan. Teks yang terlalu pendek dapat masuk kategori tidak terdeteksi. Kata dari bahasa lain dapat keliru dianggap sebagai bahasa Indonesia atau Inggris.

## Installation

Untuk mencoba aplikasi tanpa instalasi, buka [dashboard Streamlit](https://oj8s8nthjbqgd7uwicdj5o.streamlit.app/). Untuk menjalankannya secara lokal, gunakan langkah berikut.

### Requirements

- Windows 64-bit, PowerShell, Git, dan Python 3.12 64-bit.
- Koneksi internet untuk mengunduh model dan mengambil komentar.
- Kunci API dari proyek Google Cloud yang telah mengaktifkan YouTube Data API v3.
- Dependensi Python dalam [requirements.txt](requirements.txt). Pelatihan di Kaggle dijelaskan terpisah pada bagian [Training](#training).

### Setup

**1. Unduh kode dan pasang dependensi** melalui PowerShell.

```powershell
git clone https://github.com/sa4turn/analisis-komentar-youtube.git
cd analisis-komentar-youtube
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Siapkan konfigurasi lokal.** Perintah berikut mempertahankan berkas konfigurasi yang sudah ada.

```powershell
New-Item -ItemType Directory -Force -Path .streamlit | Out-Null
if (-not (Test-Path .streamlit/secrets.toml)) {
    New-Item -ItemType File -Path .streamlit/secrets.toml | Out-Null
}
notepad .streamlit/secrets.toml
```

Isi atau perbarui kedua nilai berikut, lalu simpan. Ganti nilai contoh kunci API dengan kunci milikmu.

```toml
MODEL_SOURCE = "nurainidwi/xlm-roberta-maudy-best"
YOUTUBE_API_KEY = "GANTI_DENGAN_API_KEY_KAMU_YAHHH"
```

Jangan unggah `.streamlit/secrets.toml` ke GitHub. Pastikan `.gitignore` memuat `.streamlit/secrets.toml` dan `.venv/` sebelum melakukan *commit*.

**3. Jalankan aplikasi.**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka *Local URL* yang muncul di terminal. Masukkan `https://youtu.be/r1DSH9AQXLU`, pilih **100 terbaru**, lalu klik **Analisis komentar**. Periksa judul video, jumlah komentar, distribusi sentimen dan bahasa, filter, serta unduhan CSV.

## Dataset Preparation

### Komentar YouTube Maudy Ayunda

| Atribut | Keterangan |
|---|---|
| Sumber primer | Komentar pada video [Mindfulness in the Age of Bad News](https://youtu.be/r1DSH9AQXLU) |
| Waktu pengumpulan | 18 Oktober 2026, pukul 21.23 WIB |
| Berkas | `dataset_fix.csv` · CSV · 7 kolom |
| Data awal | 8.617 baris, tanpa nilai hilang, ID ganda, atau komentar kosong |
| Data bersih | 8.423 komentar setelah pembersihan dan deduplikasi |
| Cakupan | Satu video pada waktu pengambilan. Notebook tidak menerapkan filter tambahan pada `comment_type`. |

### Download

[**Unduh dataset_fix.csv dari Google Drive**](https://drive.google.com/file/d/1GmdqvjIo-G5fIdZgUz5qKCHc55ABWdxG/view?usp=sharing)

Buka tautan di atas, pilih **Download**, lalu tambahkan `dataset_fix.csv` sebagai *Input* di Kaggle. Gunakan berkas ini untuk mereproduksi eksperimen. Mengambil ulang komentar dari video sumber dapat menghasilkan data berbeda karena komentar dapat ditambahkan, diubah, atau dihapus.

### Struktur data

| Kolom | Isi |
|---|---|
| `comment_id` | Identitas unik komentar |
| `comment` | Teks asli komentar |
| `published_at` | Waktu publikasi |
| `updated_at` | Waktu pembaruan terakhir |
| `like_count` | Jumlah tanda suka |
| `reply_count` | Jumlah balasan |
| `comment_type` | Jenis komentar yang tercatat saat pengambilan |

**Contoh isi kolom `comment`** dari Tabel 12 laporan kelompok, disingkat sebagaimana ditampilkan dalam laporan.

- “Gampang buat mindfulness & stoic klo lu bangun...”
- “Ceritanya mau nasehatin orang, tapi kayanya di...”

### Pembersihan dan distribusi data

1. Periksa nilai kosong, rapikan spasi, dan cek keunikan `comment_id`. Sebelum normalisasi terdapat 138 duplikasi teks mentah.
2. Terapkan normalisasi Unicode NFKC, ubah emoji menjadi deskripsi teks, hapus URL dan *mention*, serta pertahankan kata dalam tagar. Seragamkan huruf, karakter berulang, dan bentuk informal seperti “gak” menjadi “tidak”. Pertahankan negasi dan konteks dengan melewatkan *stemming* serta penghapusan *stopword*.
3. Buang `clean_text` kosong dan pertahankan kemunculan pertama setiap teks hasil normalisasi. Kedua langkah ini menghapus **194 baris** secara keseluruhan.

| Pseudo-label CardiffNLP | Komentar | Persentase |
|---|---:|---:|
| Negatif | 5.753 | 68,30% |
| Netral | 1.001 | 11,88% |
| Positif | 1.669 | 19,81% |
| **Total** | **8.423** | **100%** |

Distribusi bahasa mencakup 4.260 komentar Indonesia, 2.893 campuran, 991 Inggris, dan 279 tidak terdeteksi. Persentase per kelas dibulatkan secara terpisah.

## Training

### Menjalankan eksperimen di Kaggle

1. Impor [notebook penelitian](notebooks/penelitian.ipynb) ke Kaggle. Tambahkan `dataset_fix.csv` sebagai *Input* dan sesuaikan lokasi berkas di sel pembacaan data.
2. Aktifkan akses internet untuk mengambil [checkpoint awal CardiffNLP](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual). Eksperimen kelompok menggunakan GPU NVIDIA Tesla T4 dengan FP16.
3. Jalankan sel secara berurutan melalui **Run All**. Periksa jumlah komentar setelah pembersihan, distribusi *pseudo-label*, dan pembagian data sebelum membandingkan kedua eksperimen.
4. Simpan model dan tokenizer setiap eksperimen secara terpisah. Untuk aplikasi, gunakan artefak **Weighted** yang tersedia di [nurainidwi/xlm-roberta-maudy-best](https://huggingface.co/nurainidwi/xlm-roberta-maudy-best/tree/main).

### Pembagian data

Pembagian terstratifikasi menjaga proporsi ketiga kelas pada setiap subset.

| Subset | Jumlah | Proporsi target | Fungsi |
|---|---:|---:|---|
| Latih | 6.738 | 80% | Pelatihan model dan perhitungan bobot kelas |
| Validasi | 842 | 10% | Pemantauan performa tiap epoch |
| Uji | 843 | 10% | Perbandingan akhir kedua model |

### Konfigurasi eksperimen

Kedua eksperimen dimulai dari `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`. Baseline menggunakan *cross-entropy* standar. Weighted menggunakan *weighted cross-entropy* dengan bobot yang dihitung hanya dari data latih.

| Kelas | Contoh latih | Bobot Weighted |
|---|---:|---:|
| Negatif | 4.602 | 0,4880 |
| Netral | 801 | 2,8040 |
| Positif | 1.335 | 1,6824 |

| Parameter | Nilai |
|---|---|
| Arsitektur | XLM-RoBERTa, 12 lapisan, ukuran tersembunyi 768, 12 kepala atensi |
| Tokenisasi | Maksimum 128 token, *truncation* dan *dynamic padding* |
| Learning rate | `2e-5` |
| Batch | Latih 8, evaluasi 16, akumulasi gradien 2, batch latih efektif 16 |
| Optimizer dan scheduler | AdamW, penjadwalan linear, *weight decay* 0,01, *warmup* 0 |
| Random seed | 42 |
| Evaluasi | Tiap epoch, dengan target pemilihan checkpoint berdasarkan *macro-F1* validasi |
| Durasi | 5 epoch untuk masing-masing eksperimen |

**Catatan reproduksi.** Konfigurasi menetapkan *early stopping* dengan `patience=2`. Pada sesi yang dilaporkan, callback tidak menemukan `eval_macro_f1` sehingga penghentian dini tidak aktif. Kedua eksperimen berjalan hingga epoch kelima. Saat mengulang eksperimen, cek nama metrik pada log evaluasi sebelum mengandalkan callback tersebut.

## Results

### Perbandingan pada data uji

Angka tebal menunjukkan nilai tertinggi pada setiap baris. Kolom Weighted adalah model yang digunakan di aplikasi.

| Metrik | Baseline | Weighted |
|---|---:|---:|
| Accuracy | **90,87%** | 90,27% |
| Macro precision | **87,88%** | 84,81% |
| Macro recall | 83,89% | **86,49%** |
| Macro-F1 | 85,46% | **85,62%** |
| Weighted F1 | **90,69%** | 90,35% |
| Recall netral | 68,00% | **79,00%** |
| Prediksi sesuai pseudo-label | **766/843** | 761/843 |

**Mengapa memilih Weighted?** Kami memprioritaskan kemampuan mengenali setiap kelas. Pembobotan menaikkan *macro-F1* sebesar 0,16 poin persentase dan *macro recall* sebesar 2,60 poin. Pada kelas netral, *recall* naik 11 poin, tetapi *precision* turun dari 87,18% menjadi 75,96%. Baseline tetap unggul dalam akurasi keseluruhan.

### Confusion matrix

Baris menunjukkan *pseudo-label* CardiffNLP dan kolom menunjukkan prediksi model. Angka diagonal menghitung prediksi yang sesuai dengan *pseudo-label*.

| Baseline | Weighted |
|:---:|:---:|
| ![Baseline dengan 551 negatif, 68 netral dan 147 positif pada diagonal](assets/is794/baseline.png) | ![Weighted dengan 536 negatif, 79 netral dan 146 positif pada diagonal](assets/is794/weighted.png) |

<details>
<summary>Lihat precision, recall, dan F1 per kelas</summary>

| Model | Kelas | Precision | Recall | F1 | Jumlah uji |
|---|---|---:|---:|---:|---:|
| Baseline | Negatif | 93,87% | 95,66% | 94,75% | 576 |
| Baseline | Netral | 87,18% | 68,00% | 76,40% | 100 |
| Baseline | Positif | 82,58% | 88,02% | 85,22% | 167 |
| Weighted | Negatif | 95,04% | 93,06% | 94,04% | 576 |
| Weighted | Netral | 75,96% | 79,00% | 77,45% | 100 |
| Weighted | Positif | 83,43% | 87,43% | 85,38% | 167 |

</details>

### Error analysis

Weighted memprediksi netral pada 20 komentar berlabel negatif, dibandingkan 6 pada Baseline. Perubahan ini membantu menjelaskan penurunan *precision* netral. Secara keseluruhan, terdapat 77 prediksi Baseline dan 82 prediksi Weighted yang berbeda dari label acuan.

Pada cuplikan “Gampang buat mindfulness & stoic klo lu bangun...”, kedua model memprediksi positif, sementara CardiffNLP memberi label negatif. Ungkapan tersebut dapat dibaca sebagai sindiran. Konteks lengkap dan penilaian manusia diperlukan untuk menentukan sentimennya.

Checkpoint yang menghasilkan *pseudo-label* juga menjadi titik awal pelatihan. Untuk menguji generalisasi, langkah berikutnya adalah menilai komentar dari beberapa video dengan anotator independen dan mengukur kesepakatan antar-anotator.

### Contoh hasil aplikasi

![Dashboard Streamlit yang menampilkan distribusi sentimen dan bahasa pada 100 komentar utama](assets/is794/dashboard.png)

Gambar 8 dalam laporan memperlihatkan uji fungsi pada video *Podcast Keluarga Artis S2, Ep. 41*. Seluruh 100 komentar utama pada contoh ini lolos pembersihan. Dashboard menampilkan 58 positif, 34 negatif, dan 8 netral. Angka tersebut hanya menggambarkan sesi pada gambar. Evaluasi model dalam tabel di atas menggunakan 843 komentar uji dari video Maudy Ayunda.

## Deployment

**[Aplikasi Streamlit](https://oj8s8nthjbqgd7uwicdj5o.streamlit.app/)** menggunakan model **Weighted** yang disimpan dengan ID [`nurainidwi/xlm-roberta-maudy-best`](https://huggingface.co/nurainidwi/xlm-roberta-maudy-best). Nama repositori model tetap sama setelah pembaruan bobot.

Untuk menyiapkan deployment di Streamlit Community Cloud, pilih repositori `sa4turn/analisis-komentar-youtube`, cabang yang memuat aplikasi, dan `app.py` sebagai berkas utama. Gunakan Python 3.12. Masukkan `MODEL_SOURCE` dan `YOUTUBE_API_KEY` pada pengaturan *Secrets* sesuai bagian [Installation](#installation). Jika repositori model bersifat privat, tambahkan `HF_TOKEN` dengan akses baca.

Setelah memperbarui model pada ID yang sama, muat ulang aplikasi dengan cache model yang diperbarui. Bandingkan prediksi pada beberapa teks tetap dengan keluaran checkpoint Weighted lokal. Nama repositori saja tidak membuktikan versi bobot yang dimuat.

<details>
<summary>Opsi inferensi CPU dengan ONNX</summary>

Jika memori server terbatas, ekspor salinan lokal checkpoint Weighted melalui PowerShell dari direktori proyek. Sesuaikan kedua lokasi folder di bawah ini.

```powershell
.\.venv\Scripts\python.exe -m pip install onnx==1.18.0
.\.venv\Scripts\python.exe export_onnx.py D:/Model/xlm-roberta-maudy-best D:/Model/maudy-onnx
```

Simpan hasil ekspor di repositori model terpisah. Atur `MODEL_BACKEND = "onnx"`, `MODEL_MAX_LENGTH = 128`, serta `MODEL_SOURCE` sesuai ID repositori ONNX. Kuantisasi dapat mengubah skor dan label. Evaluasi kembali hasilnya sebelum menggunakan metrik penelitian untuk versi ONNX.

</details>

## Project Structure

| Lokasi | Fungsi |
|---|---|
| [app.py](app.py) | Antarmuka, kontrol analisis, dan tampilan hasil |
| [youtube.py](youtube.py) | Pengambilan komentar utama dan paginasi YouTube Data API |
| [analysis.py](analysis.py) | Pembersihan teks, deteksi bahasa, dan agregasi |
| [sentiment.py](sentiment.py) | Inferensi sentimen dengan PyTorch |
| [model_labels.py](model_labels.py) | Pemetaan indeks keluaran ke label sentimen |
| [export_onnx.py](export_onnx.py) dan [onnx_model.py](onnx_model.py) | Ekspor dan inferensi opsional dengan ONNX |
| [notebooks/penelitian.ipynb](notebooks/penelitian.ipynb) | Notebook penelitian dan pelatihan |
| [requirements.txt](requirements.txt) | Dependensi aplikasi |
| `.streamlit/secrets.toml` | Konfigurasi privat yang dibuat secara lokal |
| [assets/is794/](assets/is794/) | Dua confusion matrix dan contoh dashboard dari laporan |

## Citation

## 📝 Citation

If you find this project useful for your research or academic work, please cite it using the following BibTeX entry:

```bibtex
@techreport{spongebob2026xlmroberta,
  title       = {Analisis Sentimen Multibahasa Komentar YouTube Menggunakan {XLM-RoBERTa}: Studi Kasus Video Maudy Ayunda "Mindfulness in the Age of Bad News"},
  author      = {Lukito, Kayleen Arli and
                 Novianti, Nur Aini Dwi and
                 Andika, Laura Putri and
                 Lase, Deswanto and
                 Sitinjak, Kevin Sadrakh},
  institution = {Universitas Multimedia Nusantara},
  type        = {IS794 Deep Learning Final Project Report},
  year        = {2026},
  url         = {https://github.com/sa4turn/analisis-komentar-youtube}
}
```

## Acknowledgments

Kami mengucapkan terima kasih kepada dosen pengampu mata kuliah IS794 Deep Learning atas bimbingan, arahan, dan masukan selama pelaksanaan proyek ini. Kami juga menyampaikan terima kasih kepada para asisten laboratorium Muhammad Faiq Hakim Ulinnuha atas pendampingan dan bantuan teknis selama proses pembelajaran dan pengembangan proyek.

Apresiasi juga kami sampaikan kepada seluruh anggota Kelompok Spongebob atas kerja sama dan kontribusi dalam setiap tahapan penelitian, mulai dari pengumpulan data, pengembangan model, evaluasi, hingga implementasi aplikasi.

## Contact

**Kelompok Spongebob · IS794 A**  
## 📧 Contact

**Kelompok Spongebob – IS794 Deep Learning (Class A)**  
Information Systems Study Program  
Universitas Multimedia Nusantara

### Team Members
- Kayleen Arli Lukito
- Nur Aini Dwi Novianti
- Laura Putri Andika
- Deswanto Lase
- Kevin Sadrakh Sitinjak

For questions, feedback, or collaboration, please contact us through:

- **Email:** nur.aini@student.umn.ac.id
- **GitHub Issues:** [Submit an Issue](https://github.com/sa4turn/analisis-komentar-youtube/issues)
