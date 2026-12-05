# Analisis sentimen multibahasa pada komentar YouTube Maudy Ayunda

Proyek Deep Learning IS794, Kelompok Spongebob, Kelas A. Penelitian mengkaji respons audiens pada video *Mindfulness in the Age of Bad News*. Dashboard Streamlit menerapkan alur pengolahan komentar pada video pilihan pengguna.

## Fitur dan kontribusi

- Masukkan link video YouTube untuk melihat judul video dan hasil analisis. Cakupan link dapat berupa 100, 500, 1.000 komentar terbaru atau seluruh komentar utama yang bisa diakses.
- Jumlah dan persentase sentimen negatif, netral, positif serta empat kategori bahasa. Penyebut setiap tabel adalah jumlah komentar utama unik setelah pembersihan.
- Grafik distribusi sentimen dan bahasa, daftar komentar yang dapat disaring per sentimen, skor model, serta unduhan CSV. Deteksi bahasa memakai teks asli sehingga normalisasi slang dan penerjemahan emoji tidak mengubah masukan ke detektor bahasa.

## Alur penelitian dan implementasi

Komentar utama dibersihkan dan dideduplikasi. Notebook memberi pseudo-label dengan CardiffNLP XLM-RoBERTa, kemudian membagi data secara stratifikasi, melakukan fine-tuning dan mengevaluasi model. Aplikasi memuat checkpoint pilihan untuk melakukan prediksi tanpa pelatihan ulang. Lingua mengklasifikasikan kata sebagai Indonesia atau Inggris. Jika kedua bahasa masing-masing mencapai 20% dari kata terklasifikasi, komentar diberi label campuran. Komentar terlalu pendek bisa masuk kategori tidak terdeteksi. Bahasa lain dapat keliru terklasifikasi.

## Instalasi dan penggunaan dari clone GitHub

Dengan Python 3.12 64-bit di Windows, buka PowerShell di folder berisi app.py.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .streamlit/secrets.example.toml .streamlit/secrets.toml
notepad .streamlit/secrets.toml
```

Isi MODEL_SOURCE dengan ID model Hugging Face atau path folder lokal yang berisi model.safetensors, config.json dan tokenizer, misalnya `MODEL_SOURCE = "D:/Model/xlm_roberta_maudy_best"`. Untuk input URL, aktifkan YouTube Data API v3 di Google Cloud dan isi YOUTUBE_API_KEY pada file yang sama. Mulai Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka Local URL pada terminal. Masukkan link video publik dengan komentar aktif, pilih **100 terbaru**, kemudian **Analisis komentar**. Untuk paket Windows yang menyertakan launcher, ikuti MULAI-DI-SINI.txt di luar folder repo.

## Dataset

Sumber komentar adalah [video YouTube Maudy Ayunda](https://www.youtube.com/watch?v=r1DSH9AQXLU). Snapshot penelitian berupa dataset_fix.csv dengan 8.617 baris awal dan 8.423 komentar bersih. Kolomnya adalah comment_id, comment, published_at, updated_at, like_count, reply_count, dan comment_type. Dataset penelitian ada di ZIP presentasi kelompok. Untuk dokumentasi mata kuliah, kelompok perlu melengkapi metode pengumpulan asli dan tautan berbagi dataset yang disetujui.

## Training

Buka notebooks/penelitian.ipynb di Kaggle, tambahkan dataset_fix.csv sebagai Input, aktifkan internet untuk mengambil checkpoint dan gunakan GPU jika tersedia. Jalankan sel berurutan. Model awal adalah cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual. Notebook menggunakan 6.738 komentar latih, 842 validasi dan 843 uji. Learning rate 2e-5, batch latih 8, akumulasi gradien 2, maksimum 5 epoch dan early stopping patience 2. Checkpoint dipilih berdasarkan macro-F1 validasi. Model dan tokenizer disimpan di xlm_roberta_maudy_best. Dashboard menggunakan maksimum 128 token untuk checkpoint kelompok.

## Hasil penelitian

| Ukuran pada data uji | Hasil |
| --- | ---: |
| Prediksi sesuai pseudo-label | 766 dari 843 |
| Akurasi terhadap pseudo-label | 90,87% |
| Macro-F1 | 85,46% |
| Recall kelas netral | 68,00% |

Pada 8.423 komentar bersih, model awal menghasilkan 5.753 pseudo-label negatif, 1.001 netral, dan 1.669 positif. Deteksi bahasa menghasilkan 4.260 Indonesia, 991 Inggris, 2.893 campuran, dan 279 tidak terdeteksi. Evaluasi mengukur kesesuaian dengan pseudo-label otomatis. Validasi terhadap anotasi manusia masih terbuka.

## Struktur proyek

| Berkas | Peran |
| --- | --- |
| app.py | Halaman Streamlit, kontrol analisis dan ringkasan hasil |
| youtube.py | Pengambilan komentar utama dan paginasi YouTube Data API |
| analysis.py | Pembersihan teks, deteksi bahasa dan agregasi |
| sentiment.py, model_labels.py | Inferensi PyTorch dan pemetaan label |
| onnx_model.py, export_onnx.py | Pilihan inferensi CPU dengan bobot terkuantisasi |
| notebooks/penelitian.ipynb | Metode dan kode pelatihan kelompok |
| requirements.txt, .streamlit/ | Dependensi, tema dan contoh Secrets |

## Deployment

Unggah kode ke GitHub dan simpan empat file model serta tokenizer pada akar repo Hugging Face Model. Pada Streamlit Community Cloud, pilih repo GitHub, branch aktif dan app.py. Gunakan Python 3.12. Isi MODEL_SOURCE dan YOUTUBE_API_KEY melalui Advanced settings → Secrets. Bila repo model privat, isi juga HF_TOKEN dengan hak baca. Uji satu URL video setelah deploy dan periksa judul video, grafik, serta filter komentar. Tautan aplikasi dapat ditambahkan setelah deployment berhasil.

Jika RAM server terbatas, ekspor checkpoint di laptop dari folder repo dengan perintah berikut. Sediakan beberapa GB ruang kosong.

```powershell
.\.venv\Scripts\python.exe -m pip install onnx==1.18.0
.\.venv\Scripts\python.exe export_onnx.py D:/Model/xlm_roberta_maudy_best D:/Model/maudy-onnx
```

Unggah isi folder ekspor ke repo model tersendiri. Isi MODEL_BACKEND = "onnx", MODEL_SOURCE dengan ID repo hasil ekspor dan MODEL_MAX_LENGTH = 128. Kuantisasi dapat mengubah skor dan sebagian label.

## Acknowledgments

Terima kasih kepada Big Data Lab, Information Systems Study Program, Universitas Multimedia Nusantara (UMN), dan CardiffNLP selaku penyedia checkpoint awal.

## Kontak, rujukan dan lisensi

Pertanyaan untuk Kelompok Spongebob dapat disampaikan melalui GitHub Issues jika diaktifkan. Rujukan model tersedia di [kartu model CardiffNLP](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual). Lisensi kode kelompok belum ditentukan.
