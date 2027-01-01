# Context-Aware Bayesian Personalized Ranking for Fashion Recommendation

Repository kode penelitian Tugas Akhir — Adelina Vivian Magdiel (103052300059), S1 Sains Data, Telkom University. Versi revisi akhir menggunakan anggaran pelatihan 13 epoch.

## Metodologi
Matrix Factorization (MF) merupakan model dasar, sedangkan Bayesian Personalized Ranking (BPR) merupakan metode optimasi pemeringkatan. Pengembangan CA-BPR mengintegrasikan konteks season dan activity, pembobotan temporal dan prior Item-KNN.

| Model | Konfigurasi |
|---|---|
| M1 | MF-BPR (Baseline) |
| M2 | CA-BPR (Season + Activity) |
| M3 | CA-BPR Recent180 |
| M4 | CA-BPR + KNN5 |
| M5 | CA-BPR Recent180 + KNN5 |
| M6 | CA-BPR Recent180 + KNN5 + Tail-6 |

KNN5 adalah bobot fusi skor, bukan jumlah tetangga. M4 dan M5 menggunakan Spread-12; M6 menggunakan hingga enam produk unik terbaru.

## Hasil utama
| Evaluasi | MF-BPR NDCG@10 | M6 NDCG@10 | Peningkatan relatif |
|---|---:|---:|---:|
| MAIN (5.000 pengguna) | 0.005778 | 0.008889 | 53.84% |
| Full Validation (324.826 pengguna) | 0.005445 | 0.009215 | 69.25% |

Hasil merupakan evaluasi offline temporal; bukan blind holdout independen atau bukti efektivitas dalam penggunaan nyata. Ablation dilakukan pada tahap inferensi tanpa pelatihan ulang.

## Struktur repository
- `notebooks/01_data_preparation`: pengolahan data, label konteks dan EDA.
- `notebooks/00_foundation`: eksperimen pendukung untuk membentuk cache, checkpoint awal, graph dan data validasi; bukan konfigurasi model akhir.
- `notebooks/02_model_training`: eksperimen final M1–M6.
- `notebooks/03_evaluation`: full validation, ablation, backtest, sensitivitas dan analisis Bab IV.
- `results`: hasil eksperimen yang disertakan.
- `prototype/developer/FashionLab_MAIN`: dashboard pengembang.
- `prototype/end_user`: prototype pengguna akhir.

## Persiapan lingkungan
Gunakan Python dengan versi yang kompatibel dengan NumPy dan Numba. Instal `pip install -r requirements.txt` dalam virtual environment. Versi paket eksperimen asli belum dikunci.

Dataset: [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data). Dataset, gambar, checkpoint dan cache tidak disertakan. Perhatikan ketentuan akses dan penggunaan dataset. Notebook pengolahan data juga merujuk sumber Hugging Face.

## Urutan reproduksi (panduan)
1. Jalankan `dataset_TA.ipynb` untuk persiapan data dan konteks, kemudian `EDA_TA.ipynb` untuk analisis eksploratif. Sesuaikan path Colab dan simpan data pada `E:\TA\dataset\data` atau ubah konfigurasi lokal secara konsisten.
2. Pada `00_foundation`, jalankan `CABPR_GLOBAL_TEMPORAL_V4`, `CABPR_GLOBAL_TEMPORAL_V5_CONTEXT_NEG_SAMPLING`, `CABPR_V5_KNN_RETRIEVAL_TRAIN_ONLY`, `CABPR_VALIDASI_TEMPORAL_STANDALONE`, lalu `RQ1_MF_BPR_vs_CA_BPR_Epoch_Setara`. Periksa output dan signature aset sebelum melanjutkan.
3. Pada `02_model_training`, jalankan `MF_BPR_Early_Stopping_vs_Epoch9`, `M2_CA_BPR_Joint_Epoch13`, `M3_Grid_8_Kombinasi_Uniform_Epoch13`, `M4_Fusi_KNN_M5_Recent180_Epoch13`, lalu `M6_Tail_Recent180_KNN5_Epoch13`.
4. Jalankan notebook evaluasi setelah aset model tersedia; jalankan analisis Bab IV setelah hasil evaluasi tersedia. Periksa path dan dependency setiap notebook.

Notebook mempertahankan path dan penamaan teknis eksperimen asli. Panduan ini belum diuji end-to-end pada lingkungan bersih. Signature cache dan checkpoint harus cocok dengan konfigurasi eksperimen; jangan mengganti aset secara sembarang.

## Prototype
Developer: ikuti `prototype/developer/FashionLab_MAIN/README_MULAI_DI_SINI.md`. Jalankan BAT persiapan sesuai dokumentasi dan buka localhost:8502 (atau port lain jika bentrok). MAIN dan FULL membutuhkan aset evaluasi lokal, termasuk cohort dan hasil per pengguna yang tidak dipublikasikan. Free Context adalah simulasi tanpa ground truth.

End user: ikuti `prototype/end_user/README.md`. Jalankan `1_SIAPKAN_MODEL.bat`, pilih checkpoint Recent180 final, lalu `2_JALANKAN.bat` dan buka localhost:8600. Sesuaikan `config.json` dan path gambar lokal.

Checkpoint Recent180 yang digunakan pada lingkungan penelitian: `E:\TA\M3_GRID_E13\a5f7d64d6796a40796\R180_S50_M35.npz`.

Kedua prototype merupakan demonstrasi implementasi, bukan hasil usability testing. Kesetaraan numerik terhadap seluruh hasil offline belum diverifikasi pada lingkungan baru.
