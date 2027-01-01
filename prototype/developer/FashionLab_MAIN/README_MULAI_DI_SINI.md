# FashionLab Developer — Epoch 13
Extract folder baru ke E:\TA. Jangan timpa prototype pengguna akhir.
1. Jalankan 1_JALANKAN_FASHIONLAB.bat untuk membuat virtual environment. Tutup server (Ctrl+C) setelah siap.
2. Jalankan 2_SIAPKAN_FREE_CONTEXT.bat, masukkan E:\TA. Ini export checkpoint, bukan training. Semua mode memerlukan export baru. Jangan gunakan models_export lama.
3. Jalankan kembali 1_JALANKAN_FASHIONLAB.bat (port 8502).

M1/M2 diambil dari protocol M2_JOINT_E13 yang cocok dengan selection terkunci; M3 dari M3_GRID_E13/a5f7d64d6796a40796/R180_S50_M35.npz. Graph tetap sama. Jika chronology berada di lokasi lain, jalankan `.venv\Scripts\python.exe prepare_assets.py --root E:\TA --train-day PATH`.
MAIN dan FULL memakai cohort dan NDCG M6 hasil CSV epoch13, tetapi menghitung ulang ranking per user-month dengan checkpoint lokal. NDCG M6 dibandingkan dengan hasil offline dan perbedaan diberi warning. Tidak diklaim replay ranking eksak. Free Context tanpa ground truth. Tabel agregat dari CSV eksperimen, coverage10 berupa proporsi, bukan persen. M1 exposure main tidak tersedia di CSV perbandingan M1/M2 sehingga kosong.
Checkpoint, prepared cache, chronology dan foto tidak disertakan. Tes sintetis tidak membuktikan parity numerik pada data H&M asli.
