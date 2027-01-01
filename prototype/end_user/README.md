# FashionLab Shop
1. Jalankan `1_SIAPKAN_MODEL.bat` (sekali saja), isi path checkpoint Recent180. Argumennya memang bernama `--recent90`, tapi bisa diisi checkpoint apa pun dengan format sama.
2. Jalankan `2_JALANKAN.bat`, lalu buka http://localhost:8600

Folder TA selain `E:\TA`: ubah di `config.json` dan `1_SIAPKAN_MODEL.bat`.
`knn_weight: 5` berarti bobot prior KNN = 5; `tail: 6` = 6 produk unik terakhir. Konteks season/activity (Es, Ea, weights) harus sama dengan V5 original.
Nama file checkpoint harus mengandung "180". Foto dibaca dari folder images H&M lokal.
