# VectorBench — instruksi untuk AI coding agent

Baca `README.md` dulu untuk konteks produk (fitur, arsitektur, stack, roadmap).

## Status saat ini

Repo masih **kosong / tahap blueprint**. Kalau diminta "bantu bangun sistemnya" tanpa
instruksi spesifik, mulai dari milestone paling awal yang belum selesai di tabel Roadmap
README (urutan M0 → M4, jangan loncat).

## Prinsip kerja

- **Satu milestone dalam satu waktu**, hasil akhir tiap milestone harus bisa dijalankan.
- **Adapter interface harus seragam.** Setiap vector DB baru yang ditambahkan wajib
  mengikuti interface yang sama supaya perbandingan tetap adil (apple-to-apple).
- **Reproducibility di atas segalanya.** Seed, config, dan dataset version harus tercatat
  di tiap run — hasil benchmark tanpa reproducibility tidak punya nilai.
- **Jangan bias ke satu vendor.** Laporkan tradeoff apa adanya, jangan framing hasil
  seolah ada "pemenang mutlak".
- **Ikuti stack yang sudah dipilih** di README kecuali user minta ganti secara eksplisit.
- **Bahasa**: kode dan commit message dalam Bahasa Inggris; dokumentasi produk dalam
  Bahasa Indonesia.

## Kalau diminta ubah arsitektur

Blueprint adalah rencana awal, bukan aturan mati. Kalau ada alasan teknis kuat untuk beda
pendekatan, jelaskan tradeoff-nya ke user dulu sebelum mengubah.
