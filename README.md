# VectorBench

Tool benchmark beberapa vector database untuk kecepatan dan akurasi retrieval.

> Status: **Blueprint** — belum ada kode.

## Ringkasan

CLI + dashboard yang menjalankan query set yang sama ke beberapa vector DB (Qdrant, Chroma,
pgvector) dan membandingkan recall@k, latency, dan resource usage — buat bantu keputusan
"vector DB mana yang cocok untuk use-case gue" berdasarkan data, bukan hype.

## Fitur utama

- **Dataset loader**: pakai dataset publik (subset MTEB) atau dataset custom user
- **Adapter per vector DB**: interface seragam buat insert/query ke tiap backend
- **Metrics**: recall@k, query latency (p50/p95), index build time, memory footprint
- **Report generator**: hasil dibandingkan dalam tabel/chart, exportable
- **Reproducibility**: semua run pakai seed & config yang sama, hasil bisa direplikasi

## Arsitektur

```
Dataset → Embed (sekali) → Load ke tiap adapter DB
  → Run query set → Collect metrics → Report
```

## Stack (free-tier)

| Layer | Komponen |
|---|---|
| Bahasa | Python |
| Vector DB | Qdrant, Chroma, pgvector (self-host Docker) |
| Embedding | sentence-transformers (lokal) |
| Report | Streamlit / matplotlib |

## Roadmap

| # | Milestone |
|---|---|
| M0 | Adapter Chroma + Qdrant, dataset kecil |
| M1 | Tambah pgvector, metrics recall@k |
| M2 | Latency & resource tracking |
| M3 | Report dashboard |
| M4 | Tambah 1-2 vector DB lagi + dataset lebih besar |

## Catatan

Tujuan tool ini bantu keputusan berbasis data, bukan mendeklarasikan "pemenang" mutlak —
tiap vector DB punya use-case dan tradeoff yang berbeda, laporkan itu apa adanya.
