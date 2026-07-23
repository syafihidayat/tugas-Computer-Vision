# OCR Plat Nomor Kendaraan Indonesia Berbasis Visual Language Model (VLM)

## Deskripsi
Proyek ini bertujuan untuk mengenali teks pada plat nomor kendaraan Indonesia dengan memanfaatkan Visual Language Model (VLM) yang dijalankan secara lokal lewat LM Studio dan dipanggil dari Python.

Model yang dipakai:
- llava-llama-3-8b-v1_1
- Local Server milik LM Studio

Untuk mengukur seberapa akurat hasil bacaan model, digunakan metrik Character Error Rate (CER).

---

## Dataset
Dataset yang dipakai pada proyek ini:

**Indonesian License Plate Recognition Dataset**
https://www.kaggle.com/datasets/juanthomaswijaya/indonesian-license-plate-dataset

Susunan foldernya seperti berikut:

```text
Indonesian License Plate Recognition Dataset/
│
├── images/
│   ├── train
│   ├── val
│   └── test
│
└── labels/
    ├── train
    ├── val
    └── test
```

---

## Yang Perlu Disiapkan

### Pasang LM Studio
Unduh aplikasinya di:
https://lmstudio.ai/

Setelah terpasang, muat model berikut:
- llava-llama-3-8b-v1_1

Lalu nyalakan servernya lewat:
**Developer → Start Server**

Endpoint bawaannya:
```text
http://localhost:1234/v1
```

---

## Cara Instalasi

Clone dulu repository-nya:
```bash
git clone https://github.com/USERNAME/license-plate-ocr-vlm.git
cd license-plate-ocr-vlm
```

Lalu pasang seluruh dependency yang dibutuhkan:
```bash
pip install -r requirements.txt
```

---

## Cara Menjalankan

Sebelum menjalankan, pastikan dulu:
- LM Studio sudah aktif
- Model sudah termuat (loaded)
- Server dalam kondisi menyala

Setelah itu, jalankan:
```bash
python ocr.py
```

---

## Hasil Keluaran Program

Program ini akan menghasilkan sebuah file:
```text
ocr_results.csv
```

Dengan format kolom sebagai berikut:
```text
image,ground_truth,prediction,CER_score
```

Contoh isinya:
```text
image,ground_truth,prediction,CER_score
test001_1.jpg,B9140BCD,B9140BCD,0.0
test002_1.jpg,BG1352AE,BCG1352AE,0.125
test003_2.jpg,B1995JVK,B1995JVKG,0.125
```

---

## Tentang Character Error Rate (CER)

CER dihitung dengan rumus:
```text
CER = (S + D + I) / N
```

Keterangan:
- S = jumlah substitusi karakter
- D = jumlah penghapusan (deletion) karakter
- I = jumlah penyisipan (insertion) karakter
- N = total karakter pada ground truth

Perhitungan ini memakai library berikut:
```python
from jiwer import cer
```

---

## Ringkasan Hasil Pengujian

Total data yang diuji:
Lebih dari 100 gambar plat nomor.

Beberapa contoh hasilnya:
```text
Ground Truth    Prediction    CER
B9140BCD        B9140BCD      0.0
BG1352AE        BCG1352AE     0.125
B1995JVK        B1995JVKG     0.125
```

Secara umum, model cukup baik dalam mengenali sebagian besar plat nomor. Meski begitu, masih ada beberapa kesalahan yang muncul, baik berupa karakter yang tersisip (insertion), karakter yang hilang (deletion), maupun karakter yang salah dikenali (substitution) pada sejumlah sampel uji.
