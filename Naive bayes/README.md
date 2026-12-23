# Spam Email Detector — Vercel

## Perbaikan yang dilakukan
- Frontend sekarang memanggil endpoint `/api/predict`, bukan `/predict`.
- Backend FastAPI diletakkan di `api/index.py` agar dikenali sebagai Vercel Python Function.
- File `model_spam.pth` disertakan ke function melalui `vercel.json`.

## Struktur
- `public/index.html` — halaman aplikasi
- `api/index.py` — API FastAPI untuk prediksi
- `model_spam.pth` — model PyTorch
- `requirements.txt` — dependensi
- `vercel.json` — konfigurasi file model

## Deploy
1. Upload isi folder ini ke repository GitHub (pastikan `api`, `public`, `model_spam.pth`, `requirements.txt`, dan `vercel.json` berada di root repository).
2. Di Vercel, buka Project Settings → General → Root Directory dan pastikan mengarah ke folder yang berisi file-file tersebut. Jika repository hanya berisi folder project di dalamnya, pilih folder `SpamEmailDetector_Vercel_Fix` sebagai Root Directory.
3. Deploy ulang (Redeploy) dari Vercel.
4. Tes `https://DOMAIN-ANDA.vercel.app/api/` — harus mengembalikan JSON `{"status":"ok", ...}`.
5. Tes `https://DOMAIN-ANDA.vercel.app/api/health`.
6. Buka halaman utama dan coba prediksi email.

## Catatan penting
PyTorch memiliki ukuran dependensi besar. Jika proses build Vercel gagal karena ukuran function, waktu build, atau memori, gunakan Render/Railway untuk backend FastAPI dan Vercel hanya untuk frontend. Dalam skenario itu, frontend perlu diarahkan ke URL backend Render.
