# AI Vision Detector

## Menjalankan di PC
```bash
python -m http.server 8000
```
Buka `http://localhost:8000`, lalu izinkan kamera.

## Menjalankan di HP
Browser HP hanya mengizinkan kamera lewat **HTTPS**. Unggah folder ini ke GitHub Pages, Netlify, atau Vercel, lalu buka tautannya di HP.
Alamat seperti `http://192.168.x.x:8000` tidak akan bisa membuka kamera.

Internet diperlukan untuk memuat library dan model AI.

## Catatan
- Gender adalah perkiraan dari tampilan wajah, bukan identitas, dan bisa salah. Beri tahu orang yang direkam.
- Penghitungan jari paling akurat jika telapak menghadap kamera.
- Maksimal 2 tangan.
