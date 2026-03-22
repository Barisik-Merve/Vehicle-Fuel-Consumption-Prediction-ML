# Araç Yakıt Tüketimi Tahmin Projesi (Yapay Sinir Ağları)

Bu proje, bir aracın teknik özelliklerine (silindir, beygir gücü, ağırlık vb.) dayanarak yakıt tüketimini (L/100km ve MPG) tahmin eden bir Yapay Sinir Ağı (YSA) uygulamasıdır.

## 📁 Proje Yapısı

* `src/`: Model eğitimi ve veri işleme kodları.
  * `generate_data.py`: Sentetik veri üretir.
  * `train.py`: YSA modelini eğitir.
  * `model.py`: Model mimarisini tanımlar (MLPRegressor).
* `web/`: Web arayüzü kodları.
  * `app.py`: Flask sunucusu.
  * `templates/index.html`: Modern kullanıcı arayüzü.
  * `static/style.css`: Tasarım dosyaları.
* `data/`: Veri setleri.
* `models/`: Eğitilmiş model dosyaları (`model.pkl`, `scaler.pkl`).

## 🚀 Nasıl Çalıştırılır?

### 1. Hazırlık

Gerekli kütüphanelerin yüklü olduğundan emin olun:

```bash
pip install pandas scikit-learn flask
```

### 2. Modeli Eğitme (İsteğe Bağlı)

Model halihazırda eğitilmiştir ancak yeniden eğitmek isterseniz:

```bash
python src/train.py
```

### 3. Uygulamayı Başlatma

Uygulamayı başlatmak için ana dizinde şu komutu çalıştırın:

```bash
python web/app.py
```

Veya Windows kullanıyorsanız `run_app.bat` dosyasına çift tıklayın.

Tarayıcınızda: **<http://127.0.0.1:5000>**

## 🧠 Model Bilgisi

* **Algoritma**: Multi-Layer Perceptron (MLP) Regressor (Scikit-Learn).
* **Girdi**: 7 Özellik (Silindir, Hacim, Beygir, Ağırlık, İvme, Yıl, Menşei).
* **Çıktı**: Tahmini Yakıt Tüketimi.

## ✨ Arayüz

Modern "Glassmorphism" tasarım dili kullanılarak hazırlanmıştır. Sonuçlar anlık olarak ekrana yansıtılır.
