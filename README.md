# 🧍 PostureGuard — Gerçek Zamanlı Duruş Analizi & Ergonomi Asistanı

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-00897B?style=for-the-badge&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/Lisans-MIT-green?style=for-the-badge)

**Masa başı çalışanlar için yapay zeka destekli duruş takip sistemi.**  
MediaPipe Pose Estimation + trigonometrik açı hesapları ile omuz, boyun ve sırt pozisyonunu anlık analiz eder.

</div>

---

## 🎯 Ne Yapar?

Kameradan tüm vücut iskeletini takip ederek üç kritik açıyı gerçek zamanlı olarak ölçer:

| Metrik | Yöntem | Sağlıklı Aralık |
|--------|--------|-----------------|
| **Boyun açısı** | Kulak→Omuz vektörü ile dikey eksen arasındaki açı | < 15° |
| **Sırt (gövde) açısı** | Kulak–Omuz–Kalça üç nokta açısı | > 160° |
| **Omuz asimetrisi** | Sol/sağ omuz Y koordinat farkı (normalize) | < 4% |

- ⏱️ **10 dakika** boyunca bozuk duruş → Windows bildirimi + sesli uyarı
- ☕ **50 dakika** çalışma → mola hatırlatıcı (20-20-20 kuralı)
- 🎯 **Kişiye özel kalibrasyon** — kendi "iyi duruş" referansını kaydet
- 📊 **Anlık skor grafiği** — oturum boyunca duruş kalitesi takibi

---

## 🖥️ Arayüz

```
┌─────────────────────────────────────────────────────────┐
│ 🧍 PostureGuard          ● Duruş İyi    [Başlat] [Kalibre]│
├──────────────────────────────┬──────────────────────────┤
│                              │  Duruş Skoru:  87 / 100  │
│    📹 Canlı Kamera           │  Boyun Açısı:   8.3°  ✓  │
│    (İskelet + Overlay)       │  Sırt Açısı:  171.2°  ✓  │
│                              │  Omuz Asim.:    1.2%  ✓  │
│                              │  Bozuk Duruş: 00:00      │
├──────────────────────────────┴──────────────────────────┤
│  📊 İstatistik  |  ⚙️ Ayarlar                           │
└─────────────────────────────────────────────────────────┘
```

---

## 🔧 Kurulum

### Gereksinimler
- Python 3.10+
- Webcam (veya IP kamera: DroidCam, EpocCam)

### Adımlar

```bash
# Repoyu klonla
git clone https://github.com/Ekoman/PostureGuard.git
cd PostureGuard

# Bağımlılıkları kur
pip install -r requirements.txt

# Uygulamayı başlat
python main.py
```

> **Not:** İlk çalıştırmada MediaPipe model dosyası (~30 MB) otomatik indirilir.

---

## 📦 Proje Yapısı

```
PostureGuard/
├── main.py              # Ana giriş – kamera thread + GUI entegrasyonu
├── pose_analyzer.py     # MediaPipe Tasks API, trigonometrik açı hesapları
├── posture_tracker.py   # Duruş state machine, uyarı sayacı, skor
├── alert_system.py      # Windows bildirimi (plyer) + pygame bip sesi
├── ui_overlay.py        # OpenCV overlay – panel, skor çubuğu, renk kodlama
├── dashboard.py         # CustomTkinter dark-mode GUI (3 sekme)
├── config.py            # Ayarlar & JSON kalıcılık (~/.posture_guard_config.json)
└── requirements.txt
```

---

## 🧮 Trigonometri

```
Boyun açısı:
  mid_ear    = (left_ear + right_ear) / 2
  mid_shoulder = (left_shoulder + right_shoulder) / 2
  angle = arccos( (mid_ear - mid_shoulder) · [0, -1] / |mid_ear - mid_shoulder| )

Sırt açısı (3-nokta):
  angle = arccos( BA · BC / (|BA| |BC|) )
  A = mid_ear,  B = mid_shoulder,  C = mid_hip
```

---

## ⚙️ Özelleştirme

Tüm eşikler uygulama içi **Ayarlar** sekmesinden kaydırıcıyla değiştirilebilir:

| Ayar | Varsayılan |
|------|------------|
| Boyun uyarı eşiği | 15° |
| Boyun bozuk eşiği | 25° |
| Sırt uyarı eşiği | 160° |
| Uyarı süresi | 10 dakika |
| Mola hatırlatıcı | 50 dakika |

---

## 📚 Kullanılan Kütüphaneler

| Kütüphane | Amaç |
|-----------|------|
| [MediaPipe](https://mediapipe.dev/) | Pose Estimation (33 landmark) |
| [OpenCV](https://opencv.org/) | Kamera yakalama & görüntü işleme |
| [CustomTkinter](https://customtkinter.tomschimansky.com/) | Modern dark-mode GUI |
| [Matplotlib](https://matplotlib.org/) | Gömülü skor grafiği |
| [plyer](https://plyer.readthedocs.io/) | Windows yerel bildirimleri |
| [pygame](https://pygame.org/) | Sesli uyarı |

---

## 🚀 Gelecek Özellikler

- [ ] Günlük/haftalık PDF rapor
- [ ] Çoklu kişi desteği
- [ ] Mobil companion app (Bluetooth uyarı)
- [ ] Oturma süresi ısı haritası

---

## 📄 Lisans

MIT License — özgürce kullanın, dağıtın, değiştirin.

---

<div align="center">
  <sub>Uzun vadeli meslek hastalıklarını önlemek için geliştirilmiştir. 🦴</sub>
</div>
