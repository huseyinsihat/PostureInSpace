# TEKNOFEST 2026 - AI in Aviation Competition / Havacılıkta Yapay Zeka Yarışması

[🇹🇷 Türkçe](#turkish) | [🇬🇧 English](#english)

---

<a name="english"></a>
## 🇬🇧 English Version

### 🎯 Project Goal
Maximize environmental awareness and operational safety of autonomous aerial vehicles during crisis situations such as adverse weather conditions, communication disruptions, and GPS outages through visual assistants.

### 📊 Task Distribution and Point Weights

| Task | Description | Points | Strategic Priority |
|------|-------------|--------|-------------------|
| **Task 1** | Object Detection + Landing/Motion Status | 25% | ⭐⭐⭐ |
| **Task 2** | Visual Odometry during GPS Outage | **40%** | ⭐⭐⭐⭐⭐ |
| **Task 3** | Dynamic Reference Object Matching | 25% | ⭐⭐⭐⭐ |
| Report + Presentation | Documentation | 10% | ⭐⭐ |

**🚨 CRITICAL NOTE:** It's very difficult to win without excelling in Task 2 with its 40% weight!

### 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────┐
│           YOLO-Based Perception Backbone            │
│     (Person, Vehicle, UAP, UAI Detection)          │
└───────────────┬─────────────────────────────────────┘
                │
        ┌───────┴───────┐
        │               │
┌───────▼──────┐  ┌────▼──────────┐
│ Landing Head │  │  Motion Head  │
│ (Landing)    │  │  (Movement)   │
└──────────────┘  └───────────────┘
        │               │
        └───────┬───────┘
                │
        ┌───────▼────────────┐
        │  Visual Odometry   │
        │   (GPS Outage)     │
        └────────────────────┘
```

### 🛠️ Technology Stack

**Core Libraries:**
- PyTorch (training and experimentation)
- Ultralytics YOLO (YOLOv8/YOLO11/YOLO26)
- OpenCV (preprocessing, optical flow, VO)
- ONNX Runtime (low latency deployment)
- TensorRT (NVIDIA optimization)

**Task-2 Visual Odometry:**
- OpenCV VO + RANSAC (classical, fast, reliable)
- TartanVO (optional learning-based alternative)

**Task-3 Matching:**
- DINOv2/CLIP (global descriptors)
- LightGlue (local matching)
- SuperPoint/SIFT (feature detection)

### 📁 Project Structure
```
ihayz/
├── README.md                    # This file (main entry)
├── src/
│   ├── task1_detection/        # Object detection
│   │   ├── yolo_detector.py
│   │   ├── landing_status.py
│   │   └── motion_tracker.py
│   ├── task2_odometry/         # Visual odometry
│   │   ├── visual_odometry.py
│   │   └── gps_fusion.py
│   ├── task3_matching/         # Object matching
│   │   ├── global_descriptor.py
│   │   ├── local_matcher.py
│   │   └── zero_shot_tracker.py
│   └── utils/
│       ├── json_handler.py
│       ├── metrics.py
│       ├── competition_schema.py
│       └── submission_guard.py
├── models/                      # Trained models
├── data/                        # Datasets
├── tests/                       # Test files
├── configs/                     # Configuration
└── requirements.txt             # Dependencies
```

### 🚀 Quick Start

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 📝 Basic Usage
```python
from src.main import TeknoFestSystem

# Initialize system
system = TeknoFestSystem(
    detection_model="yolo26n.pt",
    vo_method="opencv",
    matching_model="dinov2"
)

# Process frame
results = system.process_frame(
    image=frame,
    gps_health=health_status,
    reference_translation=(x, y, z)
)

# Get JSON output
json_output = system.to_json(results)
```

### 🏆 Strategy Summary

> **"Fit for purpose, simple but correct"**

1. **60% effort on Task 2** (highest point weight)
2. **Zero errors on Task 1** (mechanize the rules)
3. **Robustness on Task 3** (cross-modality resilience)
4. **Documentation quality** (good structure for report)

---

<a name="turkish"></a>
## 🇹🇷 Türkçe Versiyon

### 🎯 Proje Hedefi
Otonom hava araçlarının olumsuz hava koşulları, iletişim kopuklukları ve GPS kesintileri gibi kriz anlarında çevresel farkındalıklarını ve operasyonel güvenliklerini görsel asistanlar aracılığıyla maksimize etmek.

## 📊 Görev Dağılımı ve Puan Ağırlıkları

| Görev | Açıklama | Puan | Stratejik Öncelik |
|-------|----------|------|-------------------|
| **Görev 1** | Nesne Tespiti + İniş/Hareket Durumu | %25 | ⭐⭐⭐ |
| **Görev 2** | GPS Kesintisinde Görsel Odometri | **%40** | ⭐⭐⭐⭐⭐ |
| **Görev 3** | Dinamik Referans Nesne Eşleme | %25 | ⭐⭐⭐⭐ |
| Rapor + Sunum | Dokümantasyon | %10 | ⭐⭐ |

**🚨 KRİTİK NOT:** Görev 2'de %40 puanla fark açmadan birinciliğe ulaşmak çok zor!

## 🏗️ Sistem Mimarisi

### Tek Çatı Yaklaşımı
```
┌─────────────────────────────────────────────────────┐
│           YOLO Tabanlı Algı Omurgası                │
│        (İnsan, Taşıt, UAP, UAİ Tespiti)           │
└───────────────┬─────────────────────────────────────┘
                │
        ┌───────┴───────┐
        │               │
┌───────▼──────┐  ┌────▼──────────┐
│ Landing Head │  │  Motion Head  │
│ (İniş Durum) │  │ (Hareket Dur) │
└──────────────┘  └───────────────┘
        │               │
        └───────┬───────┘
                │
        ┌───────▼────────────┐
        │  Visual Odometry   │
        │  (GPS Kesintisi)   │
        └────────────────────┘
```

## 📋 Görevler ve Teknik Detaylar

### 🎯 Görev 1: Nesne Tespiti ve Durumsal Çıkarım (mAP Bazlı)

#### Tespit Edilecek Nesneler:
- 👤 İnsan
- 🚗 Taşıt (hareketli/hareketsiz)
- 🛬 UAP (İnsanlı İHA İniş Alanı)
- 🤖 UAİ (İnsansız İHA İniş Alanı)

#### İniş Durumu Mantığı:
```python
# ALTIN KURAL:
if UAP_veya_UAI_alaninda:
    if insan_var or tasit_var or herhangi_nesne_var:
        inis_durumu = -1  # UYGUN DEĞİL
    elif alan_tamamen_kadrajda_degil:
        inis_durumu = -1  # UYGUN DEĞİL
    else:
        inis_durumu = 1   # UYGUN
```

#### Hareket Durumu (Taşıt):
- 5-10 karelik pencerede takip
- Merkez nokta (centroid) yer değiştirme analizi
- BoT-SORT veya DeepSORT ile MOT (Multi-Object Tracking)

#### Kritik Kurallar (Puan Kaybı Önleme):
1. ❌ Kare başına TEK sonuç gönder (çift gönderim = ilk gönderim alınır)
2. ❌ Limit aşımı yapma (kısıtlama riski)
3. ✅ UAP/UAİ "uygun" için alanın TAMAMI kadrajda olmalı
4. ✅ Perspektif yanıltmasına dikkat (yakın cisim üstünde gibi görünebilir)
5. ✅ mAP için IoU eşiği 0.5 (altı AP'yi düşürür)
6. ✅ İniş/hareket etiketi hatası AP'yi olumsuz etkiler

**Implementasyon Stratejisi:**
```python
# 1. İniş Durumu - Kesişim Mantığı
# YOLO26 çıktılarından IoU hesapla
# Taşıt/insan bbox ile UAP/UAİ bbox örtüşüyorsa -> -1

# 2. Hareket Durumu - Optik Takip
# YOLO + BoT-SORT entegrasyonu
# Centroid öklid uzaklığı eşik kontrolü
```

### 🎯 Görev 2: Görsel Odometri (GPS Kesintisi - EN ÖNEMLİ %40)

#### Senaryo:
- İlk 1 dakika (450 kare): GPS sağlıklı (health=1)
- Son 4 dakika (1800 kare): GPS kesintili (health=0)
- Sistem X, Y, Z eksenlerinde pozisyon kaymasını tahmin etmeli

#### Kazanan Strateji:
```python
# 1. GPS Sağlıklı Dönem (health=1):
#    - VO'yu kalibre et (online self-calibration)
#    - Referans translation ile ölçek/offset drift düzelt

# 2. GPS Kesintisi (health=0):
#    - Smooth takeover
#    - Son güvenilir hız/ivme + VO
#    - Optik akış tabanlı kısa vadeli takip
```

#### Skor Fonksiyonu:
$$
\text{Hata} = \sqrt{(\hat{x_i} - x_i)^2 + (\hat{y_i} - y_i)^2 + (\hat{z_i} - z_i)^2}
$$

#### Zorlu Koşullar:
- 🌧️ Yağmur, sis, buğu
- 🌊 Dokusuz yüzeyler (deniz, tekrarlayan desenler)
- 📐 Açı değişimi (70-90°)
- 🏙️ Farklı çevreler (şehir/orman/deniz)

**Teknoloji Seçimi:**
- **Geleneksel VO:** OpenCV + RANSAC (hızlı, güvenilir)
- **Derin VO (Alternatif):** DROID-SLAM, TartanVO (dayanıklılık)

### 🎯 Görev 3: Çapraz-Modalite Görüntü Eşleme (Zero-Shot)

#### Zorluklar:
- Termal ↔ RGB dönüşümü
- Farklı açı/irtifa
- Uydu görüntüsü ↔ Yer görüntüsü
- Görüntü işleme dönüşümleri
- Referansların tümü oturumda çıkmayabilir

#### İki Aşamalı Yaklaşım:
```python
# 1. Kaba Aday Üretimi:
#    Global descriptor (CLIP/DINOv2)
#    Top-K patch adayları

# 2. Doğrulama:
#    Local feature matching
#    Geometrik doğrulama (RANSAC)
```

**Teknoloji Yığını:**
- **Global:** DINOv2 / CLIP (modalite değişimine dayanıklı)
- **Local:** LightGlue / SuperPoint / SIFT+RANSAC

## 🛠️ Teknoloji Yığını

### Temel Kütüphaneler
```
PyTorch           # Eğitim ve deney
Ultralytics YOLO  # YOLOv8/YOLO11/YOLO26
OpenCV            # Ön işleme, optik akış, VO
ONNX Runtime      # Düşük gecikme (final)
TensorRT          # NVIDIA optimizasyonu
```

### Görev-2 VO İçin
```
OpenCV VO + RANSAC   # Klasik, hızlı, güvenilir
TartanVO (opsiyonel) # Öğrenmeli VO alternatifi
```

### Görev-3 Eşleme İçin
```
DINOv2/CLIP       # Global descriptor
LightGlue         # Local matching
SuperPoint/SIFT   # Feature detection
```

## 📁 Proje Yapısı
```
ihayz/
├── README.md                    # Bu dosya (ana giriş)
├── sartname/                    # 📚 Tüm dokümantasyon ve şartname
│   ├── *.pdf                   # Resmi yarışma şartnameleri
│   ├── detay.md                # Stratejik analiz
│   ├── odr.md                  # Odometri detayları
│   ├── odrgpt.md               # GPT analiz notları
│   ├── odrgpt_yeni.md          # Güncel analiz
│   ├── rapor.md                # Ön tasarım raporu
│   ├── ACTION_PLAN.md          # Aksiyon planı ve yapı
│   ├── TRAINING_GUIDE.md       # Eğitim ve test rehberi
│   └── uyum_roadmap.md         # Uyumluluk analizi
├── src/
│   ├── task1_detection/        # Nesne tespiti
│   │   ├── yolo_detector.py
│   │   ├── landing_status.py
│   │   └── motion_tracker.py
│   ├── task2_odometry/         # Görsel odometri
│   │   ├── visual_odometry.py
│   │   └── gps_fusion.py
│   ├── task3_matching/         # Nesne eşleme
│   │   ├── global_descriptor.py
│   │   ├── local_matcher.py
│   │   └── zero_shot_tracker.py
│   └── utils/
│       ├── json_handler.py
│       ├── metrics.py
│       ├── competition_schema.py
│       └── submission_guard.py
├── models/                      # Eğitilmiş modeller
│   └── README.md               # Model dokümantasyonu
├── data/                        # Veri setleri
│   └── README.md               # Veri dokümantasyonu
├── tests/                       # Test dosyaları
├── configs/                     # Konfigürasyon
├── analysis/                    # Analiz ve PDF metin çıktıları
│   └── pdf_text/               # Şartname metin analizleri
└── requirements.txt             # Bağımlılıklar
```

## 📚 Dokümantasyon Yapısı

Tüm proje dokümantasyonu `sartname/` klasöründe toplanmıştır:

| Dosya | İçerik | Amaç |
|-------|--------|------|
| **rapor.md** | Ön tasarım raporu | Yarışma için resmi rapor taslağı |
| **ACTION_PLAN.md** | Aksiyon planı ve yapı | Geliştirme adımları ve görev dağılımı |
| **TRAINING_GUIDE.md** | Eğitim ve test rehberi | Model eğitimi, veri hazırlama, optimizasyon |
| **uyum_roadmap.md** | Uyumluluk analizi | Şartname maddeleri vs kod implementasyonu |
| **detay.md** | Stratejik analiz | Görev bazlı detaylı strateji |
| **odr.md** / **odrgpt.md** | Odometri analizi | Görev 2 için özel analiz ve notlar |

## ✅ Birinci Olmak İçin 10 Maddelik Kontrol Listesi

1. ✅ Kare başına **tek cevap** ve **limit altı** gönderim (otomatik guard)
2. ✅ UAP/UAİ "uygun" sadece **tam kadraj** + **üstünde hiçbir şey yok**
3. ✅ IoU 0.5 altına düşmeyecek bbox kalitesi (özellikle küçük insan)
4. ✅ Landing/motion hatasının AP'yi düşürdüğünü kayıp fonksiyonuna ekle
5. ✅ **2. görevi birincil hedef al (%40)**
6. ✅ health=1'de VO kalibrasyonu, health=0'da takeover
7. ✅ Hava/çevre/açı bozulmalarına augment + robust eşikleme
8. ✅ Motion için 5-10 kare pencere + track (en basit doğru)
9. ✅ Görev-3: global→local iki aşama; false-positive frenleme
10. ✅ JSON alanlarını bire bir uygula (cls/landing/motion/translations)

## 🚀 Hızlı Başlangıç

### Kurulum
```bash
# Sanal ortam oluştur
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Bağımlılıkları yükle
pip install -r requirements.txt
```

### Temel Kullanım
```python
from src.main import TeknoFestSystem

# Sistem başlat
system = TeknoFestSystem(
    detection_model="yolo26n.pt",
    vo_method="opencv",
    matching_model="dinov2"
)

# Görüntü işle
results = system.process_frame(
    image=frame,
    gps_health=health_status,
    reference_translation=(x, y, z)
)

# JSON çıktı
json_output = system.to_json(results)
```

## 📊 JSON Çıktı Formatı

```json
{
  "frame_id": 12345,
  "timestamp": 1234567890.123,
  "detected_objects": [
    {
      "class": "person",
      "confidence": 0.95,
      "bbox": [x1, y1, x2, y2]
    },
    {
      "class": "vehicle",
      "confidence": 0.89,
      "bbox": [x1, y1, x2, y2],
      "motion_status": 1
    },
    {
      "class": "UAP",
      "confidence": 0.92,
      "bbox": [x1, y1, x2, y2],
      "landing_status": -1
    }
  ],
  "detected_translations": {
    "x": 1.234,
    "y": 5.678,
    "z": 0.123
  },
  "matched_references": [
    {
      "reference_id": "ref_001",
      "confidence": 0.87,
      "bbox": [x1, y1, x2, y2]
    }
  ]
}
```

## 🎓 Kaynaklar

- [Ultralytics YOLO Dokümantasyonu](https://docs.ultralytics.com/)
- [OpenCV Visual Odometry](https://docs.opencv.org/)
- [DINOv2 Model](https://github.com/facebookresearch/dinov2)
- [LightGlue Matcher](https://github.com/cvg/LightGlue)

## 📝 Notlar

- Sistem **gerçek zamanlı** çalışmalı (minimum 1 FPS)
- **Donanım bağımsız** - algoritma doğruluğu öncelikli
- **Deterministik ve sade kurallar** karmaşıklıktan önce
- **Basit ama doğru** yaklaşım her zaman kazanır

## 🏆 Strateji Özeti

> **"Amacına uygun, basit ama doğru"**

1. **Görev 2'ye %60 efor** (en yüksek puan ağırlığı)
2. **Görev 1'de sıfır hata** (kuralları mechanize et)
3. **Görev 3'te dayanıklılık** (modalite değişimine robust)
4. **Dokümantasyon kalitesi** (rapor için iyi yapı)

---

**Geliştirici:** TEKNOFEST 2026 Takımı  
**Tarih:** Şubat 2026  
**Yarışma:** Havacılıkta Yapay Zeka

