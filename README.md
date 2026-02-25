# Camera-Independent Posture Monitoring in Microgravity
### Kamera-Bağımsız Mikrogravite Postür İzleme

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

[🇬🇧 English](#english) | [🇹🇷 Türkçe](#turkish)

---

<a name="english"></a>
## 🇬🇧 English

### Overview

Body-centric, rotation-invariant framework for astronaut posture quantification using standard ISS operational video. Eliminates camera orientation dependency through intrinsic coordinate transformations.

**Key Results:**
- Analyzed 36.6 minutes of ISS footage
- Camera rotation invariance validated (r ≈ 0.997)
- Hardware-free solution using existing video infrastructure

### Method

1. **Pose Estimation** → Extract skeletal landmarks
2. **Intrinsic Transform** → Body-centric coordinate system (pelvis/shoulder geometry)
3. **Biomechanical Metrics** → Trunk, cervical, shoulder, asymmetry indices
4. **Risk Assessment** → Temporal stability and composite scoring

### Installation

```bash
pip install -r requirements.txt
```

### Usage

```python
from src.main import PostureAnalyzer

analyzer = PostureAnalyzer(pose_model="mediapipe")
results = analyzer.process_video("iss_footage.mp4")
risk_scores = analyzer.compute_risk(results)
```

### Applications

- In-mission ergonomic monitoring
- Postural adaptation tracking
- Evidence-based health risk mitigation

---

<a name="turkish"></a>
## 🇹🇷 Türkçe

### Genel Bakış

Standart ISS operasyonel videosu ile astronot postür ölçümü için vücut odaklı, rotasyon-değişmez çerçeve. İçsel koordinat dönüşümleri ile kamera oryantasyon bağımlılığını ortadan kaldırır.

**Ana Sonuçlar:**
- 36.6 dakika ISS görüntüsü analizi
- Kamera rotasyon değişmezliği doğrulandı (r ≈ 0.997)
- Mevcut video altyapısını kullanan donanım-bağımsız çözüm

### Metod

1. **Poz Tahmini** → İskelet noktaları çıkarımı
2. **İçsel Dönüşüm** → Vücut odaklı koordinat sistemi (pelvis/omuz geometrisi)
3. **Biyomekanik Metrikler** → Gövde, servikal, omuz, asimetri indeksleri
4. **Risk Değerlendirmesi** → Zamansal stabilite ve bileşik skorlama

### Kurulum

```bash
pip install -r requirements.txt
```

### Kullanım

```python
from src.main import PostureAnalyzer

analyzer = PostureAnalyzer(pose_model="mediapipe")
results = analyzer.process_video("iss_footage.mp4")
risk_scores = analyzer.compute_risk(results)
```

### Uygulama Alanları

- Görev içi ergonomik izleme
- Postüral adaptasyon takibi
- Kanıt-tabanlı sağlık riski azaltımı

---

### 📁 Structure

```
├── src/                    # Core implementation
├── models/                 # Pre-trained models
├── data/                   # Datasets
├── tests/                  # Unit tests
└── configs/                # Configuration
```

### Citation

```bibtex
@article{postureinspace2026,
  title={Camera-Independent Biomechanical Monitoring of Astronaut Posture in Microgravity},
  year={2026},
  url={https://github.com/huseyinsihat/PostureInSpace}
}
```

### License

MIT License

---

**Keywords:** Microgravity · Biomechanics · ISS · Rotation-Invariant · Video Analysis
