# Camera-Independent Biomechanical Posture Monitoring in Microgravity
# Mikrogravitede Kamera-Bağımsız Biyomekanik Postür İzleme

[🇬🇧 English](#english) | [🇹🇷 Türkçe](#turkish)

---

<a name="english"></a>
## 🇬🇧 English

### Overview

A body-centric, rotation-invariant framework for scalable astronaut posture quantification using standard operational video. Eliminates camera orientation dependency through intrinsic coordinate transformations, enabling reliable biomechanical monitoring across heterogeneous recording conditions.

### Problem Statement

Microgravity disrupts gravitationally anchored postural control mechanisms. Conventional world-referenced video biomechanics fail in orbital environments where postural stability emerges from sensorimotor reorganization rather than external vertical alignment. No validated, camera-independent framework exists for systematic in-mission posture assessment.

### Approach

**Body-Centric Modeling:**
- Skeletal landmarks extracted via pose estimation
- Intrinsic coordinate system defined by pelvis/shoulder geometry
- Rotation-invariant biomechanical metrics computed per frame

**Quantified Metrics:**
- Trunk orientation and cervical deviation
- Shoulder elevation and bilateral asymmetry
- Temporal instability indices
- Composite postural risk scoring

**Validation:**
- Empirically confirmed through 0°–360° camera rotation tests
- Mean correlation r ≈ 0.997 across orientations
- Analyzed 36.6 minutes of ISS operational footage

### System Architecture

```
Video Input → Pose Estimation → Intrinsic Transform
                                        ↓
                    ┌───────────────────┴────────────────┐
                    │                                    │
              Trunk Metrics                    Shoulder Metrics
              Cervical Angles                  Asymmetry Indices
                    │                                    │
                    └───────────────────┬────────────────┘
                                        ↓
                          Composite Risk Scoring
                          Temporal Analysis
```

### Technical Stack

- **Pose Estimation:** MediaPipe, OpenPose, or YOLO-Pose
- **Processing:** NumPy, SciPy (geometric transformations)
- **Analysis:** Pandas (temporal metrics), scikit-learn (normalization)
- **Visualization:** Matplotlib, OpenCV

### Installation

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

### Usage

```python
from src.main import PostureAnalyzer

# Initialize analyzer
analyzer = PostureAnalyzer(
    pose_model="mediapipe",
    metrics=["trunk", "cervical", "shoulder", "asymmetry"]
)

# Process video
results = analyzer.process_video(
    video_path="iss_footage.mp4",
    fps=30
)

# Get risk assessment
risk_scores = analyzer.compute_risk(results)
temporal_stats = analyzer.analyze_stability(results)
```

### Scientific Foundation

**Key Capabilities:**
- Hardware-free solution using existing video infrastructure
- Operationally scalable for longitudinal monitoring
- Supports evidence-based health risk mitigation
- Applicable to current ISS and future deep-space missions

**Applications:**
- In-mission ergonomic monitoring
- Postural adaptation tracking
- Task-related biomechanical analysis
- Pre/post-mission baseline comparison

---

<a name="turkish"></a>
## 🇹🇷 Türkçe

### Genel Bakış

Standart operasyonel video kullanarak ölçeklenebilir astronot postür ölçümlemesi için vücut odaklı, rotasyon-değişmez bir çerçeve. İçsel koordinat dönüşümleri yoluyla kamera oryantasyon bağımlılığını ortadan kaldırarak, heterojen kayıt koşullarında güvenilir biyomekanik izleme sağlar.

### Problem Tanımı

Mikrogravite, yerçekimine bağlı postüral kontrol mekanizmalarını bozar. Geleneksel dünya-referanslı video biyomekanik yöntemleri, postüral dengenin dışsal dikey hizalamadan ziyade sensörimotör yeniden organizasyondan kaynaklandığı orbital ortamlarda başarısız olur. Görev içi sistematik postür değerlendirmesi için doğrulanmış, kamera-bağımsız bir çerçeve mevcut değildir.

### Yaklaşım

**Vücut Odaklı Modelleme:**
- Poz tahmini ile iskelet noktaları çıkarımı
- Pelvis/omuz geometrisi ile tanımlı içsel koordinat sistemi
- Kare başına rotasyon-değişmez biyomekanik metrikler

**Ölçülen Metrikler:**
- Gövde oryantasyonu ve servikal sapma
- Omuz elevasyonu ve bilateral asimetri
- Zamansal kararsızlık indeksleri
- Bileşik postüral risk skorlaması

**Doğrulama:**
- 0°–360° kamera rotasyon testleri ile ampirik onay
- Oryantasyonlar arası ortalama korelasyon r ≈ 0.997
- 36.6 dakika ISS operasyonel görüntüsü analizi

### Sistem Mimarisi

```
Video Girdi → Poz Tahmini → İçsel Dönüşüm
                                   ↓
                ┌──────────────────┴──────────────────┐
                │                                     │
          Gövde Metrikleri                  Omuz Metrikleri
          Servikal Açılar                   Asimetri İndeksleri
                │                                     │
                └──────────────────┬──────────────────┘
                                   ↓
                      Bileşik Risk Skorlaması
                      Zamansal Analiz
```

### Teknik Altyapı

- **Poz Tahmini:** MediaPipe, OpenPose, veya YOLO-Pose
- **İşleme:** NumPy, SciPy (geometrik dönüşümler)
- **Analiz:** Pandas (zamansal metrikler), scikit-learn (normalizasyon)
- **Görselleştirme:** Matplotlib, OpenCV

### Kurulum

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

### Kullanım

```python
from src.main import PostureAnalyzer

# Analizör başlat
analyzer = PostureAnalyzer(
    pose_model="mediapipe",
    metrics=["trunk", "cervical", "shoulder", "asymmetry"]
)

# Video işle
results = analyzer.process_video(
    video_path="iss_footage.mp4",
    fps=30
)

# Risk değerlendirmesi
risk_scores = analyzer.compute_risk(results)
temporal_stats = analyzer.analyze_stability(results)
```

### Bilimsel Temel

**Ana Yetenekler:**
- Mevcut video altyapısını kullanan donanım-bağımsız çözüm
- Uzunlamasına izleme için operasyonel ölçeklenebilirlik
- Kanıt-tabanlı sağlık riski azaltımını destekleme
- Mevcut ISS ve gelecek derin-uzay görevlerine uygulanabilirlik

**Uygulama Alanları:**
- Görev içi ergonomik izleme
- Postüral adaptasyon takibi
- Görev-ilişkili biyomekanik analiz
- Görev öncesi/sonrası temel karşılaştırma

---

### 📁 Project Structure

```
├── src/
│   ├── pose_estimation/        # Skeletal landmark extraction
│   ├── coordinate_transform/   # Intrinsic coordinate system
│   ├── metrics/                # Biomechanical quantification
│   └── utils/                  # Analysis tools
├── models/                     # Pre-trained pose models
├── data/                       # Sample datasets
├── tests/                      # Unit tests
├── configs/                    # Configuration files
└── requirements.txt            # Dependencies
```

### Citation

If you use this framework in your research, please cite:

```bibtex
@article{postureinspace2026,
  title={Scalable, Camera-Independent Biomechanical Monitoring of Astronaut Posture in Microgravity},
  author={},
  year={2026},
  url={https://github.com/huseyinsihat/PostureInSpace}
}
```

### License

This project is licensed under the MIT License.

### Contact

For questions or collaboration: [GitHub Issues](https://github.com/huseyinsihat/PostureInSpace/issues)

---

**Keywords:** Microgravity, Biomechanics, Posture Analysis, Rotation Invariance, ISS, Video Analysis, Astronaut Health
