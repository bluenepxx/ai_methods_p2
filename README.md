# YOLOv8 ile İHA Nesne Tespiti ve Takibi

## Proje Amacı

Bu proje, Ege Üniversitesi Computer Engineering Department - Artificial Intelligence Methods dersi Project 2 kapsamında geliştirilmiştir. Amaç, YOLOv8n ile `models/best.pt` isimli modeli eğitmek ve bu modeli kullanarak video üzerinde nesne tespiti ve nesne takibi yapmak, sonuçları görsel olarak göstermek ve deneysel analiz için CSV/JSON çıktıları üretmektir.

## Kullanılan Yöntemler

- YOLOv8n
- Object Detection
- ByteTrack / tracking
- CLAHE ön işleme
- OpenCV video işleme
- CSV/JSON deney çıktıları

## Klasör Yapısı

```text
ai_methods_p2/
├── models/
│   └── best.pt
├── data/
│   └── test_video.mp4
├── src/
│   ├── main.py
│   ├── config.py
│   ├── detector.py
│   ├── tracker.py
│   ├── preprocessing.py
│   ├── visualizer.py
│   ├── metrics.py
│   └── utils.py
├── outputs/
│   ├── result_video.mp4
│   ├── detections.csv
│   └── summary.json
├── requirements.txt
├── README.md
└── .gitignore
```

## Kurulum

Windows için:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

```bat
python src/main.py
```

## Gerekli Dosyalar

Programı çalıştırmadan önce aşağıdaki dosyaların ilgili klasörlerde bulunması gerekir:

- `models/best.pt`
- `data/test_video.mp4`

## Çıktılar

Çalıştırma tamamlandığında aşağıdaki dosyalar üretilir:

- `outputs/result_video.mp4`
- `outputs/detections.csv`
- `outputs/summary.json`

## Deneysel Çalışmada Kullanılabilecek Metrikler

- `detection_rate`
- `average_confidence`
- `average_fps`
- `total_tracks`
- `average_detections_per_frame`

