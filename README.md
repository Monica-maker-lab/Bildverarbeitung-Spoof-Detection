# PR03 – Täuschungserkennung mit RGB- und Tiefenbild

C++-Praktikumsprojekt zur Analyse von Gesichtsmerkmalen mit einer OAK/DepthAI-Kamera. Das Programm kombiniert ein RGB-Bild mit einem Tiefenbild und berechnet Merkmale, die bei der Unterscheidung zwischen einem realen Gesicht und einem möglichen Präsentationsangriff (z. B. Foto/Display) helfen können.

> **Hinweis:** Dies ist ein Studien-/Praktikumsprojekt und kein produktionsreifes biometrisches Sicherheitssystem. Die CSV-Samples sind kleine Beispieldatensätze; sie belegen keine allgemeine Erkennungsgenauigkeit.

## Funktionen im Code

- RGB- und Depth-Stream über eine DepthAI-Pipeline
- Gesichtsdetektion mit YuNet (ONNX) und eigener Dekodierung der DNN-Ausgaben
- Gesichts-Bounding-Box und fünf Landmarken
- Zuordnung und Auswertung von Tiefenwerten in Gesichtsregionen
- Merkmalsanalyse, unter anderem Laplacian-Varianz (Schärfe), Tiefenmittelwert/-streuung und Ebenenabweichung
- Anzeige von RGB- und koloriertem Tiefenbild mit Overlays
- Messmodus und Speicherung von Messwerten in CSV-Dateien
- kombinierte Sample-Erfassung für „real“/„fake“ und einfache centroidbasierte Klassifikation

## Projektstruktur

```text
.
├── main.cpp
├── CMakeLists.txt
├── face_detection_yunet_2023mar.onnx
├── pr03_measurements.csv
├── pr03_combined_samples.csv
├── .gitignore
└── README.md
```

## Voraussetzungen

- C++17-kompatibler Compiler
- CMake 3.26 oder neuer
- OpenCV 4 mit `core`, `imgproc`, `highgui` und `dnn`
- DepthAI C++ SDK / DepthAI Core
- kompatible OAK-Kamera

Die mitgelieferte CMake-Konfiguration enthält den im Praktikum verwendeten SDK-Pfad `/opt/classroom/depthai`. Passe `CMAKE_PREFIX_PATH` bei einer lokalen Installation gegebenenfalls an.

## Build

```bash
cmake -S . -B build
cmake --build build
```

## Start

```bash
./build/pr03
```

Das YuNet-Modell wird neben der ausführbaren Datei bzw. über die vom Programm geprüften Modellpfade gesucht. Bei Bedarf kann der Modellpfad als Programmargument übergeben werden.

## CSV-Dateien

- `pr03_measurements.csv`: Einzelmessungen verschiedener Merkmalsmodi
- `pr03_combined_samples.csv`: gespeicherte Samples mit Label (`real`/`fake`), Schärfemerkmal und Tiefenstreuung

Beim Ausführen können weitere Zeilen an die CSV-Dateien angehängt werden.

## Technologien

`C++17` · `OpenCV` · `DepthAI SDK` · `OAK Camera` · `YuNet / ONNX` · `CMake` · `RGB-D Image Processing`

## Studienkontext

Praktikum Bildverarbeitung – Praktikum 3: Täuschungserkennung (Spoof Detection).
