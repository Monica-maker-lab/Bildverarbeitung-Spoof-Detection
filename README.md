# Face Spoof Detection with RGB and Depth

C++ application for facial feature analysis using an OAK camera and the DepthAI SDK. The application combines RGB images and depth information to extract visual features that can help distinguish a real face from potential presentation attacks, such as printed photographs or displays.

## Features

- Face detection using OpenCV and the YuNet model
- RGB image processing and facial feature analysis
- Depth image analysis
- Combined RGB and depth feature extraction
- Real-time camera processing
- Feature measurement and CSV export
- Sample data collection for further analysis

## Technologies

- C++
- OpenCV 4
- DepthAI SDK
- OAK Camera
- CMake
- YuNet Face Detection Model

## Project Structure

```text
Bildverarbeitung-Spoof-Detection/
├── CMakeLists.txt
├── README.md
├── main.cpp
├── face_detection_yunet_2023mar.onnx
├── measurements.csv
└── combined_samples.csv
```

## Requirements

- C++ compiler with C++17 support
- CMake
- OpenCV
- DepthAI SDK
- Compatible OAK camera
- YuNet ONNX model
  
## Build

Configure the project with CMake:

```bash
cmake -S . -B build
cmake --build build
```

Run the application:

```bash
./build/spoof_detection
```

The exact configuration may depend on the local installation of OpenCV and DepthAI.

## Data Collection

The application can save feature measurements and combined samples in CSV format.

- `measurements.csv`: Individual feature measurements
- `combined_samples.csv`: Combined samples with labels and extracted features

These datasets can be used for further analysis and experimentation.

## Limitations

This application is an experimental computer vision project and is not a production-ready biometric security system.

The extracted features may help identify presentation attacks, but they do not guarantee reliable detection in all conditions. The provided sample data is limited and does not establish general detection accuracy.

## Author

Monica

GitHub: https://github.com/Monica-maker-lab
