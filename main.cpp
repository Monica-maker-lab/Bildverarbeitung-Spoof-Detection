#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "depthai/depthai.hpp"

namespace {

// Kameradaten und kleine Eingabe fuer die Gesichtserkennung.
constexpr int CAMERA_WIDTH = 1280;
constexpr int CAMERA_HEIGHT = 720;
constexpr float CAMERA_FPS = 30.0F;
constexpr int TARGET_WIDTH = 160;
constexpr int TARGET_HEIGHT = 120;

// YuNet arbeitet mit Feature-Map-Strides 8, 16 und 32.
constexpr int YUNET_DIVISOR = 32;
constexpr float SCORE_THRESHOLD = 0.80F;
constexpr float NMS_THRESHOLD = 0.30F;
constexpr int NMS_TOP_K = 5000;

const std::vector<std::string> YUNET_OUTPUT_NAMES = {
    "cls_8", "cls_16", "cls_32",
    "obj_8", "obj_16", "obj_32",
    "bbox_8", "bbox_16", "bbox_32",
    "kps_8", "kps_16", "kps_32"
};

struct CropInfo {
    cv::Rect rect;
};

struct Detection {
    cv::Rect box;                           // Bounding Box im 160x120-Bild
    float score = 0.0F;
    std::array<cv::Point2f, 5> landmarks{};  // Augen, Nase und Mundwinkel
};

struct DepthSample {
    std::uint16_t valueMm = 0;
    bool usedNeighborhood = false;
};

struct DepthOverlay {
    cv::Rect box;
    cv::Point center;
    std::string label;
};

int paddedDimension(int value) {
    // YuNet benoetigt Eingabedimensionen, die durch 32 teilbar sind.
    return ((value - 1) / YUNET_DIVISOR + 1) * YUNET_DIVISOR;
}

CropInfo calculateCenterCrop4x3(const cv::Size& size) {
    int cropWidth = size.width;
    int cropHeight = size.height;

    // Das kleine Bild hat das Seitenverhaeltnis 4:3 (160x120).
    if (size.width * 3 > size.height * 4) {
        cropWidth = size.height * 4 / 3;
    } else if (size.width * 3 < size.height * 4) {
        cropHeight = size.width * 3 / 4;
    }

    const int x = (size.width - cropWidth) / 2;
    const int y = (size.height - cropHeight) / 2;
    return {cv::Rect(x, y, cropWidth, cropHeight)};
}

cv::Mat cropAndResize(const cv::Mat& image) {
    if (image.empty()) {
        return {};
    }

    const CropInfo crop = calculateCenterCrop4x3(image.size());
    cv::Mat resized;
    cv::resize(image(crop.rect), resized,
               cv::Size(TARGET_WIDTH, TARGET_HEIGHT),
               0.0, 0.0, cv::INTER_AREA);
    return resized;
}

cv::Mat padYuNetInput(const cv::Mat& image) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::runtime_error("YuNet erwartet ein nicht-leeres BGR-Bild mit 8 Bit und 3 Kanaelen.");
    }

    const int paddedWidth = paddedDimension(image.cols);
    const int paddedHeight = paddedDimension(image.rows);
    cv::Mat padded;

    // Nur rechts/unten auffuellen; dadurch bleiben die Koordinaten unveraendert.
    cv::copyMakeBorder(image, padded,
                       0, paddedHeight - image.rows,
                       0, paddedWidth - image.cols,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return padded;
}

float clampProbability(float value) {
    if (!std::isfinite(value)) {
        return 0.0F;
    }
    return std::clamp(value, 0.0F, 1.0F);
}

std::vector<Detection> decodeYuNetOutput(const std::vector<cv::Mat>& outputs,
                                         const cv::Size& unpaddedInputSize,
                                         float scoreThreshold) {
    if (outputs.size() != YUNET_OUTPUT_NAMES.size()) {
        throw std::runtime_error(
            "Unerwartete Anzahl YuNet-Ausgaben: erwartet werden 12 Output-Tensoren.");
    }

    const int paddedWidth = paddedDimension(unpaddedInputSize.width);
    const int paddedHeight = paddedDimension(unpaddedInputSize.height);
    const std::array<int, 3> strides = {8, 16, 32};
    std::vector<Detection> candidates;

    for (std::size_t scale = 0; scale < strides.size(); ++scale) {
        const int stride = strides[scale];
        const int featureCols = paddedWidth / stride;
        const int featureRows = paddedHeight / stride;
        const std::size_t anchorCount =
            static_cast<std::size_t>(featureCols) * static_cast<std::size_t>(featureRows);

        // Die 12 Ausgaenge sind nach Tensor-Typ gruppiert:
        // cls[0..2], obj[3..5], bbox[6..8], kps[9..11].
        cv::Mat cls = outputs[scale];
        cv::Mat obj = outputs[scale + 3];
        cv::Mat bbox = outputs[scale + 6];
        cv::Mat kps = outputs[scale + 9];

        if (cls.type() != CV_32F || obj.type() != CV_32F ||
            bbox.type() != CV_32F || kps.type() != CV_32F) {
            throw std::runtime_error("YuNet-Output ist nicht vom erwarteten Typ float32.");
        }

        if (cls.total() != anchorCount || obj.total() != anchorCount ||
            bbox.total() != anchorCount * 4 || kps.total() != anchorCount * 10) {
            throw std::runtime_error(
                "YuNet-Outputform passt nicht zur Eingabegroesse. "
                "Pruefe TARGET_WIDTH/TARGET_HEIGHT und die Padding-Berechnung.");
        }

        // DNN-Tensoren sind normalerweise kontinuierlich. clone() stellt dies sicher.
        if (!cls.isContinuous()) cls = cls.clone();
        if (!obj.isContinuous()) obj = obj.clone();
        if (!bbox.isContinuous()) bbox = bbox.clone();
        if (!kps.isContinuous()) kps = kps.clone();

        const float* clsValues = cls.ptr<float>();
        const float* objValues = obj.ptr<float>();
        const float* bboxValues = bbox.ptr<float>();
        const float* keypointValues = kps.ptr<float>();

        for (int row = 0; row < featureRows; ++row) {
            for (int col = 0; col < featureCols; ++col) {
                const std::size_t index =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(featureCols) +
                    static_cast<std::size_t>(col);

                // YuNet kombiniert Klassenwahrscheinlichkeit und Objectness:
                // score = sqrt(cls * obj).
                const float clsScore = clampProbability(clsValues[index]);
                const float objScore = clampProbability(objValues[index]);
                const float score = std::sqrt(clsScore * objScore);
                if (score < scoreThreshold) {
                    continue;
                }

                const float* boxValues = bboxValues + index * 4;
                const float centerX = (static_cast<float>(col) + boxValues[0]) * stride;
                const float centerY = (static_cast<float>(row) + boxValues[1]) * stride;
                const float width = std::exp(boxValues[2]) * stride;
                const float height = std::exp(boxValues[3]) * stride;

                if (!std::isfinite(centerX) || !std::isfinite(centerY) ||
                    !std::isfinite(width) || !std::isfinite(height) ||
                    width <= 0.0F || height <= 0.0F) {
                    continue;
                }

                const float left = centerX - width * 0.5F;
                const float top = centerY - height * 0.5F;

                cv::Rect box(cvRound(left), cvRound(top),
                             std::max(1, cvRound(width)),
                             std::max(1, cvRound(height)));

                // Die unteren Padding-Pixel gehoeren nicht zum Kamerabild.
                box &= cv::Rect(0, 0, unpaddedInputSize.width, unpaddedInputSize.height);
                if (box.empty()) {
                    continue;
                }

                Detection detection;
                detection.box = box;
                detection.score = score;

                // YuNet liefert fuenf Landmarken: rechtes/linkes Auge, Nase,
                // rechter/linker Mundwinkel. Die Punkte liegen im Eingabebild.
                const float* points = keypointValues + index * 10;
                for (int point = 0; point < 5; ++point) {
                    const float x = (points[2 * point] + static_cast<float>(col)) * stride;
                    const float y = (points[2 * point + 1] + static_cast<float>(row)) * stride;
                    // Landmarken duerfen nicht in den kuenstlichen Padding-Bereich zeigen.
                    detection.landmarks[static_cast<std::size_t>(point)] = cv::Point2f(
                        std::clamp(x, 0.0F, static_cast<float>(unpaddedInputSize.width - 1)),
                        std::clamp(y, 0.0F, static_cast<float>(unpaddedInputSize.height - 1)));
                }

                candidates.push_back(detection);
            }
        }
    }

    return candidates;
}

std::vector<Detection> applyYuNetNms(const std::vector<Detection>& candidates,
                                    float scoreThreshold,
                                    float nmsThreshold) {
    if (candidates.empty()) {
        return {};
    }

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    boxes.reserve(candidates.size());
    scores.reserve(candidates.size());

    for (const Detection& candidate : candidates) {
        boxes.push_back(candidate.box);
        scores.push_back(candidate.score);
    }

    std::vector<int> keptIndices;
    cv::dnn::NMSBoxes(boxes, scores,
                      scoreThreshold, nmsThreshold,
                      keptIndices, 1.0F, NMS_TOP_K);

    std::vector<Detection> result;
    result.reserve(keptIndices.size());
    for (const int index : keptIndices) {
        result.push_back(candidates.at(static_cast<std::size_t>(index)));
    }
    return result;
}

cv::Rect mapBoxToOriginal(const cv::Rect& smallBox, const cv::Size& originalSize) {
    const CropInfo crop = calculateCenterCrop4x3(originalSize);
    const float scaleX = static_cast<float>(crop.rect.width) / TARGET_WIDTH;
    const float scaleY = static_cast<float>(crop.rect.height) / TARGET_HEIGHT;

    const int x = crop.rect.x + cvRound(static_cast<float>(smallBox.x) * scaleX);
    const int y = crop.rect.y + cvRound(static_cast<float>(smallBox.y) * scaleY);
    const int width = cvRound(static_cast<float>(smallBox.width) * scaleX);
    const int height = cvRound(static_cast<float>(smallBox.height) * scaleY);

    return cv::Rect(x, y, width, height) &
           cv::Rect(0, 0, originalSize.width, originalSize.height);
}

cv::Point mapPointToOriginal(const cv::Point2f& point, const cv::Size& originalSize) {
    const CropInfo crop = calculateCenterCrop4x3(originalSize);
    const float scaleX = static_cast<float>(crop.rect.width) / TARGET_WIDTH;
    const float scaleY = static_cast<float>(crop.rect.height) / TARGET_HEIGHT;

    const int x = crop.rect.x + cvRound(point.x * scaleX);
    const int y = crop.rect.y + cvRound(point.y * scaleY);
    return {std::clamp(x, 0, originalSize.width - 1),
            std::clamp(y, 0, originalSize.height - 1)};
}

cv::Point mapPointBetweenSizes(const cv::Point& point,
                               const cv::Size& sourceSize,
                               const cv::Size& destinationSize) {
    if (sourceSize.width <= 0 || sourceSize.height <= 0 ||
        destinationSize.width <= 0 || destinationSize.height <= 0) {
        return {};
    }

    const double scaleX = static_cast<double>(destinationSize.width) / sourceSize.width;
    const double scaleY = static_cast<double>(destinationSize.height) / sourceSize.height;

    // Pixelmitten statt Pixelkanten skalieren.
    const int x = cvRound((point.x + 0.5) * scaleX - 0.5);
    const int y = cvRound((point.y + 0.5) * scaleY - 0.5);
    return {std::clamp(x, 0, destinationSize.width - 1),
            std::clamp(y, 0, destinationSize.height - 1)};
}

cv::Rect mapRectBetweenSizes(const cv::Rect& rect,
                             const cv::Size& sourceSize,
                             const cv::Size& destinationSize) {
    if (rect.empty() || sourceSize.width <= 0 || sourceSize.height <= 0 ||
        destinationSize.width <= 0 || destinationSize.height <= 0) {
        return {};
    }

    const double scaleX = static_cast<double>(destinationSize.width) / sourceSize.width;
    const double scaleY = static_cast<double>(destinationSize.height) / sourceSize.height;

    const int left = cvRound(rect.x * scaleX);
    const int top = cvRound(rect.y * scaleY);
    const int right = cvRound((rect.x + rect.width) * scaleX);
    const int bottom = cvRound((rect.y + rect.height) * scaleY);

    return cv::Rect(left, top, std::max(0, right - left), std::max(0, bottom - top)) &
           cv::Rect(0, 0, destinationSize.width, destinationSize.height);
}

DepthSample readDepthAtBoxCenter(const cv::Mat& depthMm,
                                 const cv::Point& rgbCenter,
                                 const cv::Size& rgbSize) {
    if (depthMm.empty() || depthMm.type() != CV_16UC1 ||
        rgbSize.width <= 0 || rgbSize.height <= 0) {
        return {};
    }

    const cv::Point depthCenter =
        mapPointBetweenSizes(rgbCenter, rgbSize, depthMm.size());
    const std::uint16_t centerValue =
        depthMm.at<std::uint16_t>(depthCenter.y, depthCenter.x);

    // Bevorzugt den exakten Mittelpunkt. Bei einem ungueltigen Pixel (0 mm)
    // wird als Fallback der Median eines kleinen 5x5-Bereichs um die Mitte genutzt.
    if (centerValue > 0) {
        return {centerValue, false};
    }

    std::vector<std::uint16_t> neighbors;
    neighbors.reserve(25);
    for (int y = std::max(0, depthCenter.y - 2);
         y <= std::min(depthMm.rows - 1, depthCenter.y + 2); ++y) {
        for (int x = std::max(0, depthCenter.x - 2);
             x <= std::min(depthMm.cols - 1, depthCenter.x + 2); ++x) {
            const std::uint16_t value = depthMm.at<std::uint16_t>(y, x);
            if (value > 0) {
                neighbors.push_back(value);
            }
        }
    }

    if (neighbors.empty()) {
        return {};
    }

    const auto middle = neighbors.begin() + neighbors.size() / 2;
    std::nth_element(neighbors.begin(), middle, neighbors.end());
    return {*middle, true};
}

cv::Mat makeDepthVisualization(const cv::Mat& depthMm) {
    if (depthMm.empty() || depthMm.type() != CV_16UC1) {
        return {};
    }

    cv::Mat depth8 = cv::Mat::zeros(depthMm.size(), CV_8UC1);

    // Nur gueltige Tiefenwerte beruecksichtigen.
    std::vector<std::uint16_t> validValues;
    validValues.reserve(depthMm.total());

    for (int y = 0; y < depthMm.rows; ++y) {
        for (int x = 0; x < depthMm.cols; ++x) {

            const std::uint16_t value =
                depthMm.at<std::uint16_t>(y, x);

            if (value > 0) {
                validValues.push_back(value);
            }
        }
    }

    if (validValues.empty()) {
        return cv::Mat::zeros(depthMm.size(), CV_8UC3);
    }

    // Perzentile bestimmen.
    const std::size_t lowIndex =
        validValues.size() * 5 / 100;

    const std::size_t highIndex =
        validValues.size() * 95 / 100;

    std::nth_element(
        validValues.begin(),
        validValues.begin() + lowIndex,
        validValues.end()
    );

    const double minDepth = validValues[lowIndex];

    std::nth_element(
        validValues.begin(),
        validValues.begin() + highIndex,
        validValues.end()
    );

    const double maxDepth = validValues[highIndex];

    if (maxDepth <= minDepth) {
        return cv::Mat::zeros(depthMm.size(), CV_8UC3);
    }

    // Tiefenwerte auf 0 bis 255 normalisieren.
    depthMm.convertTo(
        depth8,
        CV_8UC1,
        255.0 / (maxDepth - minDepth),
        -minDepth * 255.0 / (maxDepth - minDepth)
    );

    // Ungueltige Pixel schwarz darstellen.
    depth8.setTo(0, depthMm == 0);

    // JET-Farbpalette anwenden.
    cv::Mat depthColor;

    cv::applyColorMap(
        depth8,
        depthColor,
        cv::COLORMAP_JET
    );

    depthColor.setTo(
        cv::Scalar(0, 0, 0),
        depthMm == 0
    );

    return depthColor;
}

void drawDepthOverlays(cv::Mat& depthColor,
                       const std::vector<DepthOverlay>& overlays) {
    if (depthColor.empty()) {
        return;
    }

    for (const DepthOverlay& overlay : overlays) {
        if (overlay.box.empty()) {
            continue;
        }

        // Weiss hebt die Gesichtsbox auf allen Farben der JET-Heatmap hervor.
        cv::rectangle(depthColor, overlay.box, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        cv::drawMarker(depthColor, overlay.center, cv::Scalar(255, 255, 255),
                       cv::MARKER_CROSS, 12, 2, cv::LINE_AA);

        int baseline = 0;
        const double fontScale = 0.55;
        const int thickness = 2;
        const cv::Size textSize = cv::getTextSize(
            overlay.label, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);

        const int textX = std::clamp(overlay.box.x, 0,
                                     std::max(0, depthColor.cols - textSize.width - 8));
        int textY = overlay.box.y - 7;
        if (textY - textSize.height - baseline - 6 < 0) {
            textY = std::min(depthColor.rows - baseline - 6,
                             overlay.box.y + textSize.height + baseline + 12);
        }
        textY = std::clamp(textY, textSize.height + 4,
                           std::max(textSize.height + 4, depthColor.rows - baseline - 4));

        const cv::Rect background(
            textX, textY - textSize.height - baseline - 4,
            std::min(textSize.width + 8, depthColor.cols - textX),
            textSize.height + baseline + 8);
        if (!background.empty()) {
            cv::rectangle(depthColor, background, cv::Scalar(0, 0, 0), cv::FILLED);
        }
        cv::putText(depthColor, overlay.label, cv::Point(textX + 4, textY),
                    cv::FONT_HERSHEY_SIMPLEX, fontScale,
                    cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
    }
}

enum class Mode {
    Preview,
    Sharpness,
    Mimic,
    DepthStd,
    Plane,
    Regions,
    Combined,
    SizeDistance,
    Turn,
    All
};

struct ProgramOptions {
    Mode mode = Mode::Preview;
    std::string modelPath = "face_detection_yunet_2023mar.onnx";
    bool help = false;
};

struct DepthStatistics {
    std::size_t count = 0;
    double meanMm = std::numeric_limits<double>::quiet_NaN();
    double standardDeviationMm = std::numeric_limits<double>::quiet_NaN();
};

struct FaceFeatures {
    cv::Rect boxRgb;
    std::array<cv::Point, 5> landmarksRgb{};
    bool landmarksValid = false;
    double sharpnessVariance = std::numeric_limits<double>::quiet_NaN();
    DepthStatistics depthStats;
    double planeMeanAbsoluteErrorMm = std::numeric_limits<double>::quiet_NaN();
    std::array<double, 3> eyeNoseDepthMm = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN()
    };
    double faceDistanceMm = std::numeric_limits<double>::quiet_NaN();
    double faceHeightPx = std::numeric_limits<double>::quiet_NaN();
    double sizeDistanceProduct = std::numeric_limits<double>::quiet_NaN();
};

struct MimicDescriptor {
    // Zehn paarweise Abstaende, jeweils durch den Augenabstand normiert.
    std::array<double, 10> normalizedDistances{};
};

struct CombinedSample {
    bool isReal = false;
    double sharpness = 0.0;
    double depthStd = 0.0;
};

struct CombinedModel {
    std::array<double, 2> realMean{};
    std::array<double, 2> fakeMean{};
    std::array<double, 2> scale{};
    bool trained = false;
};

Mode parseModeName(const std::string& value) {
    if (value == "preview") return Mode::Preview;
    if (value == "sharpness") return Mode::Sharpness;
    if (value == "mimic") return Mode::Mimic;
    if (value == "depth-std") return Mode::DepthStd;
    if (value == "plane") return Mode::Plane;
    if (value == "regions") return Mode::Regions;
    if (value == "combined") return Mode::Combined;
    if (value == "size-distance") return Mode::SizeDistance;
    if (value == "turn") return Mode::Turn;
    if (value == "all") return Mode::All;
    throw std::runtime_error("Unbekannter Modus: " + value);
}

std::string modeName(Mode mode) {
    switch (mode) {
        case Mode::Preview: return "preview";
        case Mode::Sharpness: return "sharpness";
        case Mode::Mimic: return "mimic";
        case Mode::DepthStd: return "depth-std";
        case Mode::Plane: return "plane";
        case Mode::Regions: return "regions";
        case Mode::Combined: return "combined";
        case Mode::SizeDistance: return "size-distance";
        case Mode::Turn: return "turn";
        case Mode::All: return "all";
    }
    return "unknown";
}

void printUsage(const char* executable) {
    std::cout
        << "Aufruf: " << executable << " [--mode MODUS] [--model PFAD]\n\n"
        << "Modi:\n"
        << "  preview       Bisherige Kamera-, Gesichts- und Tiefenansicht\n"
        << "  sharpness     Laplace-Varianz innerhalb der Gesichtsregion\n"
        << "  mimic         Mimik: neutrale Pose (n), Ausdruck (e)\n"
        << "  depth-std     Standardabweichung gueltiger Tiefenwerte\n"
        << "  plane         Mittlere absolute Abweichung von z = ax + by + c\n"
        << "  regions       Tiefenwerte Auge 1, Auge 2 und Nase\n"
        << "  combined      Kantenschaerfe + Tiefenstreuung; r/f sammeln, t trainieren\n"
        << "  size-distance Gesichtsboxhoehe und Abstand\n"
        << "  turn          Tiefendifferenz Nase/Augen: frontal (n), gedreht (t)\n"
        << "  all           Alle Einzelmerkmale gleichzeitig anzeigen\n\n"
        << "Tasten: q/ESC beenden, s Messzeile in pr03_measurements.csv speichern.\n"
        << "Modellpfad: --model datei.onnx (Standard: face_detection_yunet_2023mar.onnx)\n";
}

ProgramOptions parseArguments(int argc, char** argv) {
    ProgramOptions options;
    bool positionalModelUsed = false;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else if (argument == "--mode") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Nach --mode fehlt der Modusname.");
            }
            options.mode = parseModeName(argv[++i]);
        } else if (argument == "--model") {
            if (i + 1 >= argc) {
                throw std::runtime_error("Nach --model fehlt der Dateipfad.");
            }
            options.modelPath = argv[++i];
        } else if (argument == "--preview" || argument == "--sharpness" ||
                   argument == "--mimic" || argument == "--depth-std" ||
                   argument == "--plane" || argument == "--regions" ||
                   argument == "--combined" || argument == "--size-distance" ||
                   argument == "--turn" || argument == "--all") {
            options.mode = parseModeName(argument.substr(2));
        } else if (!argument.empty() && argument[0] != '-' && !positionalModelUsed) {
            // Rueckwaertskompatibilitaet: ein einzelner Positionsparameter darf
            // weiterhin wie im bisherigen Programm den Modellpfad angeben.
            options.modelPath = argument;
            positionalModelUsed = true;
        } else {
            throw std::runtime_error("Unbekanntes Argument: " + argument);
        }
    }
    return options;
}

double calculateSharpnessVariance(const cv::Mat& rgb, const cv::Rect& faceBox) {
    const cv::Rect clipped = faceBox & cv::Rect(0, 0, rgb.cols, rgb.rows);
    if (rgb.empty() || clipped.width < 8 || clipped.height < 8) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    cv::Mat gray;
    cv::cvtColor(rgb(clipped), gray, cv::COLOR_BGR2GRAY);
    cv::Mat laplacian;
    cv::Laplacian(gray, laplacian, CV_64F, 3);

    cv::Scalar mean;
    cv::Scalar standardDeviation;
    cv::meanStdDev(laplacian, mean, standardDeviation);
    return standardDeviation[0] * standardDeviation[0];
}

std::vector<std::uint16_t> collectValidDepthValues(const cv::Mat& depthMm,
                                                   const cv::Rect& depthRoi,
                                                   int sampleStep = 1) {
    std::vector<std::uint16_t> values;
    if (depthMm.empty() || depthMm.type() != CV_16UC1 || depthRoi.empty()) {
        return values;
    }
    sampleStep = std::max(1, sampleStep);

    const cv::Rect clipped = depthRoi & cv::Rect(0, 0, depthMm.cols, depthMm.rows);
    if (clipped.empty()) {
        return values;
    }

    for (int y = clipped.y; y < clipped.y + clipped.height; y += sampleStep) {
        for (int x = clipped.x; x < clipped.x + clipped.width; x += sampleStep) {
            const std::uint16_t value = depthMm.at<std::uint16_t>(y, x);
            if (value > 0) {
                values.push_back(value);
            }
        }
    }
    return values;
}

DepthStatistics calculateDepthStatistics(const std::vector<std::uint16_t>& values) {
    DepthStatistics result;
    result.count = values.size();
    if (values.empty()) {
        return result;
    }

    // Welford-Verfahren: numerisch stabile Berechnung von Mittelwert und Varianz.
    double mean = 0.0;
    double sumSquaredDifferences = 0.0;
    std::size_t count = 0;
    for (const std::uint16_t rawValue : values) {
        ++count;
        const double value = static_cast<double>(rawValue);
        const double delta = value - mean;
        mean += delta / static_cast<double>(count);
        const double deltaAfterMeanUpdate = value - mean;
        sumSquaredDifferences += delta * deltaAfterMeanUpdate;
    }

    result.meanMm = mean;
    // Populations-Standardabweichung: alle Pixel der aktuellen Gesichtsregion
    // werden als betrachtete Grundgesamtheit ausgewertet.
    result.standardDeviationMm =
        std::sqrt(sumSquaredDifferences / static_cast<double>(count));
    return result;
}

double calculatePlaneMeanAbsoluteError(const cv::Mat& depthMm,
                                       const cv::Rect& depthRoi) {
    const cv::Rect roi = depthRoi & cv::Rect(0, 0, depthMm.cols, depthMm.rows);
    if (depthMm.empty() || depthMm.type() != CV_16UC1 || roi.width < 5 || roi.height < 5) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    // Wir fitten eine Ebene der Tiefenbildfunktion z = a*x + b*y + c.
    // Die Koordinaten werden auf die ROI-Mitte bezogen, damit die Zahlen kleiner sind.
    constexpr int sampleStep = 4;
    std::vector<cv::Vec3d> rows;
    std::vector<double> depths;
    for (int y = roi.y; y < roi.y + roi.height; y += sampleStep) {
        for (int x = roi.x; x < roi.x + roi.width; x += sampleStep) {
            const std::uint16_t value = depthMm.at<std::uint16_t>(y, x);
            if (value == 0) {
                continue;
            }
            rows.emplace_back(static_cast<double>(x - roi.x) - roi.width * 0.5,
                              static_cast<double>(y - roi.y) - roi.height * 0.5,
                              1.0);
            depths.push_back(static_cast<double>(value));
        }
    }

    if (rows.size() < 30) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    cv::Mat design(static_cast<int>(rows.size()), 3, CV_64F);
    cv::Mat observations(static_cast<int>(rows.size()), 1, CV_64F);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        design.at<double>(static_cast<int>(i), 0) = rows[i][0];
        design.at<double>(static_cast<int>(i), 1) = rows[i][1];
        design.at<double>(static_cast<int>(i), 2) = rows[i][2];
        observations.at<double>(static_cast<int>(i), 0) = depths[i];
    }

    cv::Mat coefficients;
    if (!cv::solve(design, observations, coefficients, cv::DECOMP_SVD)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double absoluteErrorSum = 0.0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const double fitted =
            coefficients.at<double>(0, 0) * rows[i][0] +
            coefficients.at<double>(1, 0) * rows[i][1] +
            coefficients.at<double>(2, 0);
        absoluteErrorSum += std::abs(depths[i] - fitted);
    }
    return absoluteErrorSum / static_cast<double>(rows.size());
}

double medianDepthAtRgbPoint(const cv::Mat& depthMm,
                             const cv::Point& rgbPoint,
                             const cv::Size& rgbSize,
                             int radius = 2) {
    if (depthMm.empty() || depthMm.type() != CV_16UC1) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const cv::Point center = mapPointBetweenSizes(rgbPoint, rgbSize, depthMm.size());
    std::vector<std::uint16_t> values;
    values.reserve(static_cast<std::size_t>((radius * 2 + 1) * (radius * 2 + 1)));
    for (int y = std::max(0, center.y - radius);
         y <= std::min(depthMm.rows - 1, center.y + radius); ++y) {
        for (int x = std::max(0, center.x - radius);
             x <= std::min(depthMm.cols - 1, center.x + radius); ++x) {
            const std::uint16_t value = depthMm.at<std::uint16_t>(y, x);
            if (value > 0) {
                values.push_back(value);
            }
        }
    }
    if (values.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const std::size_t middleIndex = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middleIndex, values.end());
    const double upperMiddle = values[middleIndex];
    if (values.size() % 2 == 1) {
        return upperMiddle;
    }
    const auto lowerMiddle = std::max_element(values.begin(), values.begin() + middleIndex);
    return (static_cast<double>(*lowerMiddle) + upperMiddle) * 0.5;
}

FaceFeatures analyzeFace(const cv::Mat& rgb,
                         const cv::Mat& depthMm,
                         const cv::Rect& faceBox,
                         const std::array<cv::Point, 5>& landmarks,
                         bool landmarksValid,
                         Mode mode) {
    FaceFeatures features;
    features.boxRgb = faceBox;
    features.landmarksRgb = landmarks;
    features.landmarksValid = landmarksValid;
    features.faceHeightPx = static_cast<double>(faceBox.height);

    const bool allFeatures = mode == Mode::All;
    const bool needSharpness = allFeatures || mode == Mode::Sharpness || mode == Mode::Combined;
    const bool needDepthStatistics = allFeatures || mode == Mode::DepthStd || mode == Mode::Combined;
    const bool needPlaneFit = allFeatures || mode == Mode::Plane;
    const bool needLandmarkDepth = allFeatures || mode == Mode::Regions || mode == Mode::Turn;

    if (needSharpness) {
        features.sharpnessVariance = calculateSharpnessVariance(rgb, faceBox);
    }

    if (needDepthStatistics || needPlaneFit) {
        const cv::Rect depthRoi = mapRectBetweenSizes(faceBox, rgb.size(), depthMm.size());
        if (needDepthStatistics) {
            const std::vector<std::uint16_t> validDepthValues =
                collectValidDepthValues(depthMm, depthRoi);
            features.depthStats = calculateDepthStatistics(validDepthValues);
        }
        if (needPlaneFit) {
            features.planeMeanAbsoluteErrorMm =
                calculatePlaneMeanAbsoluteError(depthMm, depthRoi);
        }
    }

    // Der Mittelpunktwert wird in jedem Modus fuer die bisherige Distanzanzeige
    // benoetigt; --size-distance verwendet ihn zusaetzlich fuer das Produkt h*Z.
    const cv::Point faceCenter(faceBox.x + faceBox.width / 2,
                               faceBox.y + faceBox.height / 2);
    const DepthSample centerDepth = readDepthAtBoxCenter(depthMm, faceCenter, rgb.size());
    if (centerDepth.valueMm > 0) {
        features.faceDistanceMm = static_cast<double>(centerDepth.valueMm);
        features.sizeDistanceProduct = features.faceHeightPx * features.faceDistanceMm;
    }

    if (needLandmarkDepth && landmarksValid) {
        // YuNet-Reihenfolge laut bestehendem Projekt: rechtes/linkes Auge,
        // Nase, rechter/linker Mundwinkel. Hier werden Auge 1 und Auge 2 neutral benannt.
        features.eyeNoseDepthMm[0] =
            medianDepthAtRgbPoint(depthMm, landmarks[0], rgb.size());
        features.eyeNoseDepthMm[1] =
            medianDepthAtRgbPoint(depthMm, landmarks[1], rgb.size());
        features.eyeNoseDepthMm[2] =
            medianDepthAtRgbPoint(depthMm, landmarks[2], rgb.size());
    }
    return features;
}

const std::array<std::pair<int, int>, 10> LANDMARK_PAIRS = {{
    {0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2},
    {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}
}};

const std::array<std::string, 10> LANDMARK_PAIR_NAMES = {{
    "Auge1-Auge2", "Auge1-Nase", "Auge1-Mund1", "Auge1-Mund2", "Auge2-Nase",
    "Auge2-Mund1", "Auge2-Mund2", "Nase-Mund1", "Nase-Mund2", "Mund1-Mund2"
}};

bool createMimicDescriptor(const std::array<cv::Point, 5>& landmarks,
                           MimicDescriptor& descriptor) {
    const double eyeDx = static_cast<double>(landmarks[0].x - landmarks[1].x);
    const double eyeDy = static_cast<double>(landmarks[0].y - landmarks[1].y);
    const double eyeDistance = std::hypot(eyeDx, eyeDy);
    if (eyeDistance < 5.0) {
        return false;
    }
    for (std::size_t i = 0; i < LANDMARK_PAIRS.size(); ++i) {
        const auto [first, second] = LANDMARK_PAIRS[i];
        const cv::Point delta = landmarks[static_cast<std::size_t>(first)] -
                                landmarks[static_cast<std::size_t>(second)];
        descriptor.normalizedDistances[i] =
            std::hypot(static_cast<double>(delta.x), static_cast<double>(delta.y)) / eyeDistance;
    }
    return true;
}

double noseToEyesDepthDifference(const FaceFeatures& features) {
    const double eyeOne = features.eyeNoseDepthMm[0];
    const double eyeTwo = features.eyeNoseDepthMm[1];
    const double nose = features.eyeNoseDepthMm[2];
    if (!std::isfinite(eyeOne) || !std::isfinite(eyeTwo) || !std::isfinite(nose)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return nose - (eyeOne + eyeTwo) * 0.5;
}

std::string metricText(double value, const std::string& unit = "") {
    if (!std::isfinite(value)) {
        return "n/a";
    }
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(1) << value << unit;
    return stream.str();
}

bool csvFileNeedsHeader(const std::string& path) {
    std::error_code error;
    const bool exists = std::filesystem::exists(path, error);
    if (error) {
        throw std::runtime_error("CSV-Datei kann nicht geprueft werden: " + path);
    }
    if (!exists) {
        return true;
    }
    const auto size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("Groesse der CSV-Datei kann nicht gelesen werden: " + path);
    }
    return size == 0;
}

void writeCsvNumber(std::ostream& output, double value) {
    // Leere CSV-Zelle statt des Anzeigetextes "n/a": numerisch besser auswertbar.
    if (std::isfinite(value)) {
        output << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    }
}

bool appendMeasurementCsv(const std::string& mode, const FaceFeatures& features) {
    const std::string path = "pr03_measurements.csv";
    const bool writeHeader = csvFileNeedsHeader(path);
    std::ofstream output(path, std::ios::app);
    if (!output) {
        std::cerr << "CSV-Datei konnte nicht geschrieben werden: " << path << '\n';
        return false;
    }
    if (writeHeader) {
        output << "mode,sharpness_laplacian_variance,depth_mean_mm,depth_std_mm,"
                  "plane_mean_abs_error_mm,left_eye_mm,right_eye_mm,nose_mm,"
                  "face_height_px,face_distance_mm,height_times_distance\n";
    }

    output << mode << ',';
    writeCsvNumber(output, features.sharpnessVariance);
    output << ',';
    writeCsvNumber(output, features.depthStats.meanMm);
    output << ',';
    writeCsvNumber(output, features.depthStats.standardDeviationMm);
    output << ',';
    writeCsvNumber(output, features.planeMeanAbsoluteErrorMm);
    for (double value : features.eyeNoseDepthMm) {
        output << ',';
        writeCsvNumber(output, value);
    }
    output << ',';
    writeCsvNumber(output, features.faceHeightPx);
    output << ',';
    writeCsvNumber(output, features.faceDistanceMm);
    output << ',';
    writeCsvNumber(output, features.sizeDistanceProduct);
    output << '\n';
    output.flush();

    if (!output) {
        std::cerr << "Fehler beim Schreiben der CSV-Datei: " << path << '\n';
        return false;
    }
    std::cout << "Messwerte gespeichert: " << path << '\n';
    return true;
}

bool appendCombinedSampleCsv(bool isReal, double sharpness, double depthStd) {
    const std::string path = "pr03_combined_samples.csv";
    const bool writeHeader = csvFileNeedsHeader(path);
    std::ofstream output(path, std::ios::app);
    if (!output) {
        std::cerr << "CSV-Datei konnte nicht geschrieben werden: " << path << '\n';
        return false;
    }
    if (writeHeader) {
        output << "label,sharpness_laplacian_variance,depth_std_mm\n";
    }
    output << (isReal ? "real" : "fake") << ',';
    writeCsvNumber(output, sharpness);
    output << ',';
    writeCsvNumber(output, depthStd);
    output << '\n';
    output.flush();
    if (!output) {
        std::cerr << "Fehler beim Schreiben der CSV-Datei: " << path << '\n';
        return false;
    }
    return true;
}

std::string resolveModelPath(const std::string& requestedPath, const char* executable) {
    namespace fs = std::filesystem;
    const fs::path requested(requestedPath);

    if (requested.is_absolute()) {
        if (fs::is_regular_file(requested)) {
            return requested.lexically_normal().string();
        }
        throw std::runtime_error("YuNet-Modell nicht gefunden: " + requested.string());
    }

    // Zuerst relativ zum aktuellen Arbeitsverzeichnis suchen, danach neben der EXE.
    if (fs::is_regular_file(requested)) {
        return fs::absolute(requested).lexically_normal().string();
    }

    const fs::path executablePath = fs::absolute(executable).parent_path();
    const fs::path besideExecutable = executablePath / requested;
    const fs::path projectRoot = executablePath.parent_path() / requested;
    if (fs::is_regular_file(besideExecutable)) {
        return besideExecutable.lexically_normal().string();
    }
    if (fs::is_regular_file(projectRoot)) {
        return projectRoot.lexically_normal().string();
    }

    throw std::runtime_error(
        "YuNet-Modell nicht gefunden. Gepruefte Pfade: " +
        fs::absolute(requested).lexically_normal().string() + ", " +
        besideExecutable.lexically_normal().string() + " und " +
        projectRoot.lexically_normal().string() +
        ". Bitte --model mit einem gueltigen Pfad angeben.");
}

bool trainCombinedCentroid(const std::vector<CombinedSample>& samples,
                           CombinedModel& model) {
    std::vector<const CombinedSample*> realSamples;
    std::vector<const CombinedSample*> fakeSamples;
    for (const CombinedSample& sample : samples) {
        (sample.isReal ? realSamples : fakeSamples).push_back(&sample);
    }
    if (realSamples.size() < 2 || fakeSamples.size() < 2) {
        return false;
    }

    const auto calculateMean = [](const std::vector<const CombinedSample*>& group) {
        std::array<double, 2> mean{};
        for (const CombinedSample* sample : group) {
            mean[0] += sample->sharpness;
            mean[1] += sample->depthStd;
        }
        mean[0] /= static_cast<double>(group.size());
        mean[1] /= static_cast<double>(group.size());
        return mean;
    };
    model.realMean = calculateMean(realSamples);
    model.fakeMean = calculateMean(fakeSamples);

    // Gepoolte Streuung skaliert beide Merkmale auf vergleichbare Groessenordnungen.
    std::array<double, 2> squaredErrorSum{};
    for (const CombinedSample* sample : realSamples) {
        squaredErrorSum[0] += std::pow(sample->sharpness - model.realMean[0], 2.0);
        squaredErrorSum[1] += std::pow(sample->depthStd - model.realMean[1], 2.0);
    }
    for (const CombinedSample* sample : fakeSamples) {
        squaredErrorSum[0] += std::pow(sample->sharpness - model.fakeMean[0], 2.0);
        squaredErrorSum[1] += std::pow(sample->depthStd - model.fakeMean[1], 2.0);
    }
    const std::size_t degreesOfFreedom = realSamples.size() + fakeSamples.size() - 2;
    for (std::size_t feature = 0; feature < 2; ++feature) {
        const double pooledStd =
            std::sqrt(squaredErrorSum[feature] / static_cast<double>(degreesOfFreedom));
        model.scale[feature] = std::max(1.0, pooledStd);
    }
    model.trained = true;
    return true;
}

std::string classifyCombined(const FaceFeatures& features,
                             const CombinedModel& model,
                             double& distanceReal,
                             double& distanceFake) {
    if (!model.trained || !std::isfinite(features.sharpnessVariance) ||
        !std::isfinite(features.depthStats.standardDeviationMm)) {
        return "nicht verfuegbar";
    }
    const std::array<double, 2> values = {
        features.sharpnessVariance, features.depthStats.standardDeviationMm
    };
    double squaredReal = 0.0;
    double squaredFake = 0.0;
    for (std::size_t feature = 0; feature < 2; ++feature) {
        squaredReal += std::pow((values[feature] - model.realMean[feature]) /
                                model.scale[feature], 2.0);
        squaredFake += std::pow((values[feature] - model.fakeMean[feature]) /
                                model.scale[feature], 2.0);
    }
    distanceReal = std::sqrt(squaredReal);
    distanceFake = std::sqrt(squaredFake);
    return distanceReal <= distanceFake ? "REAL" : "FAKE";
}

std::string formatFeatureSummary(Mode mode, const FaceFeatures& features) {
    std::ostringstream text;
    text << std::fixed << std::setprecision(1);
    switch (mode) {
        case Mode::Preview:
            text << "Distanz: " << metricText(features.faceDistanceMm, " mm");
            break;
        case Mode::Sharpness:
            text << "Laplacian-Varianz: " << metricText(features.sharpnessVariance);
            break;
        case Mode::DepthStd:
            text << "Tiefen-Stdabw.: "
                 << metricText(features.depthStats.standardDeviationMm, " mm")
                 << " | gueltige Pixel: " << features.depthStats.count;
            break;
        case Mode::Plane:
            text << "Mittlere Ebenenabweichung: "
                 << metricText(features.planeMeanAbsoluteErrorMm, " mm");
            break;
        case Mode::Regions:
            text << "Auge 1/2/Nase: "
                 << metricText(features.eyeNoseDepthMm[0], " mm") << " / "
                 << metricText(features.eyeNoseDepthMm[1], " mm") << " / "
                 << metricText(features.eyeNoseDepthMm[2], " mm");
            break;
        case Mode::SizeDistance:
            text << "Boxhoehe: " << metricText(features.faceHeightPx, " px")
                 << " | Abstand: " << metricText(features.faceDistanceMm, " mm")
                 << " | Produkt: " << metricText(features.sizeDistanceProduct);
            break;
        case Mode::Mimic:
            text << "Mimik: n = neutral speichern, e = Ausdruck vergleichen";
            break;
        case Mode::Turn:
            text << "Kopfdrehung: n = frontal speichern, t = gedreht vergleichen";
            break;
        case Mode::Combined:
            text << "Kombination: Kantenschaerfe + Tiefenstreuung";
            break;
        case Mode::All:
            text << "Schaerfe " << metricText(features.sharpnessVariance)
                 << " | Tiefen-Std "
                 << metricText(features.depthStats.standardDeviationMm, " mm")
                 << " | Ebene " << metricText(features.planeMeanAbsoluteErrorMm, " mm");
            break;
    }
    return text.str();
}

} // namespace

int main(int argc, char** argv) {
    try {
        const ProgramOptions options = parseArguments(argc, argv);
        if (options.help) {
            printUsage(argv[0]);
            return 0;
        }

        // 1. YuNet-ONNX-Modell laden.
        const std::string modelPath = resolveModelPath(options.modelPath, argv[0]);
        cv::dnn::Net faceDetector = cv::dnn::readNetFromONNX(modelPath);
        if (faceDetector.empty()) {
            throw std::runtime_error("ONNX-Modell konnte nicht geladen werden: " + modelPath);
        }
        faceDetector.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        faceDetector.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

        // 2. Bestehende DepthAI-Pipeline aus Praktikum 2 unveraendert aufbauen.
        dai::Pipeline pipeline;
        auto rgbCamera = pipeline.create<dai::node::Camera>()->build(dai::CameraBoardSocket::CAM_A);
        auto leftCamera = pipeline.create<dai::node::Camera>()->build(dai::CameraBoardSocket::CAM_B);
        auto rightCamera = pipeline.create<dai::node::Camera>()->build(dai::CameraBoardSocket::CAM_C);

        auto rgbOut = rgbCamera->requestOutput(
            std::make_pair(static_cast<std::uint32_t>(CAMERA_WIDTH),
                           static_cast<std::uint32_t>(CAMERA_HEIGHT)),
            dai::ImgFrame::Type::BGR888i,
            dai::ImgResizeMode::CROP,
            CAMERA_FPS);

        auto leftOut = leftCamera->requestOutput(
            std::make_pair(static_cast<std::uint32_t>(CAMERA_WIDTH),
                           static_cast<std::uint32_t>(CAMERA_HEIGHT)),
            dai::ImgFrame::Type::GRAY8,
            dai::ImgResizeMode::CROP,
            CAMERA_FPS);

        auto rightOut = rightCamera->requestOutput(
            std::make_pair(static_cast<std::uint32_t>(CAMERA_WIDTH),
                           static_cast<std::uint32_t>(CAMERA_HEIGHT)),
            dai::ImgFrame::Type::GRAY8,
            dai::ImgResizeMode::CROP,
            CAMERA_FPS);

        auto stereo = pipeline.create<dai::node::StereoDepth>();
        stereo->setOutputSize(CAMERA_WIDTH, CAMERA_HEIGHT);
        stereo->setRectification(true);
        stereo->setLeftRightCheck(true);
        stereo->setExtendedDisparity(true);
        stereo->setDepthAlign(dai::CameraBoardSocket::CAM_A);
        leftOut->link(stereo->left);
        rightOut->link(stereo->right);

        auto sync = pipeline.create<dai::node::Sync>();
        sync->setSyncThreshold(std::chrono::milliseconds(20));
        rgbOut->link(sync->inputs["rgb"]);
        stereo->depth.link(sync->inputs["depth"]);
        auto syncQueue = sync->out.createOutputQueue(4, false);

        std::cout << "Modus: " << modeName(options.mode) << '\n'
                  << "YuNet-Modell: " << modelPath << '\n'
                  << "Eingabe fuer das NN: " << TARGET_WIDTH << "x" << TARGET_HEIGHT
                  << " (Padding: " << paddedDimension(TARGET_WIDTH) << "x"
                  << paddedDimension(TARGET_HEIGHT) << ")\n"
                  << "RGB/Depth-Synchronisierung: 20 ms Toleranz\n"
                  << "Starte DepthAI-Pipeline ..." << std::endl;

        pipeline.start();
        std::cout << "Kamera bereit. q/ESC beendet; s speichert aktuelle Messwerte.\n";
        if (options.mode == Mode::Mimic) {
            std::cout << "Mimik-Test: neutral schauen und 'n' druecken; dann Ausdruck zeigen und 'e' druecken.\n";
        } else if (options.mode == Mode::Turn) {
            std::cout << "Kopfdreh-Test: frontal schauen und 'n' druecken; Kopf drehen und 't' druecken.\n";
        } else if (options.mode == Mode::Combined) {
            std::cout << "Training: mehrere echte Gesichter mit 'r', Fake-Beispiele mit 'f' markieren; danach 't'.\n"
                      << "Mindestens zwei markierte Samples pro Klasse sind erforderlich.\n";
        }

        std::optional<MimicDescriptor> neutralMimic;
        std::optional<double> frontalNoseDepthDifference;
        std::vector<CombinedSample> combinedSamples;
        CombinedModel combinedModel;
        std::string interactionStatus = "Gesicht in die Kamera halten";
        std::string combinedPrediction = "noch nicht trainiert";
        double combinedDistanceReal = std::numeric_limits<double>::quiet_NaN();
        double combinedDistanceFake = std::numeric_limits<double>::quiet_NaN();

        while (pipeline.isRunning()) {
            auto messageGroup = syncQueue->get<dai::MessageGroup>();
            if (!messageGroup) {
                continue;
            }

            auto rgbFrame = messageGroup->get<dai::ImgFrame>("rgb");
            auto depthFrame = messageGroup->get<dai::ImgFrame>("depth");
            if (!rgbFrame || !depthFrame) {
                continue;
            }

            cv::Mat rgbOriginal = rgbFrame->getCvFrame();
            const cv::Mat depthMm = depthFrame->getCvFrame();
            if (rgbOriginal.empty() || depthMm.empty()) {
                continue;
            }
            if (rgbOriginal.type() != CV_8UC3) {
                throw std::runtime_error(
                    "Unerwartetes RGB-Bildformat. Erwartet wird CV_8UC3 (BGR, 8 Bit).");
            }
            if (depthMm.type() != CV_16UC1) {
                throw std::runtime_error(
                    "Unerwarteter Tiefenbild-Typ. Erwartet wird CV_16UC1 (16 Bit, mm).");
            }

            // Bestehende YuNet-Vorverarbeitung und Inferenz.
            const cv::Mat rgbSmall = cropAndResize(rgbOriginal);
            if (rgbSmall.empty()) {
                continue;
            }
            const cv::Mat paddedInput = padYuNetInput(rgbSmall);
            const cv::Mat inputBlob = cv::dnn::blobFromImage(
                paddedInput, 1.0, paddedInput.size(), cv::Scalar(), false, false, CV_32F);
            faceDetector.setInput(inputBlob);
            std::vector<cv::Mat> rawOutputs;
            faceDetector.forward(rawOutputs, YUNET_OUTPUT_NAMES);

            const std::vector<Detection> candidates =
                decodeYuNetOutput(rawOutputs, rgbSmall.size(), SCORE_THRESHOLD);
            const std::vector<Detection> finalDetections =
                applyYuNetNms(candidates, SCORE_THRESHOLD, NMS_THRESHOLD);

            std::vector<DepthOverlay> depthOverlays;
            std::optional<FaceFeatures> currentFeatures;
            std::string faceStatus = "Kein Gesicht erkannt";

            if (!finalDetections.empty()) {
                // Bei mehreren Gesichtern wird das groesste als Testperson verwendet.
                const auto largest = std::max_element(
                    finalDetections.begin(), finalDetections.end(),
                    [](const Detection& first, const Detection& second) {
                        return first.box.area() < second.box.area();
                    });

                const cv::Rect originalBox = mapBoxToOriginal(largest->box, rgbOriginal.size());
                if (!originalBox.empty()) {
                    std::array<cv::Point, 5> originalLandmarks{};
                    bool landmarksValid = true;
                    for (std::size_t i = 0; i < largest->landmarks.size(); ++i) {
                        const cv::Point2f& point = largest->landmarks[i];
                        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
                            point.x < 0.0F || point.x >= TARGET_WIDTH ||
                            point.y < 0.0F || point.y >= TARGET_HEIGHT) {
                            landmarksValid = false;
                            continue;
                        }
                        originalLandmarks[i] = mapPointToOriginal(point, rgbOriginal.size());
                    }

                    FaceFeatures features = analyzeFace(
                        rgbOriginal, depthMm, originalBox, originalLandmarks,
                        landmarksValid, options.mode);
                    currentFeatures = features;
                    faceStatus = "YuNet: " + cv::format("%.2f", largest->score);

                    cv::rectangle(rgbOriginal, originalBox, cv::Scalar(0, 255, 0), 2);
                    if (landmarksValid) {
                        for (const cv::Point& point : originalLandmarks) {
                            cv::circle(rgbOriginal, point, 4,
                                       cv::Scalar(0, 200, 255), cv::FILLED);
                        }
                    }

                    std::string distanceLabel = "Z: n/a";
                    if (std::isfinite(features.faceDistanceMm)) {
                        distanceLabel = "Z: " + metricText(features.faceDistanceMm, " mm");
                    }
                    const std::string label = faceStatus + " | " + distanceLabel;
                    cv::putText(rgbOriginal, label,
                                cv::Point(originalBox.x, std::max(20, originalBox.y - 10)),
                                cv::FONT_HERSHEY_SIMPLEX, 0.55,
                                cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

                    DepthOverlay overlay;
                    overlay.box = mapRectBetweenSizes(originalBox, rgbOriginal.size(), depthMm.size());
                    overlay.center = mapPointBetweenSizes(
                        cv::Point(originalBox.x + originalBox.width / 2,
                                  originalBox.y + originalBox.height / 2),
                        rgbOriginal.size(), depthMm.size());
                    overlay.label = label;
                    if (!overlay.box.empty()) {
                        depthOverlays.push_back(std::move(overlay));
                    }
                }
            }

            // HUD mit dem Messwert des aktuell ausgewaehlten Modus.
            std::vector<std::string> hudLines;
            hudLines.push_back("PR03 | Modus: " + modeName(options.mode));
            hudLines.push_back(faceStatus);
            if (currentFeatures.has_value()) {
                const FaceFeatures& features = *currentFeatures;
                hudLines.push_back(formatFeatureSummary(options.mode, features));
                if (options.mode == Mode::All) {
                    hudLines.push_back("Regionen Auge 1/2/Nase: " +
                        metricText(features.eyeNoseDepthMm[0], " / ") +
                        metricText(features.eyeNoseDepthMm[1], " / ") +
                        metricText(features.eyeNoseDepthMm[2], " mm"));
                    hudLines.push_back("Gesichtsboxhoehe x Distanz: " +
                        metricText(features.sizeDistanceProduct));
                }
                if (options.mode == Mode::Mimic) {
                    hudLines.push_back(interactionStatus);
                    hudLines.push_back("Landmarken: " +
                        std::string(features.landmarksValid ? "gueltig" : "ungueltig"));
                } else if (options.mode == Mode::Turn) {
                    hudLines.push_back("Nase - mittlere Augen-Tiefe: " +
                        metricText(noseToEyesDepthDifference(features), " mm"));
                    hudLines.push_back(interactionStatus);
                } else if (options.mode == Mode::Combined) {
                    hudLines.push_back("Samples REAL/FAKE: " +
                        std::to_string(std::count_if(combinedSamples.begin(), combinedSamples.end(),
                            [](const CombinedSample& sample) { return sample.isReal; })) + "/" +
                        std::to_string(std::count_if(combinedSamples.begin(), combinedSamples.end(),
                            [](const CombinedSample& sample) { return !sample.isReal; })));
                    hudLines.push_back("Modell: " + combinedPrediction);
                    hudLines.push_back(interactionStatus);
                }
            }

            for (std::size_t i = 0; i < hudLines.size(); ++i) {
                const int y = 25 + static_cast<int>(i) * 24;
                cv::putText(rgbOriginal, hudLines[i], cv::Point(12, y),
                            cv::FONT_HERSHEY_SIMPLEX, 0.58,
                            cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
            }

            cv::Mat depthColor = makeDepthVisualization(depthMm);
            drawDepthOverlays(depthColor, depthOverlays);
            cv::imshow("RGB - PR03 Merkmalsanalyse", rgbOriginal);
            cv::imshow("Depth - Tiefenbild mit Gesichtsregion", depthColor);

            const int key = cv::waitKey(1) & 0xFF;
            if (key == 'q' || key == 'Q' || key == 27) {
                break;
            }
            if (key == 's' && currentFeatures.has_value()) {
                appendMeasurementCsv(modeName(options.mode), *currentFeatures);
            }

            if (options.mode == Mode::Mimic && currentFeatures.has_value()) {
                MimicDescriptor currentDescriptor;
                const bool descriptorValid = currentFeatures->landmarksValid &&
                    createMimicDescriptor(currentFeatures->landmarksRgb, currentDescriptor);
                if (key == 'n') {
                    if (descriptorValid) {
                        neutralMimic = currentDescriptor;
                        interactionStatus = "Neutraler Ausgangszustand gespeichert";
                        std::cout << interactionStatus << '\n';
                    } else {
                        interactionStatus = "Landmarken ungueltig - Gesicht frontal ausrichten";
                    }
                } else if (key == 'e') {
                    if (!neutralMimic.has_value()) {
                        interactionStatus = "Zuerst neutralen Zustand mit 'n' speichern";
                    } else if (!descriptorValid) {
                        interactionStatus = "Aktuelle Landmarken ungueltig";
                    } else {
                        double sumAbsoluteChanges = 0.0;
                        std::cout << "Mimik-Aenderung (normierte Abstandsveraenderung):\n";
                        for (std::size_t i = 0; i < LANDMARK_PAIRS.size(); ++i) {
                            const double change = std::abs(
                                currentDescriptor.normalizedDistances[i] -
                                neutralMimic->normalizedDistances[i]);
                            sumAbsoluteChanges += change;
                            std::cout << "  " << LANDMARK_PAIR_NAMES[i] << ": "
                                      << metricText(change * 100.0, " % des Augenabstands") << '\n';
                        }
                        // Auge1-Auge2 ist die Normierungsbasis und deshalb immer 1.0;
                        // dieser Referenzabstand wird nicht in den Mittelwert aufgenommen.
                        const double meanChange =
                            sumAbsoluteChanges / static_cast<double>(LANDMARK_PAIRS.size() - 1);
                        interactionStatus = "Mittlere Aenderung: " +
                            metricText(meanChange * 100.0, " % des Augenabstands");
                        std::cout << interactionStatus << '\n';
                    }
                }
            }

            if (options.mode == Mode::Turn && currentFeatures.has_value()) {
                const double currentDifference = noseToEyesDepthDifference(*currentFeatures);
                if (key == 'n') {
                    if (std::isfinite(currentDifference)) {
                        frontalNoseDepthDifference = currentDifference;
                        interactionStatus = "Frontaler Ausgangswert gespeichert";
                        std::cout << interactionStatus << ": "
                                  << metricText(currentDifference, " mm") << '\n';
                    } else {
                        interactionStatus = "Keine gueltigen Tiefenwerte an Augen/Nase";
                    }
                } else if (key == 't') {
                    if (!frontalNoseDepthDifference.has_value()) {
                        interactionStatus = "Zuerst Frontalwert mit 'n' speichern";
                    } else if (std::isfinite(currentDifference)) {
                        const double change = currentDifference - *frontalNoseDepthDifference;
                        interactionStatus = "Aenderung Nase-Augen: " + metricText(change, " mm");
                        std::cout << interactionStatus << '\n';
                    } else {
                        interactionStatus = "Keine gueltigen Tiefenwerte an Augen/Nase";
                    }
                }
            }

            if (options.mode == Mode::Combined && currentFeatures.has_value()) {
                const FaceFeatures& features = *currentFeatures;
                const bool validFeatures = std::isfinite(features.sharpnessVariance) &&
                    std::isfinite(features.depthStats.standardDeviationMm);
                if ((key == 'r' || key == 'f') && validFeatures) {
                    const bool isReal = key == 'r';
                    const bool sampleWritten = appendCombinedSampleCsv(
                        isReal, features.sharpnessVariance,
                        features.depthStats.standardDeviationMm);
                    if (sampleWritten) {
                        combinedSamples.push_back({isReal, features.sharpnessVariance,
                                                   features.depthStats.standardDeviationMm});
                        interactionStatus = std::string("Sample als ") +
                            (isReal ? "REAL" : "FAKE") + " gespeichert";
                    } else {
                        interactionStatus = "CSV-Speichern fehlgeschlagen; Sample nicht uebernommen";
                    }
                    std::cout << interactionStatus << " | Schaerfe="
                              << metricText(features.sharpnessVariance) << " | Tiefen-Std="
                              << metricText(features.depthStats.standardDeviationMm, " mm") << '\n';
                    if (sampleWritten) {
                        combinedPrediction = "erneut trainieren mit 't'";
                    }
                } else if (key == 't') {
                    if (trainCombinedCentroid(combinedSamples, combinedModel)) {
                        interactionStatus = "Modell aus gelabelten Samples trainiert";
                        combinedPrediction = "bereit";
                        std::cout << "Centroid-Modell trainiert. REAL-Mittelwerte: Schaerfe="
                                  << metricText(combinedModel.realMean[0]) << ", Tiefen-Std="
                                  << metricText(combinedModel.realMean[1], " mm")
                                  << " | FAKE-Mittelwerte: Schaerfe="
                                  << metricText(combinedModel.fakeMean[0]) << ", Tiefen-Std="
                                  << metricText(combinedModel.fakeMean[1], " mm") << '\n';
                    } else {
                        interactionStatus = "Mindestens 2 REAL- und 2 FAKE-Samples benoetigt";
                    }
                }
                if (combinedModel.trained && validFeatures) {
                    combinedPrediction = classifyCombined(
                        features, combinedModel, combinedDistanceReal, combinedDistanceFake);
                    combinedPrediction += " (dR=" + metricText(combinedDistanceReal) +
                        ", dF=" + metricText(combinedDistanceFake) + ")";
                }
            }
        }

        pipeline.stop();
        pipeline.wait();
    } catch (const cv::Exception& e) {
        std::cerr << "OpenCV-Fehler: " << e.what() << std::endl;
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Fehler: " << e.what() << std::endl;
        return 1;
    }

    cv::destroyAllWindows();
    return 0;
}
