// =============================================================
// CSE464 Parallel Programming - Term Project
// SERIAL version of the 3-stage image processing pipeline
//
//   1) Preprocess  : RGB -> Grayscale + normalization to [0, 1]
//   2) Process     : Sobel edge detection (3x3 kernel convolution,
//                    i.e. a small matrix multiply-accumulate per pixel)
//   3) Postprocess : Thresholding -> binary edge image (0 / 255)
//
// OpenCV is used ONLY to load / save images (cv::imread, cv::imwrite)
// and as a pixel container (cv::Mat). All three stages are written
// by hand with plain loops; no OpenCV processing functions are used.
// (cv::resize is called once, before timing, only if the input is
// smaller than 4K.)
//
// Usage : serial_pipeline <input_image> [output_image]
// =============================================================

#include <opencv2/opencv.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

// ---------------- Pipeline parameters ----------------
const int   MIN_WIDTH  = 3840;   // 4K width  (mandatory minimum size)
const int   MIN_HEIGHT = 2160;   // 4K height
const int   REPEAT     = 5;      // timed runs, times are averaged
const int   WARMUP     = 1;      // untimed first run (caches, page faults)
const float THRESHOLD  = 0.25f;  // edge if gradient >= 25% of the max gradient

// Sobel kernels (3x3 matrices). Gx finds vertical edges, Gy horizontal edges.
const float KX[3][3] = {{-1.0f, 0.0f, 1.0f},
                        {-2.0f, 0.0f, 2.0f},
                        {-1.0f, 0.0f, 1.0f}};
const float KY[3][3] = {{-1.0f, -2.0f, -1.0f},
                        { 0.0f,  0.0f,  0.0f},
                        { 1.0f,  2.0f,  1.0f}};

// Small helper: elapsed milliseconds between two time points
static double ms_between(std::chrono::high_resolution_clock::time_point a,
                         std::chrono::high_resolution_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// -------------------------------------------------------------
// STAGE 1 - PREPROCESS
// Gray = 0.299 R + 0.587 G + 0.114 B, then divided by 255 so the
// result is a float image in the range [0, 1].
// (OpenCV stores color pixels in B, G, R order.)
// -------------------------------------------------------------
void preprocess(const cv::Mat& bgr, cv::Mat& gray) {
    for (int y = 0; y < bgr.rows; y++) {
        const cv::Vec3b* in = bgr.ptr<cv::Vec3b>(y);
        float* out = gray.ptr<float>(y);
        for (int x = 0; x < bgr.cols; x++) {
            out[x] = (0.114f * in[x][0] + 0.587f * in[x][1] + 0.299f * in[x][2]) / 255.0f;
        }
    }
}

// -------------------------------------------------------------
// STAGE 2 - PROCESS (matrix multiplication part)
// For every pixel, the 3x3 neighborhood is multiplied element by
// element with the kernel matrices KX and KY and summed:
//     Gx = sum_ij KX[i][j] * P[y+i-1][x+j-1]
//     Gy = sum_ij KY[i][j] * P[y+i-1][x+j-1]
//     magnitude = sqrt(Gx^2 + Gy^2)
// Border pixels have no full neighborhood, so they are set to 0.
// Returns the largest magnitude (used to normalize in stage 3).
// -------------------------------------------------------------
float process_stage(const cv::Mat& gray, cv::Mat& mag) {
    const int rows = gray.rows, cols = gray.cols;
    float max_val = 0.0f;

    mag.setTo(0.0f);  // border pixels stay 0
    for (int y = 1; y < rows - 1; y++) {
        float* out = mag.ptr<float>(y);
        for (int x = 1; x < cols - 1; x++) {
            float gx = 0.0f, gy = 0.0f;
            for (int i = 0; i < 3; i++) {
                const float* row = gray.ptr<float>(y + i - 1);
                for (int j = 0; j < 3; j++) {
                    float p = row[x + j - 1];
                    gx += KX[i][j] * p;
                    gy += KY[i][j] * p;
                }
            }
            float m = std::sqrt(gx * gx + gy * gy);
            out[x] = m;
            if (m > max_val) max_val = m;
        }
    }
    return max_val;
}

// -------------------------------------------------------------
// STAGE 3 - POSTPROCESS
// The magnitude is normalized by the global maximum. Pixels at or
// above THRESHOLD become white (255), others black (0).
// Returns the number of edge (white) pixels.
// -------------------------------------------------------------
long long postprocess(const cv::Mat& mag, float max_val, cv::Mat& out) {
    long long edge_count = 0;
    const float limit = THRESHOLD * max_val;

    for (int y = 0; y < mag.rows; y++) {
        const float* in = mag.ptr<float>(y);
        unsigned char* o = out.ptr<unsigned char>(y);
        for (int x = 0; x < mag.cols; x++) {
            bool edge = (max_val > 0.0f) && (in[x] >= limit);
            o[x] = edge ? 255 : 0;
            if (edge) edge_count++;
        }
    }
    return edge_count;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <input_image> [output_image]\n";
        return 1;
    }
    std::string out_path = (argc >= 3) ? argv[2] : "output_serial.png";

    // ---- Load image (JPEG or PNG) ----
    cv::Mat img = cv::imread(argv[1], cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Failed to load image: " << argv[1] << "\n";
        return 1;
    }
    // The project requires at least 4K. Smaller images are scaled up
    // once here (input preparation, not part of the timed pipeline).
    if (img.cols < MIN_WIDTH || img.rows < MIN_HEIGHT) {
        cv::resize(img, img, cv::Size(MIN_WIDTH, MIN_HEIGHT), 0, 0, cv::INTER_LINEAR);
    }
    const int rows = img.rows, cols = img.cols;

    cv::Mat gray(rows, cols, CV_32F);
    cv::Mat mag(rows, cols, CV_32F);
    cv::Mat result(rows, cols, CV_8U);

    // ---- Run the pipeline REPEAT times and average the times ----
    double t_pre = 0, t_proc = 0, t_post = 0;
    float max_val = 0;
    long long edges = 0;

    for (int r = 0; r < WARMUP + REPEAT; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        preprocess(img, gray);
        auto t1 = std::chrono::high_resolution_clock::now();
        max_val = process_stage(gray, mag);
        auto t2 = std::chrono::high_resolution_clock::now();
        edges = postprocess(mag, max_val, result);
        auto t3 = std::chrono::high_resolution_clock::now();

        if (r < WARMUP) continue;  // do not count the warm-up run
        t_pre  += ms_between(t0, t1);
        t_proc += ms_between(t1, t2);
        t_post += ms_between(t2, t3);
    }
    t_pre /= REPEAT; t_proc /= REPEAT; t_post /= REPEAT;
    double t_total = t_pre + t_proc + t_post;

    cv::imwrite(out_path, result);

    // ---- Report ----
    std::printf("Version      : serial\n");
    std::printf("Image        : %d x %d (%d pixels)\n", cols, rows, cols * rows);
    std::printf("Max gradient : %.4f   Edge pixels: %lld\n", max_val, edges);
    std::printf("Preprocess   : %9.3f ms\n", t_pre);
    std::printf("Process      : %9.3f ms\n", t_proc);
    std::printf("Postprocess  : %9.3f ms\n", t_post);
    std::printf("Total        : %9.3f ms (average of %d runs)\n", t_total, REPEAT);
    std::printf("CSV,serial,1,-,%.3f,%.3f,%.3f,%.3f\n", t_pre, t_proc, t_post, t_total);
    std::printf("Output saved : %s\n", out_path.c_str());
    return 0;
}
