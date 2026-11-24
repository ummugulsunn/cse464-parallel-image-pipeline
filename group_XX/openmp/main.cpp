// =============================================================
// CSE464 Parallel Programming - Term Project
// OpenMP version of the 3-stage image processing pipeline
//
//   1) Preprocess  : RGB -> Grayscale + normalization to [0, 1]
//   2) Process     : Sobel edge detection (3x3 kernel convolution,
//                    i.e. a small matrix multiply-accumulate per pixel)
//   3) Postprocess : Thresholding -> binary edge image (0 / 255)
//
// OpenMP techniques used:
//   - #pragma omp parallel for          : image rows are shared among threads
//   - schedule(static) / schedule(dynamic, CHUNK) : selected from the command line
//   - reduction(max: ...)               : global maximum gradient (stage 2)
//   - reduction(+: ...)                 : number of edge pixels   (stage 3)
//
// Every output pixel depends only on the input image, so rows can be
// processed independently with no race conditions. The two shared
// results (max and count) are combined safely with reductions.
//
// Usage : openmp_pipeline <input_image> [threads] [static|dynamic] [output_image]
// =============================================================

#include <opencv2/opencv.hpp>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

// ---------------- Pipeline parameters ----------------
const int   MIN_WIDTH  = 3840;   // 4K width  (mandatory minimum size)
const int   MIN_HEIGHT = 2160;   // 4K height
const int   REPEAT     = 5;      // timed runs, times are averaged
const int   WARMUP     = 1;      // untimed first run (caches, thread pool start-up)
const float THRESHOLD  = 0.25f;  // edge if gradient >= 25% of the max gradient
const int   CHUNK      = 16;     // rows per chunk for schedule(dynamic)

// Sobel kernels (3x3 matrices). Gx finds vertical edges, Gy horizontal edges.
const float KX[3][3] = {{-1.0f, 0.0f, 1.0f},
                        {-2.0f, 0.0f, 2.0f},
                        {-1.0f, 0.0f, 1.0f}};
const float KY[3][3] = {{-1.0f, -2.0f, -1.0f},
                        { 0.0f,  0.0f,  0.0f},
                        { 1.0f,  2.0f,  1.0f}};

// -------------------------------------------------------------
// Work done for ONE row in each stage. The parallel loops below
// only decide which thread handles which row.
// -------------------------------------------------------------

// Stage 1 for row y: Gray = (0.299 R + 0.587 G + 0.114 B) / 255
static inline void preprocess_row(const cv::Mat& bgr, cv::Mat& gray, int y) {
    const cv::Vec3b* in = bgr.ptr<cv::Vec3b>(y);
    float* out = gray.ptr<float>(y);
    for (int x = 0; x < bgr.cols; x++) {
        out[x] = (0.114f * in[x][0] + 0.587f * in[x][1] + 0.299f * in[x][2]) / 255.0f;
    }
}

// Stage 2 for row y: 3x3 kernel matrix multiply-accumulate per pixel.
// Returns the largest magnitude in this row.
static inline float sobel_row(const cv::Mat& gray, cv::Mat& mag, int y) {
    float* out = mag.ptr<float>(y);
    const int cols = gray.cols;
    float row_max = 0.0f;

    out[0] = 0.0f;           // border columns have no full neighborhood
    out[cols - 1] = 0.0f;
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
        if (m > row_max) row_max = m;
    }
    return row_max;
}

// Stage 3 for row y: normalize by max and threshold.
// Returns the number of edge pixels in this row.
static inline long long threshold_row(const cv::Mat& mag, float max_val, cv::Mat& out, int y) {
    const float* in = mag.ptr<float>(y);
    unsigned char* o = out.ptr<unsigned char>(y);
    const float limit = THRESHOLD * max_val;
    long long count = 0;
    for (int x = 0; x < mag.cols; x++) {
        bool edge = (max_val > 0.0f) && (in[x] >= limit);
        o[x] = edge ? 255 : 0;
        if (edge) count++;
    }
    return count;
}

// -------------------------------------------------------------
// STAGE 1 - PREPROCESS (parallel for, static or dynamic schedule)
// -------------------------------------------------------------
void preprocess(const cv::Mat& bgr, cv::Mat& gray, bool dynamic_sched) {
    if (dynamic_sched) {
        #pragma omp parallel for schedule(dynamic, CHUNK)
        for (int y = 0; y < bgr.rows; y++) preprocess_row(bgr, gray, y);
    } else {
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < bgr.rows; y++) preprocess_row(bgr, gray, y);
    }
}

// -------------------------------------------------------------
// STAGE 2 - PROCESS (parallel for + reduction(max))
// Each thread keeps a private max; OpenMP combines them at the end.
// -------------------------------------------------------------
float process_stage(const cv::Mat& gray, cv::Mat& mag, bool dynamic_sched) {
    const int rows = gray.rows;
    float max_val = 0.0f;

    // First and last rows are borders -> 0
    std::fill(mag.ptr<float>(0), mag.ptr<float>(0) + mag.cols, 0.0f);
    std::fill(mag.ptr<float>(rows - 1), mag.ptr<float>(rows - 1) + mag.cols, 0.0f);

    if (dynamic_sched) {
        #pragma omp parallel for schedule(dynamic, CHUNK) reduction(max: max_val)
        for (int y = 1; y < rows - 1; y++) max_val = std::max(max_val, sobel_row(gray, mag, y));
    } else {
        #pragma omp parallel for schedule(static) reduction(max: max_val)
        for (int y = 1; y < rows - 1; y++) max_val = std::max(max_val, sobel_row(gray, mag, y));
    }
    return max_val;
}

// -------------------------------------------------------------
// STAGE 3 - POSTPROCESS (parallel for + reduction(+))
// Each thread counts its own edge pixels; OpenMP sums the counts.
// -------------------------------------------------------------
long long postprocess(const cv::Mat& mag, float max_val, cv::Mat& out, bool dynamic_sched) {
    long long edge_count = 0;
    if (dynamic_sched) {
        #pragma omp parallel for schedule(dynamic, CHUNK) reduction(+: edge_count)
        for (int y = 0; y < mag.rows; y++) edge_count += threshold_row(mag, max_val, out, y);
    } else {
        #pragma omp parallel for schedule(static) reduction(+: edge_count)
        for (int y = 0; y < mag.rows; y++) edge_count += threshold_row(mag, max_val, out, y);
    }
    return edge_count;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <input_image> [threads] [static|dynamic] [output_image]\n";
        return 1;
    }
    int threads = (argc >= 3) ? std::atoi(argv[2]) : omp_get_max_threads();
    std::string sched = (argc >= 4) ? argv[3] : "static";
    std::string out_path = (argc >= 5) ? argv[4] : "output_openmp.png";
    if (threads < 1) threads = 1;
    if (sched != "static" && sched != "dynamic") {
        std::cerr << "Schedule must be 'static' or 'dynamic'\n";
        return 1;
    }
    const bool dynamic_sched = (sched == "dynamic");
    omp_set_num_threads(threads);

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

    // ---- Run the pipeline and average the times ----
    double t_pre = 0, t_proc = 0, t_post = 0;
    float max_val = 0;
    long long edges = 0;

    for (int r = 0; r < WARMUP + REPEAT; r++) {
        double t0 = omp_get_wtime();
        preprocess(img, gray, dynamic_sched);
        double t1 = omp_get_wtime();
        max_val = process_stage(gray, mag, dynamic_sched);
        double t2 = omp_get_wtime();
        edges = postprocess(mag, max_val, result, dynamic_sched);
        double t3 = omp_get_wtime();

        if (r < WARMUP) continue;  // do not count the warm-up run
        t_pre  += (t1 - t0) * 1000.0;
        t_proc += (t2 - t1) * 1000.0;
        t_post += (t3 - t2) * 1000.0;
    }
    t_pre /= REPEAT; t_proc /= REPEAT; t_post /= REPEAT;
    double t_total = t_pre + t_proc + t_post;

    cv::imwrite(out_path, result);

    // ---- Report ----
    std::printf("Version      : openmp (%d threads, schedule %s)\n", threads, sched.c_str());
    std::printf("Image        : %d x %d (%d pixels)\n", cols, rows, cols * rows);
    std::printf("Max gradient : %.4f   Edge pixels: %lld\n", max_val, edges);
    std::printf("Preprocess   : %9.3f ms\n", t_pre);
    std::printf("Process      : %9.3f ms\n", t_proc);
    std::printf("Postprocess  : %9.3f ms\n", t_post);
    std::printf("Total        : %9.3f ms (average of %d runs)\n", t_total, REPEAT);
    std::printf("CSV,openmp,%d,%s,%.3f,%.3f,%.3f,%.3f\n",
                threads, sched.c_str(), t_pre, t_proc, t_post, t_total);
    std::printf("Output saved : %s\n", out_path.c_str());
    return 0;
}
