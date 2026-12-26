#ifndef RAIL_CAMERA_H
#define RAIL_CAMERA_H

// Known grid and orientation. All other information comes from grayscale pixels.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace lens {
constexpr int SIDE = 192;
using Frame = std::array<std::uint8_t, SIDE * SIDE>;
using Costs = std::array<std::array<int, 13>, 64>;

class Camera {
    static constexpr int CELL = SIDE / 8;
    static constexpr int D = 10;  // Average 2 x 2 patches in the central 20 x 20.
    using Patch = std::array<int, D * D>;
    using Templates = std::array<std::array<Patch, 13>, 2>;
    Templates sum{}, mean{};
    std::array<std::array<int, 13>, 2> count{};

    // Fit the crop offset using edge contrast along seven internal grid lines.
    static int offset(const Frame& image, int stride, int along) {
        int best = -1, answer = 0;
        for (int shift = -1; shift <= 1; ++shift) {
            int strength = 0;
            for (int i = CELL + shift; i < SIDE - 1; i += CELL)
                for (int j = 1; j < SIDE; j += 3) {
                    const int pos = i * stride + j * along;
                    strength += std::abs(image[pos] - image[pos - stride]);
                }
            if (strength > best) {
                best = strength;
                answer = shift;
            }
        }
        return answer;
    }

    static Patch thumbnail(const std::uint8_t* start) {
        Patch pixels;
        int total = 0;
        for (int y = 0; y < D; ++y) {
            const auto* p = start + 2 * y * SIDE;
            for (int x = 0; x < D; ++x, p += 2) {
                int v = (p[0] + p[1] + p[SIDE] + p[SIDE + 1] + 2) >> 2;
                pixels[y * D + x] = v;
                total += v;
            }
        }
        int level = (total + D * D / 2) / (D * D);
        for (int& v : pixels) v -= level;
        return pixels;
    }

    // Edges disappearing across most of a square are evidence that even a
    // nearly uniform patch might be something other than a blank square.
    static int visibility(const Frame& image, int x, int y) {
        int n = 0, total = 0;
        for (int edge : {x, x + CELL}) {
            if (edge < 2 || edge >= SIDE - 1) continue;
            for (int row = y + 4; row < y + CELL - 4; row += 2) {
                const int i = row * SIDE + edge;
                total += std::abs(image[i + 1] - image[i - 2]);
                ++n;
            }
        }
        for (int edge : {y, y + CELL}) {
            if (edge < 2 || edge >= SIDE - 1) continue;
            for (int col = x + 4; col < x + CELL - 4; col += 2) {
                const int i = edge * SIDE + col;
                total += std::abs(image[i + SIDE] - image[i - 2 * SIDE]);
                ++n;
            }
        }
        return std::clamp(total / n - 12, 0, 56);
    }

    template<class Fn>
    static void visit(const Frame& image, Fn fn) {
        const int dx = offset(image, 1, SIDE), dy = offset(image, SIDE, 1);
        for (int i = 0; i < 64; ++i) {
            int x = (i & 7) * CELL + dx, y = (7 - (i >> 3)) * CELL + dy;
            const auto* patch = image.data() + (y + 2) * SIDE + x + 2;
            fn(i, ((i & 7) + (i >> 3)) & 1, x, y, thumbnail(patch));
        }
    }

public:
    void observe(const Frame& image, const std::array<int, 64>& board) {
        visit(image, [&](int i, int tone, int, int, const Patch& p) {
            int label = board[i] + 6;
            if (label < 0 || label >= 13) throw std::runtime_error("bad camera label");
            int& n = count[tone][label];
            if (n >= 8000000) throw std::runtime_error("camera count limit");
            ++n;
            auto& u = sum[tone][label];
            for (int j = 0; j < D * D; ++j) u[j] += p[j];
        });
    }

    void finish() {
        for (int t = 0; t < 2; ++t) for (int k = 0; k < 13; ++k) {
            int n = count[t][k];
            if (!n) throw std::runtime_error("missing camera class");
            for (int j = 0; j < D * D; ++j) {
                int v = sum[t][k][j];
                mean[t][k][j] = (v >= 0 ? v + n / 2 : v - n / 2) / n;
            }
        }
    }

    Costs costs(const Frame& image) const {
        Costs out{};
        visit(image, [&](int i, int tone, int x, int y, const Patch& p) {
            auto& row = out[i];
            for (int k = 0; k < 13; ++k) {
                int error = 0;
                const auto& u = mean[tone][k];
                for (int j = 0; j < D * D; ++j) {
                    int d = p[j] - u[j];
                    error += d * d;
                }
                row[k] = error / (D * D);
            }
            const int best = *std::min_element(row.begin(), row.end());
            const int seen = visibility(image, x, y);
            // Bounded contrast against the best template. Reduce confidence
            // on blurred or occluded patches. These are costs, not probabilities.
            for (int& loss : row)
                loss = (1024 * (loss - best) / (64 + loss + 3 * best)) * seen / 56;
        });
        return out;
    }

    // Keep counts and sums to support exact integer updates after reload.
    void write(std::ostream& f) const {
        for (int t = 0; t < 2; ++t) for (int k = 0; k < 13; ++k) {
            f << count[t][k];
            for (int v : sum[t][k]) f << ' ' << v;
            f << '\n';
        }
    }
    void read(std::istream& f) {
        for (int t = 0; t < 2; ++t) for (int k = 0; k < 13; ++k) {
            int& n = count[t][k];
            if (!(f >> n) || n <= 0 || n > 8000000)
                throw std::runtime_error("bad camera count");
            for (int& v : sum[t][k]) {
                if (!(f >> v) || v < -255 * n || v > 255 * n)
                    throw std::runtime_error("bad camera sum");
            }
        }
        finish();
    }
};
} // namespace lens
#endif
