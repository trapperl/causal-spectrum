// The double pendulum, its camera and its two microphones. This is the outside
// world. The model never sees these angles or equations, only the fields.
#pragma once
#include <array>
#include <cmath>
#include "law.h"

namespace v1 {
struct Rig {
    // A slow, damped arm in light gravity, with a motor at each joint. Zero angle hangs down.
    double a1 = 0, a2 = 0, w1 = 0, w2 = 0;
    double strength = 1.0;
    static constexpr double G = 0.3, DAMP = 0.25, ELBOW = 0.5, TORQUE = 3.0, DT = 0.2;
    static constexpr int SIDE = 64;
    void push(int action) {  // 0 rest, 1/2 shoulder left/right, 3/4 elbow left/right
        double pull = (action % 2 ? -1 : 1) * TORQUE * strength;
        double u = action == 1 || action == 2 ? pull : 0;
        double e = action >= 3 ? pull / 2 : 0;
        const int sub = 40;
        double h = DT / sub;
        auto accel = [&](double x1, double x2, double v1, double v2, double& b1, double& b2) {
            double d = x1 - x2, c = std::cos(d), s = std::sin(d);
            // two unit masses on unit links
            double r1 = u - e - DAMP * v1 - ELBOW * (v1 - v2) - s * v2 * v2 - 2 * G * std::sin(x1);
            double r2 = e - ELBOW * (v2 - v1) + s * v1 * v1 - G * std::sin(x2);
            double det = 2 - c * c;
            b1 = (r1 - c * r2) / det;
            b2 = (2 * r2 - c * r1) / det;
        };
        for (int i = 0; i < sub; ++i) {  // midpoint rule
            double p, q, r, s;
            accel(a1, a2, w1, w2, p, q);
            accel(a1 + w1 * h / 2, a2 + w2 * h / 2, w1 + p * h / 2, w2 + q * h / 2, r, s);
            a1 += h * (w1 + p * h / 2);
            a2 += h * (w2 + q * h / 2);
            w1 += h * r;
            w2 += h * s;
        }
    }
    double x(int j) const { return std::sin(a1) + (j ? std::sin(a2) : 0); }
    double y(int j) const { return -std::cos(a1) - (j ? std::cos(a2) : 0); }  // up is positive
    double height() const { return y(1); }
    // How far both lights are from hanging straight up, 0 at the goal, 6 at worst.
    double off() const { return std::hypot(x(0), y(0) - 1) + std::hypot(x(1), y(1) - 2); }
    // One color plane per bob, soft round spots.
    void camera(int j, uint8_t* img) const {
        std::memset(img, 0, SIDE * SIDE);
        double cx = 32 + 14 * x(j), cy = 32 - 14 * y(j);
        for (int r = std::max(0, int(cy) - 4); r <= std::min(SIDE - 1, int(cy) + 5); ++r)
            for (int c = std::max(0, int(cx) - 4); c <= std::min(SIDE - 1, int(cx) + 5); ++c) {
                double d = (c - cx) * (c - cx) + (r - cy) * (r - cy);
                double v = 1.4 - d / 9;
                if (v > 0) img[r * SIDE + c] = uint8_t(255 * std::min(1.0, v));
            }
    }
    // 64 signed samples per ear. Each joint hums faster the faster it turns.
    double ph[2] = {0, 0};
    void sound(int8_t* left, int8_t* right, Rng& r) {
        for (int i = 0; i < 64; ++i) {
            double l = 0, m = 0;
            for (int j = 0; j < 2; ++j) {
                double speed = std::fabs(j ? w2 : w1);
                ph[j] += (0.04 + 0.16 * std::min(speed, 6.0)) * (j ? 1.0 : 0.45);
                double amp = 9 + 22 * std::min(speed, 3.0) / 3, pan = x(j) / 2;
                double s = amp * std::sin(ph[j]);
                l += s * (1 - pan);
                m += s * (1 + pan);
            }
            left[i] = int8_t(std::max(-127.0, std::min(127.0, l + r.below(5) - 2)));
            right[i] = int8_t(std::max(-127.0, std::min(127.0, m + r.below(5) - 2)));
        }
    }
};
// Generic measurements. Where the light sits in each color plane, to a quarter
// pixel, and how loud and how busy each ear is.
inline std::array<Sym,2> spot(const uint8_t* img) {
    i64 w = 0, cx = 0, cy = 0;
    for (int r = 0; r < 64; ++r)
        for (int c = 0; c < 64; ++c) {
            int v = img[r * 64 + c];
            w += v; cx += i64(v) * c; cy += i64(v) * r;
        }
    if (!w) return {0, 0};
    return {Sym((4 * cx + w / 2) / w), Sym((4 * cy + w / 2) / w)};
}
inline std::array<Sym,2> ear(const int8_t* s) {
    int loud = 0, cross = 0;
    for (int i = 0; i < 64; ++i) {
        loud += std::abs(int(s[i]));
        cross += i && (s[i] < 0) != (s[i-1] < 0);
    }
    return {Sym(std::min(15, loud / 160)), Sym(std::min(15, cross))};
}
}  // namespace v1
