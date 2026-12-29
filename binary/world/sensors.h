#pragma once
#include "../v1/pend.h"
namespace sensors {
using namespace v1;
using Frame = std::array<uint8_t,28>;

// Camera centroids in quarter-pixels, then four actual intensities per plane
// on fixed horizontal scan lines, then 8 raw signed samples per microphone.
// No angles, speeds, goal, evaluation, simulator key or future action.
inline Frame sense(Rig& r, Rng& noise) {
    Frame f{};
    std::array<uint8_t,Rig::SIDE * Rig::SIDE> image{};
    for (int j = 0; j < 2; ++j) {
        r.camera(j,image.data());
        auto xy = spot(image.data());
        f[2*j] = xy[0];
        f[2*j+1] = xy[1];
        for (int k = 0; k < 4; ++k)
            f[4+4*j+k] = image[(46+14*j)*Rig::SIDE + 29+2*k];
    }
    int8_t left[64], right[64];
    r.sound(left,right,noise);
    for (int k = 0; k < 8; ++k) {
        f[12+2*k] = uint8_t(left[k*8]);
        f[13+2*k] = uint8_t(right[k*8]);
    }
    return f;
}

} // namespace sensors
