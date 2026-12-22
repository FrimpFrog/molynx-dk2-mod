//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Resizes a 32-bit picture with straight alpha (top byte). Game-independent, unit-tested.
// Catmull-Rom when it grows, widened to cover every source pixel when it shrinks; colours are weighted by alpha, so the
// glow round the letters gets no dark or light rim.
//
#pragma once
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace soles_logo {
    struct Tap { int first; std::vector<float> w; };

    inline float cubic(float x) {
        x = std::fabs(x);
        if (x < 1) return 1.5f * x * x * x - 2.5f * x * x + 1;
        if (x < 2) return -0.5f * x * x * x + 2.5f * x * x - 4 * x + 2;
        return 0;
    }

    inline std::vector<Tap> taps(int from, int to) {
        std::vector<Tap> out(to);
        float step = (float) from / to, wide = step > 1 ? step : 1;
        for (int i = 0; i < to; i++) {
            float c = (i + 0.5f) * step - 0.5f, sum = 0;
            int a = (int) std::ceil(c - 2 * wide), b = (int) std::floor(c + 2 * wide);
            out[i].first = a;
            for (int k = a; k <= b; k++) { float v = cubic((k - c) / wide); out[i].w.push_back(v); sum += v; }
            for (float &v : out[i].w) v /= sum;
        }
        return out;
    }

    inline void resample(const uint8_t *src, int sw, int sh, int pitch, uint32_t *dst, int dw, int dh) {
        std::vector<float> mid((size_t) dw * sh * 4, 0.0f);              // premultiplied, one direction done
        std::vector<Tap> tx = taps(sw, dw), ty = taps(sh, dh);
        for (int y = 0; y < sh; y++) {
            const uint8_t *row = src + (ptrdiff_t) y * pitch;
            for (int x = 0; x < dw; x++) {
                float *o = &mid[((size_t) y * dw + x) * 4];
                for (size_t k = 0; k < tx[x].w.size(); k++) {
                    int sx = tx[x].first + (int) k;
                    if (sx < 0 || sx >= sw) continue;                    // outside the art: transparent
                    const uint8_t *p = row + sx * 4;
                    float a = p[3] * tx[x].w[k];
                    o[0] += p[0] * a; o[1] += p[1] * a; o[2] += p[2] * a; o[3] += a;
                }
            }
        }
        auto byte = [](float v) { return (uint32_t) (v < 0 ? 0 : v > 255 ? 255 : v + 0.5f); };
        for (int y = 0; y < dh; y++)
            for (int x = 0; x < dw; x++) {
                float s[4] = {0, 0, 0, 0};
                for (size_t k = 0; k < ty[y].w.size(); k++) {
                    int sy = ty[y].first + (int) k;
                    if (sy < 0 || sy >= sh) continue;
                    const float *m = &mid[((size_t) sy * dw + x) * 4];
                    for (int c = 0; c < 4; c++) s[c] += m[c] * ty[y].w[k];
                }
                dst[(size_t) y * dw + x] = s[3] < 0.5f ? 0
                    : byte(s[0] / s[3]) | byte(s[1] / s[3]) << 8 | byte(s[2] / s[3]) << 16 | byte(s[3]) << 24;
            }
    }
}
