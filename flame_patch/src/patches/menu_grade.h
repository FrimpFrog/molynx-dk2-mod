//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// The main menu's look: warm light, a soft glow round the lamp and torches, darker edges and red fog
// that rolls over the floor and drifts through the hall.
// Works on the finished 3D picture (32-bit, B G R X), in place, before the menu's text is drawn on it.
// Game-independent: tested and previewed outside the game (tests/engine/menu_grade_tool.cpp).
//
// Everything is worked out on a coarse grid (one node per 8 x 8 pixels) and spread over the pixels with SSE2:
//   out = in * gain(x, y) + add(x, y),   gain = light * (1 - fog),   add = fog colour * fog + glow of the bright spots
//
#pragma once
#include <emmintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace soles_menu {
    struct Look {
        float light = 1.34f, edge = 0.80f;        // gain at the light's centre and at the corners
        float cx = 0.50f, cy = 0.56f;             // where the light sits: the lamp over the table (part of width, height)
        float fog = 0.82f;                        // how thick the thickest fog gets (0 = none, 1 = hides the room)
        float deep[3] = {13.0f, 14.0f, 100.0f};   // B G R of the fog in the dark
        float lit[3] = {40.0f, 52.0f, 172.0f};    // B G R of the fog near the lamp
        float horizon = 0.50f;                    // eye level in the picture: the floor's fog runs towards it
        float glow[3] = {0.30f, 0.52f, 0.95f};    // B G R of the glow round bright spots
        float bright = 118.0f;                    // a spot glows above this brightness
        float warm[3] = {0.93f, 0.985f, 1.06f};   // B G R balance of the light
    };

    class Grade {
        static constexpr int CELL = 8;
        int w = 0, h = 0, gw = 0, gh = 0;
        static constexpr int NOISE = 128;                  // side of the noise tile
        std::vector<float> base, seen, soft, tmp;          // per node: gain, bright spots (3), their blur (3)
        std::vector<float> noise, amount, tone, fire;      // the tile; per node: fog 0..1, its own light and shade, lamp light on it
        std::vector<float> key[3];                         // the fog now moves from key 0 to key 1 while key 2 is worked out
        int part = 0; float keyTime = 0;
        static constexpr int PARTS = 6;                    // frames per key: spreads the work, and the fog is slow anyway
        std::vector<int16_t> mul, add;                     // per node B G R X, 1/128 units
        Look L;

        void makeNoise() {                                 // value noise, one octave, seamless
            noise.resize(NOISE * NOISE);
            uint32_t k = 0x9E3779B9u;
            for (float &v : noise) { k ^= k << 13; k ^= k >> 17; k ^= k << 5; v = (float) (k & 0xFFFF) / 65535.0f; }
        }
        float at(float x, float y) const {
            float fx = std::floor(x), fy = std::floor(y);
            int x0 = (int) fx & (NOISE - 1), y0 = (int) fy & (NOISE - 1), x1 = (x0 + 1) & (NOISE - 1), y1 = (y0 + 1) & (NOISE - 1);
            float u = x - fx, v = y - fy;
            u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v);
            float a = noise[y0 * NOISE + x0], b = noise[y0 * NOISE + x1], c = noise[y1 * NOISE + x0], d = noise[y1 * NOISE + x1];
            return a + (b - a) * u + (c - a + (a - b - c + d) * u) * v;
        }
        // billows: four octaves, each bent by the one before so that they curl
        float billow(float x, float y, float t) const {
            float a = at(x + t * 0.10f, y - t * 0.03f);
            float b = at(x * 2.1f + a * 1.6f - t * 0.13f, y * 2.1f + 17.3f + a * 1.1f);
            float c = at(x * 4.3f + b * 1.5f + 41.1f, y * 4.3f - t * 0.22f + b);
            float d = at(x * 8.9f + c + 7.7f + t * 0.2f, y * 8.9f + 3.1f);
            return a * 0.42f + b * 0.29f + c * 0.18f + d * 0.11f;
        }
        static float step(float lo, float hi, float x) { x = std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f); return x * x * (3 - 2 * x); }

        // the fog: three flat sheets over the floor, seen in perspective (so it lies down and comes towards the eye), and a
        // thin bank that hangs in the hall behind the table. Worked out on every other node, the rest are averages.
        void fogRows(std::vector<float> &out, float t, int y0, int y1) {
            float aspect = (float) w / h;
            for (int y = y0 & ~1; y < y1; y += 2) for (int x = 0; x < gw; x += 2) {
                float u = (float) x * CELL / w, v = (float) y * CELL / h, clear = 1, below = v - L.horizon, shade = 0.5f;
                if (below > 0.02f) {
                    static const float up[3] = {1.0f, 0.80f, 0.62f}, thick[3] = {0.62f, 0.50f, 0.36f}, wind[3] = {0.16f, -0.11f, 0.22f};
                    for (int k = 0; k < 3; k++) {
                        float z = 0.55f * up[k] / below, X = (u - 0.5f) * aspect * z;
                        float n = billow(X * 2.9f + wind[k] * t + k * 31.7f, z * 3.4f - 0.09f * t + k * 11.3f, t);
                        float level = step(9.0f, 2.2f, z);                                 // far away it blends into a level bank
                        n = 0.5f + (n - 0.5f) * level;
                        if (k == 0) shade = n;
                        clear *= 1 - thick[k] * (0.18f + 0.82f * step(0.37f, 0.63f, n)) * step(0.02f, 0.20f, below);
                    }
                }
                float n = billow(u * aspect * 4.2f + 0.06f * t, v * 6.0f + 0.07f * t + 71.0f, t * 0.7f);
                float hall = step(0.06f, 0.42f, v) * step(0.86f, 0.60f, v);
                shade = shade * 0.6f + n * 0.4f;
                clear *= 1 - 0.46f * hall * step(0.40f, 0.64f, n);
                // the table and its map stay readable: the fog parts round them
                float tx = (u - 0.5f) / 0.33f, ty = (v - 0.765f) / 0.105f, table = step(1.45f, 0.70f, std::sqrt(tx * tx + ty * ty));
                float *o = &out[((size_t) (y / 2) * ((gw + 1) / 2) + x / 2) * 2];
                o[0] = (1 - clear) * (1 - 0.80f * table);
                o[1] = shade;
            }
        }

        void makeFog(float t) {
            size_t n = (size_t) ((gw + 1) / 2) * ((gh + 1) / 2) * 2;
            if (key[0].size() != n) {                      // first frame at this size: all three keys at once
                for (int k = 0; k < 3; k++) { key[k].assign(n, 0); fogRows(key[k], t, 0, gh); }
                part = 0; keyTime = t;
            }
            int rows = (gh + PARTS * 2 - 1) / (PARTS * 2) * 2, y0 = part * rows;
            fogRows(key[2], keyTime, std::min(y0, gh), std::min(y0 + rows, gh));
            float f = (float) (part + 1) / PARTS;
            int hw = (gw + 1) / 2, hh = (gh + 1) / 2;
            for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
                int X = x / 2, Y = y / 2, X1 = std::min(hw - 1, X + (x & 1)), Y1 = std::min(hh - 1, Y + (y & 1));
                size_t q[4] = {(size_t) (Y * hw + X) * 2, (size_t) (Y * hw + X1) * 2, (size_t) (Y1 * hw + X) * 2, (size_t) (Y1 * hw + X1) * 2};
                float a[2] = {0, 0};
                for (size_t i : q) for (int c = 0; c < 2; c++) a[c] += key[0][i + c] + (key[1][i + c] - key[0][i + c]) * f;
                amount[(size_t) y * gw + x] = a[0] * 0.25f;
                tone[(size_t) y * gw + x] = 0.55f + 1.0f * step(0.30f, 0.72f, a[1] * 0.25f);
            }
            if (++part == PARTS) { part = 0; keyTime = t; key[0].swap(key[1]); key[1].swap(key[2]); }
        }

        void size(int W, int H) {
            w = W; h = H; gw = W / CELL + 2; gh = H / CELL + 2;
            size_t n = (size_t) gw * gh;
            if (noise.empty()) makeNoise();
            base.assign(n, 1); amount.assign(n, 0); tone.assign(n, 1); fire.assign(n, 0); seen.assign(n * 3, 0); soft.assign(n * 3, 0); tmp.assign(n * 3, 0);
            mul.assign(n * 4, 128); add.assign(n * 4, 0);
            for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
                float u = (float) x * CELL / W, v = (float) y * CELL / H;
                float dx = (u - L.cx) / 0.62f, dy = (v - L.cy) / 0.66f, r = std::min(1.0f, dx * dx + dy * dy);
                r = r * r * (3 - 2 * r);
                base[(size_t) y * gw + x] = L.light + (L.edge - L.light) * r;
                float lx = (u - 0.5f) / 0.42f, ly = (v - 0.60f) / 0.40f;
                fire[(size_t) y * gw + x] = std::exp(-(lx * lx + ly * ly) * 1.6f);
            }
        }

        void blur(std::vector<float> &a, int r) {          // two box passes each way
            auto line = [r](const float *s, float *d, int n, int step) {
                for (int c = 0; c < 3; c++) {
                    float sum = 0;
                    for (int i = -r; i <= r; i++) sum += s[std::clamp(i, 0, n - 1) * step + c];
                    for (int i = 0; i < n; i++) {
                        d[i * step + c] = sum / (2 * r + 1);
                        sum += s[std::min(n - 1, i + r + 1) * step + c] - s[std::max(0, i - r) * step + c];
                    }
                }
            };
            for (int p = 0; p < 2; p++) {
                for (int y = 0; y < gh; y++) line(&a[(size_t) y * gw * 3], &tmp[(size_t) y * gw * 3], gw, 3);
                for (int x = 0; x < gw; x++) line(&tmp[(size_t) x * 3], &a[(size_t) x * 3], gh, gw * 3);
            }
        }

    public:
        void look(const Look &l) { L = l; w = h = 0; }

        // px: top-left of the picture; `strength` of the light and `fogStrength` 0..1; `t` seconds
        void apply(uint8_t *px, int pitch, int W, int H, float strength, float fogStrength, float t) {
            if (W < 64 || H < 64 || strength <= 0) return;
            if (W != w || H != h) size(W, H);
            soft = seen;
            blur(soft, std::max(2, H / 150));
            if (fogStrength > 0) makeFog(t);
            for (size_t i = 0; i < base.size(); i++) {
                float g = 1 + (base[i] - 1) * strength;
                float f = std::min(1.0f, amount[i] * L.fog * fogStrength);
                for (int c = 0; c < 3; c++) {
                    float warm = 1 + (L.warm[c] - 1) * strength;
                    mul[i * 4 + c] = (int16_t) std::clamp(g * warm * (1 - f) * 128, 0.0f, 250.0f);
                    float glow = (soft[i * 3 + 2] * 0.6f + soft[i * 3 + 1] * 0.4f) * L.glow[c] * strength;
                    add[i * 4 + c] = (int16_t) std::clamp(((L.deep[c] + (L.lit[c] - L.deep[c]) * fire[i]) * tone[i] * f + glow * (1 - f * 0.5f)) * 128, 0.0f, 30000.0f);
                }
            }
            static const uint8_t B[4][4] = {{0, 8, 2, 10}, {12, 4, 14, 6}, {3, 11, 1, 9}, {15, 7, 13, 5}};
            const __m128i zero = _mm_setzero_si128();
            std::vector<int16_t> lm((size_t) gw * 4), la((size_t) gw * 4);
            for (int y = 0; y < H; y++) {
                int gy = y / CELL, fy = y % CELL;
                const int16_t *m0 = &mul[(size_t) gy * gw * 4], *m1 = m0 + gw * 4, *a0 = &add[(size_t) gy * gw * 4], *a1 = a0 + gw * 4;
                for (int i = 0; i < gw * 4; i++) {
                    lm[i] = (int16_t) (m0[i] + (m1[i] - m0[i]) * fy / CELL);
                    la[i] = (int16_t) (a0[i] + (a1[i] - a0[i]) * fy / CELL);
                }
                uint8_t *row = px + (ptrdiff_t) y * pitch;
                if (fy == CELL / 2)                        // remember this frame's bright spots, for the next one
                    for (int gx = 0; gx * CELL + CELL / 2 < W; gx++) {
                        const uint8_t *p = row + (gx * CELL + CELL / 2) * 4;
                        float lum = p[2] * 0.4f + p[1] * 0.5f + p[0] * 0.1f, k = std::max(0.0f, lum - L.bright) / (255 - L.bright);
                        float *s = &seen[((size_t) gy * gw + gx) * 3];
                        for (int c = 0; c < 3; c++) s[c] += (p[c] * k - s[c]) * 0.35f;      // eased: torches do not flicker the room
                    }
                const uint8_t *b = B[y & 3];
                __m128i d0 = _mm_setr_epi16(b[0] * 8, b[0] * 8, b[0] * 8, 0, b[1] * 8, b[1] * 8, b[1] * 8, 0);
                __m128i d1 = _mm_setr_epi16(b[2] * 8, b[2] * 8, b[2] * 8, 0, b[3] * 8, b[3] * 8, b[3] * 8, 0);
                int x = 0;
                for (int gx = 0; x + CELL <= W; gx++, x += CELL) {
                    __m128i m = _mm_loadl_epi64((const __m128i *) &lm[(size_t) gx * 4]), mn = _mm_loadl_epi64((const __m128i *) &lm[(size_t) gx * 4 + 4]);
                    __m128i a = _mm_loadl_epi64((const __m128i *) &la[(size_t) gx * 4]), an = _mm_loadl_epi64((const __m128i *) &la[(size_t) gx * 4 + 4]);
                    __m128i as = _mm_srai_epi16(_mm_sub_epi16(an, a), 3), ms = _mm_sub_epi16(mn, m);     // one pixel's step
                    __m128i av = _mm_unpacklo_epi64(a, _mm_add_epi16(a, as)), as2 = _mm_slli_epi16(_mm_unpacklo_epi64(as, as), 1);
                    __m128i mb = _mm_unpacklo_epi64(m, m), ms8 = _mm_unpacklo_epi64(zero, ms), ms2 = _mm_slli_epi16(_mm_unpacklo_epi64(ms, ms), 1);
                    for (int k = 0; k < 2; k++) {
                        __m128i s = _mm_loadu_si128((const __m128i *) (row + (x + k * 4) * 4));
                        __m128i lo = _mm_unpacklo_epi8(s, zero), hi = _mm_unpackhi_epi8(s, zero);
                        lo = _mm_mullo_epi16(lo, _mm_add_epi16(mb, _mm_srai_epi16(ms8, 3)));
                        lo = _mm_adds_epu16(_mm_adds_epu16(lo, _mm_max_epi16(av, zero)), d0);
                        ms8 = _mm_add_epi16(ms8, ms2); av = _mm_add_epi16(av, as2);
                        hi = _mm_mullo_epi16(hi, _mm_add_epi16(mb, _mm_srai_epi16(ms8, 3)));
                        hi = _mm_adds_epu16(_mm_adds_epu16(hi, _mm_max_epi16(av, zero)), d1);
                        ms8 = _mm_add_epi16(ms8, ms2); av = _mm_add_epi16(av, as2);
                        _mm_storeu_si128((__m128i *) (row + (x + k * 4) * 4), _mm_packus_epi16(_mm_srli_epi16(lo, 7), _mm_srli_epi16(hi, 7)));
                    }
                }
                for (; x < W; x++) {                       // the last few pixels of an odd width
                    uint8_t *p = row + x * 4; int gx = x / CELL, fx = x % CELL;
                    for (int c = 0; c < 3; c++) {
                        int m = lm[gx * 4 + c] + (lm[gx * 4 + 4 + c] - lm[gx * 4 + c]) * fx / CELL, a = la[gx * 4 + c] + (la[gx * 4 + 4 + c] - la[gx * 4 + c]) * fx / CELL;
                        p[c] = (uint8_t) std::min(255, (p[c] * m + a + b[x & 3] * 8) >> 7);
                    }
                }
            }
        }
    };
}
