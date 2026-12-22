//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// The stone panel behind the Portal Lures and Encyclopedia pages (no game headers: unit-tested and previewed on Linux).
//
// The game's menu text view starts each frame as "50% black" (RtGuiView_42C9B0: 0x80000000, or 0x8000 in 16 bit) and its
// letters REPLACE pixels: text colour + the letter's own coverage as alpha (0x006330B0, 0x00632DC0). So the panel is not
// painted first (the edges of the letters would let the scene through); it is laid UNDER the finished text, once, right
// before the view is uploaded: untouched pixels become the panel, letter pixels are blended over it.
// The look: dark slate with a bevelled, riveted iron frame, like the game's own control panel. Computed, no game art.
//

#ifndef SOLES_PAGE_PANEL_H
#define SOLES_PAGE_PANEL_H

#include <cstdint>
#include <vector>

namespace soles_panel {
    constexpr int TILE = 128;               // the stone repeats every 128 pixels
    constexpr uint32_t ALPHA = 0xE8;        // 91% solid: the dungeon still shows faintly behind

    struct Rect { int x0, y0, x1, y1; };    // x1, y1 exclusive

    inline uint32_t hash(uint32_t x, uint32_t y) {
        uint32_t h = x * 374761393u + y * 668265263u;
        h = (h ^ (h >> 13)) * 1274126177u;
        return h ^ (h >> 16);
    }
    // tiling value noise, 0..255; the cell is wide and low, so the stone runs in level streaks as the game's panel does
    inline int noise(int x, int y, int cw, int ch, uint32_t seed) {
        int gx = TILE / cw, gy = TILE / ch, ix = x / cw, iy = y / ch, fx = x % cw * 256 / cw, fy = y % ch * 256 / ch;
        auto v = [&](int a, int b) { return (int) (hash((uint32_t) (a % gx) + seed, (uint32_t) (b % gy)) & 0xFF); };
        int top = v(ix, iy) * (256 - fx) + v(ix + 1, iy) * fx, bot = v(ix, iy + 1) * (256 - fx) + v(ix + 1, iy + 1) * fx;
        return (top * (256 - fy) + bot * fy) >> 16;
    }

    struct Stone {
        uint8_t g[TILE][TILE];
        Stone() {
            for (int y = 0; y < TILE; ++y)
                for (int x = 0; x < TILE; ++x) {
                    int n = (noise(x, y, 32, 8, 11) * 5 + noise(x, y, 16, 4, 57) * 3 + noise(x, y, 4, 2, 91) * 2) / 10;
                    int up = (noise(x, (y + 1) % TILE, 32, 8, 11) * 5 + noise(x, (y + 1) % TILE, 16, 4, 57) * 3
                              + noise(x, (y + 1) % TILE, 4, 2, 91) * 2) / 10;
                    int v = 12 + n / 14 + (n - up) / 5;             // slate, lit from above
                    g[y][x] = (uint8_t) (v < 4 ? 4 : v > 44 ? 44 : v);
                }
        }
    };

    inline uint32_t rgb(int r, int g, int b) {
        auto c = [](int v) { return (uint32_t) (v < 0 ? 0 : v > 255 ? 255 : v); };
        return c(r) << 16 | c(g) << 8 | c(b);
    }

    // frame thickness and rivet spacing for this screen height
    inline int frameOf(int screenH) { int f = screenH / 108; return f < 5 ? 5 : f; }

    // the panel's colour (0x00RRGGBB) at a pixel inside `r`
    inline uint32_t colorAt(const Stone &st, const Rect &r, int f, int x, int y) {
        int l = x - r.x0, t = y - r.y0, rr = r.x1 - 1 - x, b = r.y1 - 1 - y;
        int m = l < t ? l : t; if (rr < m) m = rr; if (b < m) m = b;
        int s = st.g[y & (TILE - 1)][x & (TILE - 1)];
        if (m >= f + 2) {                                           // the slate, darker towards the frame
            int d = m - f - 2, sh = d < 24 ? (24 - d) / 3 : 0;
            int v = s - sh; if (v < 2) v = 2;
            return rgb(v + 1, v, v + 1);
        }
        if (m >= f) return rgb(2, 2, 2);                            // the groove inside the frame
        bool lit = m == t || (m == l && m != b);                    // top and left faces catch the light
        int across = m == t ? t : m == l ? l : m == b ? b : rr;
        int v = 50 + (s - 20) * 2 + (lit ? 34 - across * 30 / f : across * 26 / f - 16);     // rounded iron
        if (m == 0) v = lit ? 150 : 14;                             // outer edge
        else if (m == f - 1) v = lit ? 16 : 104;                     // inner edge, bevel the other way
        // rivets: at the corners and evenly along each side
        int step = f * 16, half = f / 2, rad = f / 4 > 1 ? f / 4 : 1;
        auto rivet = [&](int along, int len, int across) {
            int n = len / step > 0 ? len / step : 1, k = (along * n + len / 2) / len;
            int cx = k * len / n; if (cx < half) cx = half; if (cx > len - 1 - half) cx = len - 1 - half;
            int dx = along - cx, dy = across - half;
            if (dx * dx + dy * dy > rad * rad + 1) return;
            v = dx + dy < 0 ? 178 : dx + dy == 0 ? 120 : 30;
        };
        int w = r.x1 - r.x0, h = r.y1 - r.y0;
        if (m == t || m == b) rivet(l, w, m == t ? t : b); else rivet(t, h, m == l ? l : rr);
        return rgb(v, v, v + 6);
    }

    inline uint32_t over(uint32_t px, uint32_t under) {             // px: text colour + coverage; under: opaque colour
        uint32_t a = px >> 24, n = 255 - a, out = 0;
        for (int sh = 0; sh < 24; sh += 8)
            out |= ((((px >> sh & 0xFF) * a + (under >> sh & 0xFF) * n) * 257 + 32768) >> 16 & 0xFF) << sh;
        uint32_t oa = a + ALPHA * n / 255;
        return out | (oa > 255 ? 255 : oa) << 24;
    }

    // Lay the panel under the text of a w x h view. bpp 32: A8R8G8B8; 16: A4R4G4B4. Anything else is left alone.
    inline bool layUnder(void *bits, int pitch, int bpp, int w, int h, Rect r) {
        if (!bits || (bpp != 32 && bpp != 16) || r.x1 <= r.x0 || r.y1 <= r.y0) return false;
        // the stone is computed once per size (this runs every frame while the page is open)
        static std::vector<uint32_t> cache;
        static Rect made{0, 0, 0, 0};
        static int madeH = 0;
        const int rw = r.x1 - r.x0;
        if (made.x0 != r.x0 || made.y0 != r.y0 || made.x1 != r.x1 || made.y1 != r.y1 || madeH != h) {
            const Stone stone;
            const int f = frameOf(h);
            cache.resize((size_t) rw * (size_t) (r.y1 - r.y0));
            for (int y = r.y0; y < r.y1; ++y)
                for (int x = r.x0; x < r.x1; ++x) cache[(size_t) (y - r.y0) * rw + (x - r.x0)] = ALPHA << 24 | colorAt(stone, r, f, x, y);
            made = r;
            madeH = h;
        }
        Rect c = r;                                                 // the frame follows r; only the visible part is drawn
        if (c.x0 < 0) c.x0 = 0; if (c.y0 < 0) c.y0 = 0; if (c.x1 > w) c.x1 = w; if (c.y1 > h) c.y1 = h;
        for (int y = c.y0; y < c.y1; ++y) {
            uint8_t *row = (uint8_t *) bits + (intptr_t) y * pitch;
            const uint32_t *stoneRow = &cache[(size_t) (y - r.y0) * rw] - r.x0;
            if (bpp == 32) {
                uint32_t *p = (uint32_t *) row;
                for (int x = c.x0; x < c.x1; ++x) {
                    p[x] = p[x] == 0x80000000u ? stoneRow[x] : over(p[x], stoneRow[x]);
                }
            } else {
                uint16_t *p = (uint16_t *) row;
                for (int x = c.x0; x < c.x1; ++x) {
                    uint32_t v = p[x], under = stoneRow[x];
                    uint32_t px = (v & 0xF000) << 16 | (v & 0xF00) << 12 | (v & 0xF0) << 8 | (v & 0xF) << 4;
                    px |= px >> 4;
                    uint32_t o = v == 0x8000 ? under : over(px, under);
                    p[x] = (uint16_t) ((o >> 16 & 0xF000) | (o >> 12 & 0xF00) | (o >> 8 & 0xF0) | (o >> 4 & 0xF));
                }
            }
        }
        return true;
    }
}

#endif // SOLES_PAGE_PANEL_H
