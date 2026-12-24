//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0. See map_page.h.
//
// Hooks: calls inside the game's own page renderers (address -> what it calls), redirected here. Each hook passes the call
// on unchanged unless the renderer was entered through this file, so every other user of those renderers is untouched.
//   scroll bar 0x00551490 (entry, 5 bytes: sub esp,44h / push ebx / push ebp -> jmp):
//       picture copies 0x551687 0x5516D8 0x5516FD 0x551725 -> 0x52CF90;  marker 0x55178E unlock, 0x5517E1 blt, 0x5517F7 lock
//   rows       0x005410C0: copies 0x541203 0x5412F4, texts 0x54137B 0x541421 0x5414CF -> 0x62CAE0
//              0x00540BC0: copies 0x540D03 0x540DF4, texts 0x540E7B 0x540F21 0x540FCF
//   card       0x00540600: copy 0x540774, texts 0x5407B2 0x5408A3 0x540958
//              0x00540220: copy 0x540394, texts 0x5403D2 0x5404C3 0x540578
//
#include <Windows.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <dk2/button/CButton.h>
#include <dk2/button/CListBox.h>
#include <dk2/button/CVerticalSlider.h>
#include <dk2/components/CFrontEndComponent.h>
#include <dk2/gui/CWindow.h>
#include <dk2/text/render/FontObj.h>
#include <dk2/text/render/MyTextRenderer.h>
#include <dk2/MySurface.h>
#include <dk2/MyDdSurfaceEx.h>
#include <dk2_functions.h>
#include <dk2_globals.h>
#include "patches/logo_scale.h"
#include "patches/map_page.h"
#include "patches/molynx_creatures.h"

namespace {
    namespace mc = patch::molynx_creatures;
    typedef int *(__stdcall *copy_fn)(int *st, dk2::MySurface *dst, int x, int y, dk2::MySurface *src, dk2::AABB *area, int flags);
    typedef int *(__thiscall *text_fn)(void *self, int *st, dk2::AABB *area, uint8_t *str, dk2::FontObj *font, uint32_t *opt);
    typedef int *(__cdecl *blt_fn)(int *st, dk2::MyDdSurfaceEx *dst, uint32_t x, uint32_t y, dk2::MyDdSurfaceEx *src, dk2::AABB *area, int flags);
    typedef HRESULT (__cdecl *unlock_fn)(dk2::MyDdSurfaceEx *s);
    typedef int *(__cdecl *lock_fn)(int *st, dk2::MyDdSurfaceEx *s, void **px);
    typedef int (__cdecl *render_fn)(dk2::CButton *btn, dk2::CFrontEndComponent *front);
    typedef uint32_t *(__cdecl *header_fn)(dk2::FontObj *font, dk2::CButton *btn, dk2::CFrontEndComponent *front);

    copy_fn gameCopy = (copy_fn) 0x0052CF90;
    text_fn gameText = (text_fn) 0x0062CAE0;
    const text_fn gameMeasure = (text_fn) 0x0062CD80;        // the same, without drawing
    blt_fn gameBlt = (blt_fn) 0x005B57F0;
    unlock_fn gameUnlock = (unlock_fn) 0x005B5C90;
    lock_fn gameLock = (lock_fn) 0x005B5BE0;
    const header_fn gameHeader = (header_fn) 0x005323B0;
    uintptr_t g_slider = 0;                                  // the game's scroll bar renderer, behind our jump
    bool g_ready = false;

    // How the renderer now running is scaled: a point p it asks for goes to anchor + (p - anchor) * scale.
    struct Scaling { dk2::CFrontEndComponent *front = nullptr; float sx = 1, sy = 1; int copyX = 0, copyY = 0, textX = 0, textY = 0; };
    Scaling g_now;
    bool g_softMarker = false;
    std::vector<uint32_t> g_read;                            // pixels of a DirectDraw picture, read back
    int g_readW = 0, g_readH = 0;

    struct Scope {                                           // set for one renderer call, then back
        Scaling before;
        explicit Scope(const Scaling &s) : before(g_now) { g_now = s; }
        ~Scope() { g_now = before; }
    };

    int at(int p, int anchor, float s) { return anchor + (int) std::lround((p - anchor) * s); }

    bool scaling(dk2::CFrontEndComponent *front, Scaling &s) {
        s = Scaling();
        s.sx = (float) (int) front->cgui_manager.width / 640.0f;
        s.sy = (float) (int) front->cgui_manager.height / 480.0f;
        if (!g_ready || s.sx < 1.02f || s.sy < 1.02f || s.sx > 16 || s.sy > 16) return false;   // 640x480: nothing to do
        s.front = front;
        return true;
    }

    dk2::AABB screenBox(dk2::CButton *btn, dk2::CFrontEndComponent *front) {
        dk2::AABB tmp, box = *btn->getScreenAABB(&tmp);
        return *front->cgui_manager.scaleAabb_2560_1920(&tmp, &box);
    }

    // ---- scaled copies of the game's pictures, kept until the picture itself changes ----
    struct Art { uint64_t key = 0; int w = 0, h = 0; unsigned used = 0; std::vector<uint32_t> px; };
    Art g_art[48];
    unsigned g_tick = 0;

    uint64_t keyOf(const uint8_t *px, int w, int h, int pitch) {
        uint64_t k = 1469598103934665603ull ^ ((uint64_t) w << 32 | (uint32_t) h);
        for (int y = 0; y < h; y++, px += pitch)
            for (int x = 0; x < w; x++) k = (k ^ ((const uint32_t *) px)[x]) * 1099511628211ull;
        return k ? k : 1;
    }

    Art &scaledArt(const uint8_t *px, int sw, int sh, int pitch, int w, int h) {
        uint64_t key = keyOf(px, sw, sh, pitch);
        Art *old = &g_art[0];
        g_tick++;
        for (Art &a : g_art) {
            if (a.key == key && a.w == w && a.h == h) { a.used = g_tick; return a; }
            if (a.used < old->used) old = &a;
        }
        old->px.resize((size_t) w * h);
        soles_logo::resample(px, sw, sh, pitch, old->px.data(), w, h);
        old->key = key; old->w = w; old->h = h; old->used = g_tick;
        return *old;
    }

    bool isArgb(const dk2::MySurface &s) {
        return s.lpSurface && s.size.w > 0 && s.size.h > 0 && s.size.w <= 1024 && s.size.h <= 1024 && s.desc.dwRGBBitCount == 32
               && !s.desc.isBytePerPixel && (uint32_t) s.desc.dwRGBAlphaBitMask == 0xFF000000u && s.lPitch >= (int) s.size.w * 4;
    }

    int *drawScaled(int *st, dk2::MySurface *dst, int x, int y, dk2::MySurface *src, float sx, float sy, int flags) {
        if (!isArgb(*src)) return gameCopy(st, dst, x, y, src, nullptr, flags);
        int w = (int) std::lround((int) src->size.w * sx), h = (int) std::lround((int) src->size.h * sy);
        Art &a = scaledArt((const uint8_t *) src->lpSurface, (int) src->size.w, (int) src->size.h, (int) src->lPitch, w, h);
        dk2::MySurface big = *src;
        big.lpSurface = a.px.data();
        big.size.w = w; big.size.h = h; big.lPitch = w * 4;
        return gameCopy(st, dst, x, y, &big, nullptr, flags);
    }

    // ---- DirectDraw pictures (the map's picture, the scroll bar's marker): read back, then painted by hand ----
    int channel(uint32_t v, uint32_t mask) {
        if (!mask) return 0;
        int shift = 0;
        while (!(mask >> shift & 1)) shift++;
        uint32_t top = mask >> shift;
        return (int) (((v & mask) >> shift) * 255 / top);
    }

    bool readBack(dk2::MyDdSurfaceEx *s) {
        int st = -1;
        gameLock(&st, s, nullptr);
        if (st < 0) return false;
        const dk2::MySurface &m = *s->updateDesc();
        int bits = (int) m.desc.dwRGBBitCount, w = (int) m.size.w, h = (int) m.size.h;
        bool ok = m.lpSurface && w > 0 && h > 0 && w <= 1024 && h <= 1024 && (bits == 32 || bits == 16) && !m.desc.isBytePerPixel
                  && m.lPitch >= w * bits / 8;
        if (ok) {
            g_read.resize((size_t) w * h);
            uint32_t r = m.desc.dwRBitMask, g = m.desc.dwGBitMask, b = m.desc.dwBBitMask;
            for (int y = 0; y < h; y++) {
                const uint8_t *row = (const uint8_t *) m.lpSurface + (ptrdiff_t) y * m.lPitch;
                for (int x = 0; x < w; x++) {
                    uint32_t v = bits == 32 ? ((const uint32_t *) row)[x] : ((const uint16_t *) row)[x];
                    g_read[(size_t) y * w + x] = 0xFF000000u | (uint32_t) channel(v, r) << 16 | (uint32_t) channel(v, g) << 8 | (uint32_t) channel(v, b);
                }
            }
            g_readW = w; g_readH = h;
        }
        gameUnlock(s);
        return ok;
    }

    bool screenIs32(const dk2::MySurface &s) {
        return s.lpSurface && s.desc.dwRGBBitCount == 32 && (uint32_t) s.desc.dwRBitMask == 0xFF0000u
               && (uint32_t) s.desc.dwGBitMask == 0xFF00u && (uint32_t) s.desc.dwBBitMask == 0xFFu && s.lPitch >= (int) s.size.w * 4;
    }

    // g_read's rows y0..y0+sh, columns 0..sw, stretched to w x h at x, y of the menu's picture
    void paint(const dk2::MySurface &dst, int x, int y, int w, int h, int y0, int sw, int sh) {
        if (w < 1 || h < 1 || sw < 1 || sh < 1 || w > 4096 || h > 4096) return;
        const Art &a = scaledArt((const uint8_t *) (g_read.data() + (size_t) y0 * g_readW), sw, sh, g_readW * 4, w, h);
        int W = (int) dst.size.w, H = (int) dst.size.h;
        for (int r = y < 0 ? -y : 0; r < h && y + r < H; r++) {
            uint32_t *row = (uint32_t *) ((uint8_t *) dst.lpSurface + (ptrdiff_t) (y + r) * dst.lPitch);
            for (int c = x < 0 ? -x : 0; c < w && x + c < W; c++) row[x + c] = a.px[(size_t) r * w + c] | 0xFF000000u;
        }
    }

    // ---- fonts: the game has the menu font at 12, 14, 16, 18, 20, 24, 28 and 36 ----
    struct Size { int points; dk2::FontObj *font; };
    dk2::FontObj *fontFor(dk2::FontObj *asked, float s, dk2::FontObj *below = nullptr) {      // below: smaller than this one
        const Size sizes[] = {{12, &dk2::g_FontObj2_instance}, {14, &dk2::g_FontObj3_instance}, {16, &dk2::g_FontObj4_instance},
                              {18, &dk2::g_FontObj5_instance}, {20, &dk2::g_FontObj6_instance}, {24, &dk2::g_FontObj7_instance},
                              {28, &dk2::g_FontObj8_instance}, {36, &dk2::g_FontObj9_instance}};
        float want = 0;
        for (const Size &z : sizes)                          // or a copy of it with another colour
            if (z.font == asked || (asked->font && z.font->font == asked->font)) want = z.points * s * 1.08f;
        dk2::FontObj *best = below ? nullptr : asked;
        for (const Size &z : sizes) {
            if (z.font == below) break;
            if (z.points <= want && z.font->font) best = z.font;
        }
        return best;
    }

    struct Recolor {                                         // the bigger font takes the asked one's colour for one text
        dk2::FontObj *font; dk2::Bgraf old;
        Recolor(dk2::FontObj *f, dk2::FontObj *like) : font(f), old(f->color) { dk2::Bgraf c = like->color; int st; font->setColor(&st, &c); }
        ~Recolor() { int st; font->setColor(&st, &old); }
    };

    // ---- the hooks ----
    int *__stdcall copyHook(int *st, dk2::MySurface *dst, int x, int y, dk2::MySurface *src, dk2::AABB *area, int flags) {
        if (!g_now.front || area) return gameCopy(st, dst, x, y, src, area, flags);
        return drawScaled(st, dst, at(x, g_now.copyX, g_now.sx), at(y, g_now.copyY, g_now.sy), src, g_now.sx, g_now.sy, flags);
    }

    int *drawText(void *self, int *st, dk2::AABB *area, uint8_t *str, dk2::FontObj *font, uint32_t *opt, int ax, int ay, bool move) {
        dk2::AABB r = *area;
        if (move) r = dk2::AABB{at(r.minX, ax, g_now.sx), at(r.minY, ay, g_now.sy), at(r.maxX, ax, g_now.sx), at(r.maxY, ay, g_now.sy)};
        dk2::FontObj *big = fontFor(font, g_now.sy < g_now.sx ? g_now.sy : g_now.sx);
        if (big == font) return gameText(self, st, &r, str, font, opt);
        Recolor color(big, font);
        return gameText(self, st, &r, str, big, opt);
    }
    int *__fastcall textHook(void *self, void *, int *st, dk2::AABB *area, uint8_t *str, dk2::FontObj *font, uint32_t *opt) {
        if (!g_now.front) return gameText(self, st, area, str, font, opt);
        return drawText(self, st, area, str, font, opt, g_now.textX, g_now.textY, true);
    }
    int *__fastcall textInBoxHook(void *self, void *, int *st, dk2::AABB *area, uint8_t *str, dk2::FontObj *font, uint32_t *opt) {
        if (!g_now.front) return gameText(self, st, area, str, font, opt);
        return drawText(self, st, area, str, font, opt, 0, 0, false);          // its area is the button's box: scaled already
    }
    int *__fastcall textOnPageHook(void *self, void *, int *st, dk2::AABB *area, uint8_t *str, dk2::FontObj *font, uint32_t *opt) {
        if (!g_now.front) return gameText(self, st, area, str, font, opt);
        return drawText(self, st, area, str, font, opt, 0, 0, true);           // its area is a fixed spot of the 640x480 page
    }

    int *__fastcall textBelowHook(void *self, void *, int *st, dk2::AABB *area, uint8_t *str, dk2::FontObj *font, uint32_t *opt) {
        if (!g_now.front) return gameText(self, st, area, str, font, opt);     // as wide as the button's box, a fixed step below its top
        dk2::AABB r{area->minX, at(area->minY, g_now.textY, g_now.sy), area->maxX, at(area->maxY, g_now.textY, g_now.sy)};
        return drawText(self, st, &r, str, font, opt, 0, 0, false);
    }

    // The marker: the game unlocks the menu's picture, copies a piece of the marker's picture as long as the scaled marker
    // (longer than that picture, so nothing appears), and locks again. Painted by hand, the lock can stay.
    HRESULT __cdecl unlockHook(dk2::MyDdSurfaceEx *s) {
        g_softMarker = g_now.front && screenIs32(g_now.front->surf65_btnRenderOut) && readBack(&g_now.front->Scroll_Bar_0_V_surfEx);
        return g_softMarker ? 0 : gameUnlock(s);
    }
    int *__cdecl bltHook(int *st, dk2::MyDdSurfaceEx *dst, uint32_t x, uint32_t y, dk2::MyDdSurfaceEx *src, dk2::AABB *area, int flags) {
        if (!g_softMarker) return gameBlt(st, dst, x, y, src, area, flags);
        int w = area->maxX - area->minX, h = area->maxY - area->minY, y0 = area->minY;
        int sw = (int) std::lround(w / g_now.sx), sh = (int) std::lround(h / g_now.sy);
        if (sw > g_readW) sw = g_readW;
        if (y0 < 0 || y0 >= g_readH) y0 = 0;
        if (sh > g_readH - y0) sh = g_readH - y0;
        paint(g_now.front->surf65_btnRenderOut, (int) x, (int) y, w, h, y0, sw, sh);
        *st = 0;
        return st;
    }
    int *__cdecl lockHook(int *st, dk2::MyDdSurfaceEx *s, void **px) {
        if (!g_softMarker) return gameLock(st, s, px);
        g_softMarker = false;
        *st = 0;
        return st;
    }

    int __cdecl sliderHook(dk2::CButton *btn, dk2::CFrontEndComponent *front) {
        Scaling s;
        if (scaling(front, s)) {
            dk2::AABB box = screenBox(btn, front);
            s.copyX = box.minX; s.copyY = box.minY;
        }
        Scope scope(s);
        return ((render_fn) g_slider)(btn, front);
    }

    struct Site { uintptr_t at; uintptr_t calls; void *hook; };
    const Site SITES[] = {
        {0x551687, 0x52CF90, (void *) copyHook}, {0x5516D8, 0x52CF90, (void *) copyHook}, {0x5516FD, 0x52CF90, (void *) copyHook},
        {0x551725, 0x52CF90, (void *) copyHook},
        {0x55178E, 0x5B5C90, (void *) unlockHook}, {0x5517E1, 0x5B57F0, (void *) bltHook}, {0x5517F7, 0x5B5BE0, (void *) lockHook},
        {0x541203, 0x52CF90, (void *) copyHook}, {0x5412F4, 0x52CF90, (void *) copyHook},
        {0x54137B, 0x62CAE0, (void *) textHook}, {0x541421, 0x62CAE0, (void *) textHook}, {0x5414CF, 0x62CAE0, (void *) textHook},
        {0x540D03, 0x52CF90, (void *) copyHook}, {0x540DF4, 0x52CF90, (void *) copyHook},
        {0x540E7B, 0x62CAE0, (void *) textHook}, {0x540F21, 0x62CAE0, (void *) textHook}, {0x540FCF, 0x62CAE0, (void *) textHook},
        {0x540774, 0x52CF90, (void *) copyHook}, {0x5407B2, 0x62CAE0, (void *) textInBoxHook},
        {0x5408A3, 0x62CAE0, (void *) textOnPageHook}, {0x540958, 0x62CAE0, (void *) textBelowHook},
        {0x540394, 0x52CF90, (void *) copyHook}, {0x5403D2, 0x62CAE0, (void *) textInBoxHook},
        {0x5404C3, 0x62CAE0, (void *) textOnPageHook}, {0x540578, 0x62CAE0, (void *) textBelowHook},
    };
    constexpr uintptr_t SLIDER = 0x00551490, PATCHED = 0x00540000;
    constexpr size_t PATCHED_SIZE = 0x12000;
    const uint8_t SLIDER_BYTES[5] = {0x83, 0xEC, 0x44, 0x53, 0x55};

    // The list: 8 rows of 19 pixels at 640x480. One row height, an eighth of the list's box in whole pixels, serves the
    // game's click, its highlight and its scroll limit (CListBox::itemHeight), the painted rows and the table behind them.
    constexpr int ROWS = 8, ROW = 19;
    int rowHeight(const dk2::AABB &box) { return (box.maxY - box.minY) / ROWS; }

    int card(uintptr_t game, dk2::CButton *btn, dk2::CFrontEndComponent *front) {
        Scaling s;
        if (scaling(front, s)) s.textY = screenBox(btn, front).minY;
        Scope scope(s);
        return ((render_fn) game)(btn, front);
    }

    int rows(uintptr_t game, dk2::CButton *btn, dk2::CFrontEndComponent *front) {
        dk2::CListBox *list = (dk2::CListBox *) btn;
        Scaling s;
        if (scaling(front, s)) {
            dk2::AABB box = screenBox(btn, front);
            s.sy = (float) rowHeight(box) / ROW;
            s.textX = box.minX;                              // the row's bar has a fixed column; its text starts at the list
            s.copyY = s.textY = box.minY;
        }
        int clicks = list->itemHeight;
        list->itemHeight = ROW;                              // the renderer asks for 640x480 places; the hooks scale them
        int r;
        { Scope scope(s); r = ((render_fn) game)(btn, front); }
        list->itemHeight = clicks;
        return r;
    }
}

// ---- Mission Briefing: two pictures on the left, each beside its objective ----
namespace {
    const render_fn gameBriefing = (render_fn) 0x0053A280;
    struct Shot { uint64_t key = 0; int w = 0, h = 0; std::vector<uint32_t> px; };       // scaled once, then only copied
    Shot g_shot[2];
    // on the game's 2560x1920 grid; the top of each half is its heading's bar
    const dk2::AABB SHOT[2] = {{80, 436, 820, 1012}, {80, 1040, 820, 1616}};
    constexpr int PANEL_X = 848, TEXT_X = 892, TEXT_END = 2500, HEAD = 128, PAD = 26;

    dk2::AABB onScreen(dk2::CFrontEndComponent *front, dk2::AABB b) {
        dk2::AABB tmp;
        return *front->cgui_manager.scaleAabb_2560_1920(&tmp, &b);
    }

    // a see-through bar like the page's own (Objective-00..04): flat colour, its two left corners cut
    void bar(const dk2::MySurface &dst, dk2::AABB r, int red, int green, int blue, int alpha, int cut) {
        int W = (int) dst.size.w, H = (int) dst.size.h;
        for (int y = r.minY < 0 ? 0 : r.minY; y < r.maxY && y < H; y++) {
            int edge = y - r.minY < r.maxY - 1 - y ? y - r.minY : r.maxY - 1 - y, x0 = r.minX + (edge < cut ? cut - edge : 0);
            uint8_t *p = (uint8_t *) dst.lpSurface + (ptrdiff_t) y * dst.lPitch + (ptrdiff_t) (x0 < 0 ? 0 : x0) * 4;
            for (int x = x0 < 0 ? 0 : x0; x < r.maxX && x < W; x++, p += 4) {
                p[0] = (uint8_t) (p[0] + (blue - p[0]) * alpha / 255);
                p[1] = (uint8_t) (p[1] + (green - p[1]) * alpha / 255);
                p[2] = (uint8_t) (p[2] + (red - p[2]) * alpha / 255);
            }
        }
    }

    // a fingerprint of the picture, cheap enough for every frame: has the page loaded another one?
    uint64_t shotKey(dk2::MyDdSurfaceEx *s) {
        int st = -1;
        gameLock(&st, s, nullptr);
        if (st < 0) return 0;
        const dk2::MySurface &m = *s->updateDesc();
        uint64_t k = 0;
        if (m.lpSurface && (int) m.size.h > 0 && m.lPitch > 0) {
            k = 1469598103934665603ull ^ ((uint64_t) (uint32_t) m.size.w << 32 | (uint32_t) m.size.h);
            int row = (int) m.size.w * (int) m.desc.dwRGBBitCount / 32;                  // whole words in a row
            for (int y = 0; y < (int) m.size.h; y += 5)
                for (int x = y % 7; x < row; x += 7)
                    k = (k ^ ((const uint32_t *) ((const uint8_t *) m.lpSurface + (ptrdiff_t) y * m.lPitch))[x]) * 1099511628211ull;
            if (!k) k = 1;
        }
        gameUnlock(s);
        return k;
    }

    void shot(dk2::CFrontEndComponent *front, int i) {
        uint8_t *f = (uint8_t *) front;
        if (!*(const int *) (f + 0x30F08 + i * 4)) return;                              // not loaded
        dk2::MyDdSurfaceEx *s = (dk2::MyDdSurfaceEx *) (f + 0x30E68 + i * 0x50);
        const dk2::MySurface &dst = front->surf65_btnRenderOut;
        dk2::AABB r = onScreen(front, SHOT[i]);
        int w = r.maxX - r.minX, h = r.maxY - r.minY;
        if (w < 1 || h < 1 || w > 4096 || h > 4096) return;
        Shot &p = g_shot[i];
        uint64_t key = shotKey(s);
        if (!key) return;
        if (p.key != key || p.w != w || p.h != h) {
            if (!readBack(s)) return;
            p.px.resize((size_t) w * h);
            soles_logo::resample((const uint8_t *) g_read.data(), g_readW, g_readH, g_readW * 4, p.px.data(), w, h);
            p.key = key; p.w = w; p.h = h;
        }
        int W = (int) dst.size.w, H = (int) dst.size.h, x0 = r.minX < 0 ? 0 : r.minX, x1 = r.maxX > W ? W : r.maxX;
        if (x1 <= x0) return;
        for (int y = r.minY < 0 ? 0 : r.minY; y < r.maxY && y < H; y++)
            memcpy((uint8_t *) dst.lpSurface + (ptrdiff_t) y * dst.lPitch + (ptrdiff_t) x0 * 4,
                   p.px.data() + (size_t) (y - r.minY) * w + (x0 - r.minX), (size_t) (x1 - x0) * 4);
    }

    void panel(dk2::CFrontEndComponent *front, int i) {
        const dk2::MySurface &dst = front->surf65_btnRenderOut;
        const dk2::AABB &at = SHOT[i];
        int cut = (int) std::lround((int) front->cgui_manager.height / 480.0f * 3);
        bar(dst, onScreen(front, {PANEL_X, at.minY, 2560, at.minY + HEAD}), 150, 50, 0, 120, cut);
        bar(dst, onScreen(front, {PANEL_X, at.minY + HEAD + 12, 2560, at.maxY}), 0, 0, 0, 180, cut);
    }

    const uint8_t *briefingLine(int i) { return ((const uint8_t *(__cdecl *)(int)) 0x00553AC0)(i); }

    bool blank(const uint8_t *text) {                       // the texts are numbers into the game's character table
        wchar_t w[512] = {0};
        return !text || !((int (__cdecl *)(const uint8_t *, wchar_t *, int)) 0x00553B90)(text, w, 512) || w[0] <= L' ';
    }

    // the height the text takes in the box; drawn, or only measured
    int paragraph(dk2::AABB r, const uint8_t *text, dk2::FontObj *font, bool draw) {
        alignas(4) uint8_t writer[0x80];
        int st = 0, used[4] = {0, 0, 0, 0};
        ((void *(__thiscall *)(void *)) 0x0062C8F0)(writer);
        (draw ? gameText : gameMeasure)(writer, &st, &r, (uint8_t *) text, font, (uint32_t *) used);
        ((int (__thiscall *)(void *)) 0x0062C9B0)(writer);
        return used[3] - used[1];
    }

    dk2::AABB textBox(dk2::CFrontEndComponent *front, int i) {
        return onScreen(front, {TEXT_X, SHOT[i].minY + HEAD + 12 + PAD, TEXT_END, SHOT[i].maxY});
    }

    bool plainBriefing(dk2::CFrontEndComponent *front) {    // a page of a single player level, on a 32-bit picture
        return g_ready && screenIs32(front->surf65_btnRenderOut) && !front->f311B6 && !front->f311BA;
    }

    // the objective's text (0) or the sub objectives, each with a dash (1); returns whether it fits its box
    bool objective(dk2::CFrontEndComponent *front, int i, dk2::FontObj *font, bool draw) {
        dk2::AABB r = textBox(front, i);
        int bottom = r.maxY;
        if (i == 0) return blank(briefingLine(2)) || r.minY + paragraph(r, briefingLine(2), font, draw) <= bottom;
        static uint8_t dash[64];
        static int made = -1;
        if (made < 0) made = ((int (__cdecl *)(const wchar_t *, uint8_t *, int)) 0x00553B20)(L"-", dash, sizeof(dash)) != 0;
        float k = (int) front->cgui_manager.height / 480.0f;
        int indent = (int) std::lround(13 * k), gap = (int) std::lround(4 * k), end = r.minY;
        for (int l = 3; l <= 5; l++) {
            const uint8_t *text = briefingLine(l);
            if (blank(text)) continue;
            if (draw && made > 0) paragraph(r, dash, font, true);
            dk2::AABB t = r;
            t.minX += indent;
            end = r.minY + paragraph(t, text, font, draw);
            r.minY = end + gap;
        }
        return end <= bottom;
    }

    dk2::FontObj *briefingFont(dk2::CFrontEndComponent *front, dk2::FontObj *asked, dk2::FontObj *below = nullptr) {
        float sx = (int) front->cgui_manager.width / 640.0f, sy = (int) front->cgui_manager.height / 480.0f;
        return fontFor(asked, sy < sx ? sy : sx, below);
    }

    // both texts in one size: the biggest that lets both fit
    dk2::FontObj *objectiveFont(dk2::CFrontEndComponent *front) {
        dk2::FontObj *font = briefingFont(front, &dk2::g_FontObj3_instance);
        while (!objective(front, 0, font, false) || !objective(front, 1, font, false)) {
            dk2::FontObj *smaller = briefingFont(front, &dk2::g_FontObj3_instance, font);
            if (!smaller) break;
            font = smaller;
        }
        return font;
    }

    int half(dk2::CButton *btn, dk2::CFrontEndComponent *front, int i) {
        if (!plainBriefing(front)) return gameBriefing(btn, front);
        shot(front, i);
        panel(front, i);
        dk2::FontObj *font = objectiveFont(front);
        dk2::Bgraf old = font->color, white{255, 255, 255, 255, 0};
        int st;
        font->setColor(&st, &white);
        objective(front, i, font, true);
        font->setColor(&st, &old);
        return 1;
    }
}

// ---- every other menu page: Load Game, the Skirmish and Multiplayer lobbies, Game Settings, the option pages ... ----
// One place draws every element of a page (0x0052BC0F, CGuiManager's render loop). For the elements listed below the menu
// pretends to be 640x480 while the element draws, and the five drawing functions it uses scale what it asks for. So every
// picture, text, clip box and slider marker lands where the element's box really is on the screen.
namespace {
    typedef int (__cdecl *clip_fn)(dk2::AABB *box);
    clip_fn gameClip = (clip_fn) 0x005B35B0;

    struct Page { bool on = false; float sx = 1, sy = 1; int fromY = 0, toY = 0; };      // y: toY + (y - fromY) * sy
    Page g_page;
    struct RealSize { RealSize() : was(g_page) { g_page.on = false; } ~RealSize() { g_page = was; } Page was; };

    int pageX(int x) { return (int) std::lround(x * g_page.sx); }
    int pageY(int y) { return g_page.toY + (int) std::lround((y - g_page.fromY) * g_page.sy); }
    dk2::AABB pageBox(const dk2::AABB &b) { return dk2::AABB{pageX(b.minX), pageY(b.minY), pageX(b.maxX), pageY(b.maxY)}; }

    int *__stdcall pageCopy(int *st, dk2::MySurface *dst, int x, int y, dk2::MySurface *src, dk2::AABB *area, int flags) {
        if (!g_page.on) return gameCopy(st, dst, x, y, src, area, flags);
        float sx = g_page.sx, sy = g_page.sy;
        x = pageX(x); y = pageY(y);
        RealSize real;
        if (!area) return drawScaled(st, dst, x, y, src, sx, sy, flags);
        if (!isArgb(*src) || area->minX < 0 || area->minY < 0 || area->maxX > (int) src->size.w || area->maxY > (int) src->size.h
            || area->maxX <= area->minX || area->maxY <= area->minY) return gameCopy(st, dst, x, y, src, area, flags);
        dk2::MySurface part = *src;
        part.lpSurface = (uint8_t *) src->lpSurface + (ptrdiff_t) area->minY * src->lPitch + (ptrdiff_t) area->minX * 4;
        part.size.w = area->maxX - area->minX; part.size.h = area->maxY - area->minY;
        return drawScaled(st, dst, x, y, &part, sx, sy, flags);
    }

    int *__fastcall pageText(void *self, void *, int *st, dk2::AABB *area, uint8_t *str, dk2::FontObj *font, uint32_t *opt) {
        if (!g_page.on) return gameText(self, st, area, str, font, opt);
        dk2::AABB r = pageBox(*area);
        dk2::FontObj *big = fontFor(font, g_page.sy < g_page.sx ? g_page.sy : g_page.sx);
        RealSize real;
        if (big == font) return gameText(self, st, &r, str, font, opt);
        Recolor color(big, font);
        return gameText(self, st, &r, str, big, opt);
    }

    int __cdecl pageClip(dk2::AABB *box) {
        if (!g_page.on || !box) return gameClip(box);
        dk2::AABB r = pageBox(*box);
        return gameClip(&r);
    }

    HRESULT __cdecl pageUnlock(dk2::MyDdSurfaceEx *s) {      // the marker of a slider: unlock, copy, lock. See unlockHook
        return g_page.on && screenIs32(dk2::CFrontEndComponent_instance.surf65_btnRenderOut) ? 0 : gameUnlock(s);
    }
    int *__cdecl pageLock(int *st, dk2::MyDdSurfaceEx *s, void **px) {
        if (!g_page.on || !screenIs32(dk2::CFrontEndComponent_instance.surf65_btnRenderOut)) return gameLock(st, s, px);
        *st = 0;
        return st;
    }
    int *__cdecl pageBlt(int *st, dk2::MyDdSurfaceEx *dst, uint32_t x, uint32_t y, dk2::MyDdSurfaceEx *src, dk2::AABB *area, int flags) {
        const dk2::MySurface &screen = dk2::CFrontEndComponent_instance.surf65_btnRenderOut;
        if (!g_page.on || !screenIs32(screen)) return gameBlt(st, dst, x, y, src, area, flags);
        int px = pageX((int) x), py = pageY((int) y);
        float sx = g_page.sx, sy = g_page.sy;
        RealSize real;
        *st = 0;
        if (!readBack(src)) return st;
        int x0 = area ? area->minX : 0, y0 = area ? area->minY : 0, w = area ? area->maxX - x0 : g_readW, h = area ? area->maxY - y0 : g_readH;
        if (x0 < 0 || x0 >= g_readW) x0 = 0;
        if (y0 < 0 || y0 >= g_readH) y0 = 0;
        if (w > g_readW - x0) w = g_readW - x0;
        if (h > g_readH - y0) h = g_readH - y0;
        if (w < 1 || h < 1) return st;
        if (x0) {                                            // paint() starts at column 0
            for (int r = 0; r < h; r++) memmove(&g_read[(size_t) (y0 + r) * g_readW], &g_read[(size_t) (y0 + r) * g_readW + x0], (size_t) w * 4);
        }
        float tw = w * sx, th = h * sy;
        ptrdiff_t shot = (uint8_t *) src - ((uint8_t *) &dk2::CFrontEndComponent_instance + 0x30E68);
        if (shot == 0 || shot == 0x50) { tw = 162 * sx; th = 126 * sy; }      // the level's two pictures (Obj_Shots) may be any size
        paint(screen, px, py, (int) std::lround(tw), (int) std::lround(th), y0, w, h);
        return st;
    }

    // The elements that draw at 640x480 places. The rest already looks right: titles, glowing entries, the two map pages,
    // the briefing (all three handled elsewhere), the text fields.
    void *bare(void *fn) {                                   // a page's layout names the game's functions through "jmp [import]"
        for (int i = 0; i < 4 && *(const uint16_t *) fn == 0x25FF; i++) fn = **(void ***) ((uint8_t *) fn + 2);
        return fn;
    }

    bool drawsSmall(void *fn, bool &list) {
        static void *const LISTS[] = {
            (void *) dk2::CListBox_LoadGame_SaveList_render, (void *) dk2::CListBox_render_54BE30, (void *) dk2::CListBox_renderTableStr,
            (void *) dk2::CListBox_sub_54EA90,
        };
        static void *const OTHERS[] = {
            (void *) dk2::Button_playersRenderTick, (void *) dk2::CButton_render_545C80, (void *) dk2::CButton_render_53F8B0,
            (void *) dk2::CButton_render_544FA0, (void *) dk2::CButton_render_54E8E0, (void *) dk2::CButton_render_546400,
            (void *) dk2::CButton_render_54ABB0, (void *) dk2::CButton_render_54A710, (void *) dk2::CButton_render_54A8A0,
            (void *) dk2::CButton_render_54AA50, (void *) dk2::CButton_render_550D90, (void *) dk2::CVerticalSlider_550A10,
            (void *) dk2::CVerticalSlider_550420, (void *) dk2::CVerticalSlider_render_551820, (void *) dk2::CVerticalSlider_551BA0,
            (void *) dk2::CVerticalSlider_5520A0, (void *) dk2::CButton_render_54CE00, (void *) dk2::CButton_render_53C070,
            (void *) dk2::CButton_render_53C120, (void *) dk2::CButton_render_536190, (void *) dk2::CTextBox_renderTableBackground_541980,
            (void *) dk2::CTextBox_render_54E740, (void *) dk2::CButton_render_54CEC0, (void *) dk2::Button_renderPlayername,
            (void *) dk2::CButton_render_546150, (void *) dk2::CButton_render_5322F0, (void *) dk2::CButton_render_532310,
            (void *) dk2::CButton_render_532330, (void *) dk2::CButton_render_532350,
            // Mission Debriefing: its pictures covered the texts, since the mod's are bigger than the game's 162x126
            (void *) dk2::CButton_render_53A280, (void *) dk2::CButton_render_53CAF0, (void *) dk2::CButton_render_53D270,
            (void *) dk2::CButton_render_53D550,
        };
        list = false;
        fn = bare(fn);
        for (void *f : OTHERS) if (bare(f) == fn) return true;
        for (void *f : LISTS) if (bare(f) == fn) return list = true;
        return false;
    }

    // A list's rows are itemHeight pixels high, for its clicks as well as for its drawing (Flame's table: 19 at 640x480).
    // Between two frames the list keeps the scaled height, so the mouse meets the rows that are on the screen.
    struct ListRow { dk2::CListBox *list; int plain, scaled; };
    ListRow g_listRows[16];
    int g_nextRow = 0;
    ListRow &rowOf(dk2::CListBox *list, float sy) {
        for (ListRow &r : g_listRows) if (r.list == list) {
            if (list->itemHeight != r.scaled) r.plain = list->itemHeight;                      // a new list, or a new page
            r.scaled = (int) std::lround(r.plain * sy);
            return r;
        }
        ListRow &r = g_listRows[g_nextRow++ % 16];
        r = {list, list->itemHeight, (int) std::lround(list->itemHeight * sy)};
        return r;
    }

    int __cdecl drawElement(dk2::CButton *btn, dk2::CFrontEndComponent *front) {
        void *fn = (void *) btn->f24_renderFun;
        if (!fn) return ((int (__thiscall *)(void *, void *, void *)) (*(void ***) btn)[1])(btn, btn, front);
        bool list = false;
        Scaling s;
        bool briefing = btn->f51_pWindow && btn->f51_pWindow->f40_id == 7;                  // has its own renderers above
        if (front != &dk2::CFrontEndComponent_instance || g_page.on || briefing || !drawsSmall(fn, list) || !scaling(front, s))
            return ((render_fn) fn)(btn, front);
        Page page;
        page.on = true; page.sx = s.sx; page.sy = s.sy;
        ListRow *row = nullptr;
        if (list && ((dk2::CListBox *) btn)->itemHeight > 0) {
            row = &rowOf((dk2::CListBox *) btn, s.sy);
            page.toY = screenBox(btn, front).minY;
            page.sy = (float) row->scaled / (float) row->plain;
        }
        auto &gui = front->cgui_manager;
        auto w = gui.width, h = gui.height;
        gui.width = 640; gui.height = 480;
        if (row) { page.fromY = screenBox(btn, front).minY; row->list->itemHeight = row->plain; }
        g_page = page;
        int r = ((render_fn) fn)(btn, front);
        g_page = Page();
        gui.width = w; gui.height = h;
        if (row) row->list->itemHeight = row->scaled;
        return r;
    }

    struct Entry { uintptr_t at; int size; uint8_t bytes[8]; void *hook; void **game; };
    bool hookPages() {
        const Entry ENTRIES[] = {
            {0x0052CF90, 5, {0x83, 0xEC, 0x4C, 0x53, 0x55}, (void *) pageCopy, (void **) &gameCopy},
            {0x0062CAE0, 6, {0x81, 0xEC, 0x3C, 0x03, 0x00, 0x00}, (void *) pageText, (void **) &gameText},
            {0x005B35B0, 7, {0x8B, 0x44, 0x24, 0x04, 0x83, 0xEC, 0x20}, (void *) pageClip, (void **) &gameClip},
            {0x005B57F0, 5, {0x83, 0xEC, 0x3C, 0x53, 0x55}, (void *) pageBlt, (void **) &gameBlt},
            {0x005B5C90, 6, {0x8B, 0x44, 0x24, 0x04, 0x6A, 0x00}, (void *) pageUnlock, (void **) &gameUnlock},
            {0x005B5BE0, 8, {0x83, 0xEC, 0x6C, 0xA0, 0xF4, 0xD3, 0x79, 0x00}, (void *) pageLock, (void **) &gameLock},
        };
        // 0052BC0F: mov eax,[esi+28h] / test / je / push ebx / push esi / call eax / add esp,8 / jmp / mov edx,[esi] / push ebx /
        // push esi / mov ecx,esi / call [edx+4]  ->  push ebx / push esi / call drawElement / add esp,8 / jmp on
        const uint8_t LOOP[25] = {0x8B, 0x46, 0x28, 0x85, 0xC0, 0x74, 0x09, 0x53, 0x56, 0xFF, 0xD0, 0x83, 0xC4, 0x08, 0xEB, 0x09,
                                  0x8B, 0x16, 0x53, 0x56, 0x8B, 0xCE, 0xFF, 0x52, 0x04};
        uint8_t *const loop = (uint8_t *) 0x0052BC0F;
        if (memcmp(loop, LOOP, sizeof(LOOP)) != 0) { mc::log("menu pages: NOT patched, 0052BC0F differs"); return false; }
        for (const Entry &e : ENTRIES)
            if (memcmp((const void *) e.at, e.bytes, e.size) != 0) { mc::log("menu pages: NOT patched, %08X differs", (unsigned) e.at); return false; }
        uint8_t *room = (uint8_t *) VirtualAlloc(nullptr, 256, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
        if (!room) { mc::log("menu pages: NOT patched (memory)"); return false; }
        DWORD old;
        for (const Entry &e : ENTRIES) {
            memcpy(room, e.bytes, e.size);
            room[e.size] = 0xE9;
            *(uint32_t *) (room + e.size + 1) = (uint32_t) (e.at + e.size - ((uintptr_t) room + e.size + 5));
            VirtualProtect((void *) e.at, 8, PAGE_EXECUTE_READWRITE, &old);
            *e.game = room;
            *(uint8_t *) e.at = 0xE9;
            *(uint32_t *) (e.at + 1) = (uint32_t) ((uintptr_t) e.hook - (e.at + 5));
            VirtualProtect((void *) e.at, 8, old, &old);
            room += 32;
        }
        VirtualProtect(loop, sizeof(LOOP), PAGE_EXECUTE_READWRITE, &old);
        const uint8_t head[3] = {0x53, 0x56, 0xE8}, tail[5] = {0x83, 0xC4, 0x08, 0xEB, 0x0C};
        memcpy(loop, head, 3);
        *(uint32_t *) (loop + 3) = (uint32_t) ((uintptr_t) drawElement - ((uintptr_t) loop + 7));
        memcpy(loop + 7, tail, 5);                           // ends at +12; the loop goes on at +25
        *(loop + 11) = 25 - 12;
        VirtualProtect(loop, sizeof(LOOP), old, &old);
        FlushInstructionCache(GetCurrentProcess(), nullptr, 0);
        return true;
    }
}

int __cdecl patch::map_page::briefing_main(dk2::CButton *btn, dk2::CFrontEndComponent *front) { return half(btn, front, 0); }
int __cdecl patch::map_page::briefing_sub(dk2::CButton *btn, dk2::CFrontEndComponent *front) { return half(btn, front, 1); }

int __cdecl patch::map_page::briefing_heading(dk2::CButton *btn, dk2::CFrontEndComponent *front) {
    dk2::FontObj *asked = &dk2::g_FontObj5_instance, *font = briefingFont(front, asked);
    if (font == asked) { gameHeader(asked, btn, front); return 1; }
    Recolor color(font, asked);
    gameHeader(font, btn, front);
    return 1;
}

int patch::map_page::entry_font(dk2::CFrontEndComponent *front, int window, int asked) {
    switch (window) {                                        // MWID_...: the big menus keep their size
    case 9: case 10: case 11: case 15: case 16: case 17: case 32: case 35: case 39: break;
    default: return asked;
    }
    dk2::FontObj *const fonts[] = {&dk2::g_FontObj2_instance, &dk2::g_FontObj3_instance, &dk2::g_FontObj4_instance, &dk2::g_FontObj5_instance,
                                   &dk2::g_FontObj6_instance, &dk2::g_FontObj7_instance, &dk2::g_FontObj8_instance, &dk2::g_FontObj9_instance};
    Scaling s;
    if (asked < 2 || asked > 9 || !scaling(front, s)) return asked;
    dk2::FontObj *font = fontFor(fonts[asked - 2], s.sy < s.sx ? s.sy : s.sx);
    for (int i = 0; i < 8; i++) if (fonts[i] == font) return i + 2;
    return asked;
}

int __cdecl patch::map_page::table(dk2::CButton *btn, dk2::CFrontEndComponent *front) {
    Scaling s;
    dk2::MySurface &tile = dk2::g_bgTiles_surf[16];          // Map-00
    if (!scaling(front, s) || !isArgb(tile)) return ((render_fn) 0x00541940)(btn, front);
    dk2::AABB tmp, list{80, 552, 80 + 1240, 552 + 608};      // the list's box on both pages: the table's rows go behind its rows
    list = *front->cgui_manager.scaleAabb_2560_1920(&tmp, &list);
    s.sy = (float) rowHeight(list) / ROW;
    int st = 0;
    drawScaled(&st, &front->surf65_btnRenderOut, at(16, 0, s.sx), at(119, 138, s.sy) - 138 + list.minY, &tile, s.sx, s.sy, 0);
    front->f30C1F = 0;
    return 1;
}

int __cdecl patch::map_page::picture(dk2::CButton *btn, dk2::CFrontEndComponent *front) {
    Scaling s;
    if (!scaling(front, s) || !screenIs32(front->surf65_btnRenderOut)) return ((render_fn) 0x00537C30)(btn, front);
    if (front->f30C1E < 1 || front->f30C1E > 3 || !front->f30D90) return 0;
    if (!readBack(&front->f30D40)) return ((render_fn) 0x00537C30)(btn, front);
    paint(front->surf65_btnRenderOut, at(0x1AD, 0, s.sx), at(0x95, 0, s.sy), (int) std::lround(g_readW * s.sx),
          (int) std::lround(g_readH * s.sy), 0, g_readW, g_readH);
    return 1;
}

int __cdecl patch::map_page::card_skirmish(dk2::CButton *btn, dk2::CFrontEndComponent *front) { return card(0x00540600, btn, front); }
int __cdecl patch::map_page::card_multi(dk2::CButton *btn, dk2::CFrontEndComponent *front) { return card(0x00540220, btn, front); }
int __cdecl patch::map_page::rows_skirmish(dk2::CButton *btn, dk2::CFrontEndComponent *front) { return rows(0x005410C0, btn, front); }
int __cdecl patch::map_page::rows_multi(dk2::CButton *btn, dk2::CFrontEndComponent *front) { return rows(0x00540BC0, btn, front); }

int __cdecl patch::map_page::header(dk2::CButton *btn, dk2::CFrontEndComponent *front) {
    Scaling s;
    dk2::FontObj *listFont = &dk2::g_FontObj2_instance, *font = scaling(front, s) ? fontFor(listFont, s.sy < s.sx ? s.sy : s.sx) : listFont;
    if (font == listFont) { gameHeader(listFont, btn, front); return 1; }
    Recolor color(font, listFont);
    gameHeader(font, btn, front);
    return 1;
}

// The list's own mouse and scroll code, run every frame; the click (CListBox::handleClick) uses the same row height after it.
dk2::CListBox *__cdecl patch::map_page::pick(dk2::CListBox *list, dk2::CFrontEndComponent *front) {
    typedef dk2::CListBox *(__cdecl *pick_fn)(dk2::CListBox *, dk2::CFrontEndComponent *);
    Scaling s;
    bool on = scaling(front, s);
    int h = on ? rowHeight(screenBox(list, front)) : ROW;
    list->itemHeight = h > ROW ? h : ROW;
    dk2::CListBox *r = ((pick_fn) 0x00530440)(list, front);
    if (on && list->f78_next) {                              // the few pixels left under the last row belong to it
        int last = (int) ((dk2::CVerticalSlider *) list->f78_next)->v_f28() + ROWS - 1;
        if (list->hoveredIdx > last) list->hoveredIdx = last;
    }
    return r;
}

void patch::map_page::init() {
    for (const Site &c : SITES) {
        const uint8_t *p = (const uint8_t *) c.at;
        if (*p != 0xE8 || c.at + 5 + *(const uint32_t *) (p + 1) != c.calls) {
            mc::log("map page: NOT patched, %08X differs from the game's 1.70 bytes", (unsigned) c.at);
            return;
        }
    }
    if (memcmp((const void *) SLIDER, SLIDER_BYTES, 5) != 0) { mc::log("map page: NOT patched, %08X differs", (unsigned) SLIDER); return; }
    uint8_t *back = (uint8_t *) VirtualAlloc(nullptr, 32, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    DWORD old;
    if (!back || !VirtualProtect((void *) PATCHED, PATCHED_SIZE, PAGE_EXECUTE_READWRITE, &old)) { mc::log("map page: NOT patched (memory)"); return; }
    memcpy(back, SLIDER_BYTES, 5);                           // the entry's three whole instructions, then on into the game's code
    back[5] = 0xE9;
    *(uint32_t *) (back + 6) = (uint32_t) (SLIDER + 5 - ((uintptr_t) back + 10));
    g_slider = (uintptr_t) back;
    for (const Site &c : SITES) *(uint32_t *) (c.at + 1) = (uint32_t) ((uintptr_t) c.hook - (c.at + 5));
    *(uint8_t *) SLIDER = 0xE9;
    *(uint32_t *) (SLIDER + 1) = (uint32_t) ((uintptr_t) sliderHook - (SLIDER + 5));
    VirtualProtect((void *) PATCHED, PATCHED_SIZE, old, &old);
    FlushInstructionCache(GetCurrentProcess(), (void *) PATCHED, PATCHED_SIZE);
    g_ready = true;
    if (hookPages()) mc::log("menu pages: patched (every page draws at the menu's real size)");
    mc::log("map page: patched (scroll bar, map table, %d calls)", (int) (sizeof(SITES) / sizeof(SITES[0])));
}
