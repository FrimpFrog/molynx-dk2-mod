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

    const copy_fn gameCopy = (copy_fn) 0x0052CF90;
    const text_fn gameText = (text_fn) 0x0062CAE0;
    const blt_fn gameBlt = (blt_fn) 0x005B57F0;
    const unlock_fn gameUnlock = (unlock_fn) 0x005B5C90;
    const lock_fn gameLock = (lock_fn) 0x005B5BE0;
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
    dk2::FontObj *fontFor(dk2::FontObj *asked, float s) {
        const Size sizes[] = {{12, &dk2::g_FontObj2_instance}, {14, &dk2::g_FontObj3_instance}, {16, &dk2::g_FontObj4_instance},
                              {18, &dk2::g_FontObj5_instance}, {20, &dk2::g_FontObj6_instance}, {24, &dk2::g_FontObj7_instance},
                              {28, &dk2::g_FontObj8_instance}, {36, &dk2::g_FontObj9_instance}};
        float want = 0;
        for (const Size &z : sizes) if (z.font == asked) want = z.points * s * 1.08f;
        dk2::FontObj *best = asked;
        for (const Size &z : sizes) if (z.points <= want && z.font->font) best = z.font;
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
    constexpr uintptr_t SLIDER = 0x00551490;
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
    if (!back || !VirtualProtect((void *) 0x540000, 0x12000, PAGE_EXECUTE_READWRITE, &old)) { mc::log("map page: NOT patched (memory)"); return; }
    memcpy(back, SLIDER_BYTES, 5);                           // the entry's three whole instructions, then on into the game's code
    back[5] = 0xE9;
    *(uint32_t *) (back + 6) = (uint32_t) (SLIDER + 5 - ((uintptr_t) back + 10));
    g_slider = (uintptr_t) back;
    for (const Site &c : SITES) *(uint32_t *) (c.at + 1) = (uint32_t) ((uintptr_t) c.hook - (c.at + 5));
    *(uint8_t *) SLIDER = 0xE9;
    *(uint32_t *) (SLIDER + 1) = (uint32_t) ((uintptr_t) sliderHook - (SLIDER + 5));
    VirtualProtect((void *) 0x540000, 0x12000, old, &old);
    FlushInstructionCache(GetCurrentProcess(), (void *) 0x540000, 0x12000);
    g_ready = true;
    mc::log("map page: patched (scroll bar, map table, %d calls)", (int) (sizeof(SITES) / sizeof(SITES[0])));
}
