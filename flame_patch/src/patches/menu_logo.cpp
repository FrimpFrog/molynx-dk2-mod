//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0. See menu_logo.h.
//

#include <vector>
#include <cstdint>
#include <dk2/button/CButton.h>
#include <dk2/components/CFrontEndComponent.h>
#include <dk2/MySurface.h>
#include <dk2_functions.h>
#include <dk2_globals.h>
#include "patches/menu_logo.h"
#include "patches/logo_scale.h"
#include "patches/menu_look.h"

namespace {
    // The logo is 27% of the screen's height (291 px at 1080p; the art itself is 190 px), so it is as big against the menu
    // text at every resolution. It is resampled once per size. Its last visible line stands just above "Single Player Game"
    // (whose text is centred on 578 of the menu's 1920 grid lines).
    constexpr int PERCENT = 27, BOTTOM = 508;
    std::vector<uint32_t> g_px;
    dk2::MySurface g_scaled;
    const void *g_from = nullptr;
    int g_w = 0, g_h = 0, g_bottom = 0;                      // g_bottom: rows down to the last visible one

    dk2::MySurface *scaled(dk2::MySurface &src, int maxW, int screenH) {
        int sw = (int) src.size.w, sh = (int) src.size.h;
        bool argb = src.lpSurface && sw > 0 && sh > 0 && src.desc.dwRGBBitCount == 32 && !src.desc.isBytePerPixel
                    && (uint32_t) src.desc.dwRGBAlphaBitMask == 0xFF000000u && src.lPitch >= sw * 4;
        if (!argb) return &src;                                          // not the format we know: as it is
        int h = screenH * PERCENT / 100, w = h * sw / sh;
        if (w > maxW) { w = maxW; h = w * sh / sw; }
        if (w < 8 || h < 8) return &src;
        if (g_from != src.lpSurface || g_w != w || g_h != h) {
            g_px.resize((size_t) w * h);
            soles_logo::resample((const uint8_t *) src.lpSurface, sw, sh, (int) src.lPitch, g_px.data(), w, h);
            g_from = src.lpSurface; g_w = w; g_h = h;
            g_scaled = src;
            g_scaled.lpSurface = g_px.data();
            g_scaled.size.w = w; g_scaled.size.h = h;
            g_scaled.lPitch = w * 4;
            g_bottom = h;
            for (int left = w / 50 + 1; g_bottom > 1; g_bottom--) {
                int seen = 0;
                for (int x = 0; x < w; x++) seen += g_px[(size_t) (g_bottom - 1) * w + x] >> 24 > 128;
                if (seen >= left) break;
            }
        }
        return &g_scaled;
    }
}

int __cdecl patch::menu_logo::render(dk2::CButton *btn, dk2::CFrontEndComponent *front) {
    patch::menu_look::main_menu_drawn();
    dk2::AABB tmp, box = *btn->getScreenAABB(&tmp);
    dk2::AABB s = *front->cgui_manager.scaleAabb_2560_1920(&tmp, &box);
    dk2::MySurface *logo = scaled(front->Logo_surf, s.maxX - s.minX, (int) front->cgui_manager.height);
    int x = s.minX + (s.maxX - s.minX - (int) logo->size.w) / 2;
    int free = s.maxY - s.minY - (int) logo->size.h, y = s.minY + (free > 0 ? free / 2 : 0);
    if (logo == &g_scaled) y = BOTTOM * (int) front->cgui_manager.height / 1920 - g_bottom;
    if (y < 0) y = 0;
    int status = 0;
    dk2::MySurface_static_copy(&status, &front->surf65_btnRenderOut, x > 0 ? x : 0, y, logo, NULL, 0);
    return 1;
}
