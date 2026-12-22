//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0. See menu_look.h.
//
// Hook (address: expected bytes -> new bytes)
//   0x00533532   E8 rel32 call CGuiManager::doDraw2dGui (0x0052BBD0, thiscall, 1 stack arg) in CFrontEndComponent::
//                draw2dGui_0 -> drawGui. At this point the game has drawn the 3D room, locked that picture and put its
//                address in surf65_btnRenderOut; the menu's text, logo and mouse are drawn on it next. So the look
//                changes the room only, and the text stays as crisp and as bright as before.
// The other menu pages keep a weaker version (the campaign map has to stay readable); the change is eased.
// If the picture is slow to read on some machine, the look switches itself off for the session (see SLOW_MS).
//
#include "patches/menu_grade.h"   // before Windows.h, whose min / max / near / far macros would break it
#include <Windows.h>
#include <cstdint>
#include <cstring>
#include <dk2/components/CFrontEndComponent.h>
#include "patches/menu_look.h"
#include "patches/molynx_creatures.h"

namespace {
    namespace mc = patch::molynx_creatures;
    typedef int (__thiscall *draw_gui_fn)(void *gui, dk2::CFrontEndComponent *front);

    constexpr uintptr_t CALL_AT = 0x00533532, GAME_DRAW = 0x0052BBD0;
    constexpr float OTHER_PAGES = 0.45f, EASE_SECONDS = 0.8f;   // light on the other pages; the fog is the first page's only
    constexpr double SLOW_MS = 9.0;      // average cost of a frame that is still fine at 60 frames a second

    uintptr_t g_draw = GAME_DRAW;
    soles_menu::Grade g_grade;
    bool g_mainMenu = false, g_off = false;
    float g_strength = 0;
    double g_cost = 0;
    int g_frames = 0;

    double now() {
        static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
        LARGE_INTEGER t;
        QueryPerformanceCounter(&t);
        return (double) t.QuadPart / (double) f.QuadPart;
    }

    void applyLook(dk2::CFrontEndComponent *front) {
        const dk2::MySurface &s = front->surf65_btnRenderOut;
        if (!s.lpSurface) return;
        if (s.desc.dwRGBBitCount != 32 || (uint32_t) s.desc.dwRBitMask != 0xFF0000u || (uint32_t) s.desc.dwGBitMask != 0xFF00u
            || (uint32_t) s.desc.dwBBitMask != 0xFFu) {
            g_off = true;
            mc::log("menu look: not used, the picture is %u-bit", (unsigned) s.desc.dwRGBBitCount);
            return;
        }
        dk2::AABB full{0, 0, 2560, 1920}, tmp;
        dk2::AABB r = *front->cgui_manager.scaleAabb_2560_1920(&tmp, &full);   // the 4:3 picture, without the black sides
        int W = (int) s.size.w, H = (int) s.size.h;
        int x0 = r.minX > 0 ? r.minX : 0, y0 = r.minY > 0 ? r.minY : 0, x1 = r.maxX < W ? r.maxX : W, y1 = r.maxY < H ? r.maxY : H;
        if (x1 <= x0 || y1 <= y0 || s.lPitch < W * 4) return;

        static double last = now(), start = last;
        double t = now(), dt = t - last;
        last = t;
        if (dt > 1) g_strength = 0;                         // back in the menu after a game: fade in again
        if (dt > 0.1) dt = 0.1;
        float target = g_mainMenu ? 1.0f : OTHER_PAGES, step = (float) (dt / EASE_SECONDS);
        g_strength = g_strength < target ? (g_strength + step < target ? g_strength + step : target)
                                         : (g_strength - step > target ? g_strength - step : target);
        g_grade.apply((uint8_t *) s.lpSurface + (ptrdiff_t) y0 * s.lPitch + x0 * 4, s.lPitch, x1 - x0, y1 - y0, g_strength,
                      (g_strength - OTHER_PAGES) / (1 - OTHER_PAGES), (float) (t - start));

        double ms = (now() - t) * 1000;
        g_cost += (ms - g_cost) * (g_frames < 20 ? 1.0 / (g_frames + 1) : 0.05);
        if (++g_frames == 120) mc::log("menu look: %dx%d, %.1f ms a frame", x1 - x0, y1 - y0, g_cost);
        if (g_frames >= 60 && g_cost > SLOW_MS) {
            g_off = true;
            mc::log("menu look: switched off, %.1f ms a frame is too slow here", g_cost);
        }
    }

    int __fastcall drawGui(void *gui, void * /*edx*/, dk2::CFrontEndComponent *front) {
        if (!g_off && front) applyLook(front);
        g_mainMenu = false;                                 // set again by the logo, if this frame draws it
        return ((draw_gui_fn) g_draw)(gui, front);
    }
}

void patch::menu_look::main_menu_drawn() { g_mainMenu = true; }

void patch::menu_look::init() {
    uint8_t *p = (uint8_t *) CALL_AT;
    static const uint8_t before[] = {0x89, 0x42, 0x24};     // mov [edx+24h], eax: the lock's last field
    if (*p != 0xE8 || memcmp(p - 3, before, 3) != 0) { mc::log("menu look: NOT patched, %08X differs from the game's 1.70 bytes", (unsigned) CALL_AT); return; }
    g_draw = CALL_AT + 5 + *(uint32_t *) (p + 1);           // the game's function, or whatever Flame put there
    DWORD old;
    if (!VirtualProtect(p, 5, PAGE_EXECUTE_READWRITE, &old)) { mc::log("menu look: NOT patched (VirtualProtect failed)"); return; }
    *(uint32_t *) (p + 1) = (uint32_t) ((uintptr_t) drawGui - (CALL_AT + 5));
    VirtualProtect(p, 5, old, &old);
    FlushInstructionCache(GetCurrentProcess(), p, 5);
    mc::log("menu look: patched (light, glow, red fog behind the menu)");
}
