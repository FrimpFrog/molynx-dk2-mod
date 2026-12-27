//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
//
// Films are played by Electronic Arts' own library inside the game: it opens the .tgq itself, so Flame's resource folders
// never applied to them, and it copies each picture to the screen at its own size, a small box on a modern menu.
//      0x005A8F80  E8 rel32 call sub_5A7A80 (cdecl path, window, settings)      -> openFilm
//      0x005A8C57  E8 rel32 call sub_5A9050 (this = the film; draws one frame)  -> drawFrame
// The film's rectangle on the screen is at +0C width, +10 height, +14 left, +18 top; its settings' record is at +0, with the
// two surfaces at +14 and +18 and the size of the pictures at +60 height, +64 width.
// The game's own films are 320x480 and were meant to be seen at 640x480: a film taller than wide has half its width.
//
#include "patches/cutscenes.h"
#include <Windows.h>
#include <ddraw.h>
#include <cstdint>
#include <cstring>
#include "dk2_functions.h"
#include <gog_globals.h>
#include "patches/alternative_resources.h"
#include "patches/molynx_creatures.h"

namespace {
    namespace mc = patch::molynx_creatures;
    constexpr uintptr_t OPEN_SITE = 0x005A8F80, OPEN_FN = 0x005A7A80, DRAW_SITE = 0x005A8C57, DRAW_FN = 0x005A9050;
    constexpr uint32_t DOUBLE_BUFFERED = 0x8000000, STRAIGHT_TO_SCREEN = 0x400;     // bits of the settings' flags, +04
    constexpr uint32_t VIDEO_FORMATS = 0x2 | 0x4;     // bits of the settings' allowed ways, +08: YUY2 copy, YUY2 overlay

    typedef void *(__cdecl *open_fn)(const char *path, void *window, void *settings);
    typedef uint32_t (__fastcall *draw_fn)(uint8_t *film);

    void *__cdecl openFilm(const char *path, void *window, void *settings) {
        // Flame's other renderer ([gog] enabled) has its own way for films, and refuses the surface that the other way needs.
        if (!gog::orig::pIDirectDraw4) {
            // straight to the screen a picture can't be enlarged, and one that is too wide runs over: make it apart, then copy it
            *(uint32_t *) ((uint8_t *) settings + 4) &= ~STRAIGHT_TO_SCREEN;
            // and in plain colour: where ddraw says it can copy YUY2 (DDrawCompat, which GOG's copy ships, does) the library would
            // write YUY2 pictures instead, and they come out green and pink at half the width
            *(uint32_t *) ((uint8_t *) settings + 8) &= ~VIDEO_FORMATS;
        }
        const char *name = path;
        for (const char *p = path; *p; p++) if (*p == '\\' || *p == '/' || *p == ':') name = p + 1;
        char own[MAX_PATH], wanted[MAX_PATH];
        const char *dir = dk2::fs_getExeDir();
        if (strlen(dir) + strlen(name) + 16 < MAX_PATH) {
            strcpy(wanted, dir);
            strcat(wanted, "Data\\Movies\\");
            strcat(wanted, name);
            if (patch::alternative_resources::tryUse(own, MAX_PATH, wanted)) {
                void *film = ((open_fn) OPEN_FN)(own, window, settings);
                mc::log("film: %s%s", own, film ? "" : " can't be opened, the game's own is used");
                if (film) return film;
            }
        }
        return ((open_fn) OPEN_FN)(path, window, settings);
    }

    uint32_t __fastcall drawFrame(uint8_t *film) {
        uint8_t *set = *(uint8_t **) film;
        int height = *(int *) (set + 0x60), width = *(int *) (set + 0x64);
        auto *surf = *(IDirectDrawSurface2 **) (set + (*(uint32_t *) (set + 4) & DOUBLE_BUFFERED ? 0x18 : 0x14));
        DDSURFACEDESC d;
        memset(&d, 0, sizeof d);
        d.dwSize = sizeof d;
        if (surf && width > 0 && height > 0 && SUCCEEDED(surf->GetSurfaceDesc(&d)) && d.dwWidth && d.dwHeight) {
            if (width < height) width *= 2;
            int sw = (int) d.dwWidth, sh = (int) d.dwHeight;
            int w = sw, h = (int) ((int64_t) sw * height / width);
            if (h > sh) { h = sh; w = (int) ((int64_t) sh * width / height); }
            int *box = (int *) (film + 0x0C);
            box[0] = w;
            box[1] = h;
            box[2] = (sw - w) / 2;
            box[3] = (sh - h) / 2;
            if (gog::orig::pIDirectDrawSurface4_640x480)     // that renderer copies a film into this one first, then over the whole screen
                for (int i = 0; i < 4; i++) box[i] = (int) ((int64_t) box[i] * (i & 1 ? 480 : 640) / (i & 1 ? sh : sw));
        }
        return ((draw_fn) DRAW_FN)(film);
    }

    bool isCall(uintptr_t site, uintptr_t fn) { return *(uint8_t *) site == 0xE8 && site + 5 + *(uint32_t *) (site + 1) == fn; }

    bool redirect(uintptr_t site, void *to) {
        DWORD old;
        if (!VirtualProtect((void *) site, 5, PAGE_EXECUTE_READWRITE, &old)) return false;
        *(uint32_t *) (site + 1) = (uint32_t) ((uintptr_t) to - (site + 5));
        VirtualProtect((void *) site, 5, old, &old);
        FlushInstructionCache(GetCurrentProcess(), (void *) site, 5);
        return true;
    }
}

void patch::cutscenes::init() {
    if (!isCall(OPEN_SITE, OPEN_FN) || !isCall(DRAW_SITE, DRAW_FN)) { mc::log("films: NOT patched, the code differs from the game's 1.70 bytes"); return; }
    bool ok = redirect(OPEN_SITE, (void *) openFilm);
    ok &= redirect(DRAW_SITE, (void *) drawFrame);
    mc::log(ok ? "films: patched (the mod's own films first, filling the screen)" : "films: NOT patched (VirtualProtect failed)");
}
