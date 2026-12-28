//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0. See menu_voice.h.
//
#include "patches/menu_voice.h"
#include <Windows.h>
#include <mmsystem.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "dk2_functions.h"
#include "dk2_globals.h"
#include "patches/alternative_resources.h"
#include "patches/molynx_creatures.h"

namespace {
    namespace mc = patch::molynx_creatures;
    constexpr int MOST = 32;                                 // Open1.wav to Open32.wav
    constexpr DWORD WAIT = 900;                              // the menu is on the screen this long before the line starts

    std::vector<uint8_t> g_sound;                            // stays in place while Windows plays it
    DWORD g_quitUntil = 0;                                   // when the Quit line ends

    bool path(char *out, const char *name) {
        char wanted[MAX_PATH];
        if (snprintf(wanted, sizeof(wanted), "%sData\\Sound\\Menu\\%s.wav", dk2::fs_getExeDir(), name) >= (int) sizeof(wanted)) return false;
        return patch::alternative_resources::tryUse(out, MAX_PATH, wanted);
    }

    // the player's own settings: Master and Speech volume, and speech switched off
    int volume() {
        auto &cfg = dk2::MyResources_instance.soundCfg;
        if (dk2::cmd_flag_NOSOUND || !cfg.speechEnabled) return 0;
        int master = cfg.masterVolume, speech = cfg.speechVolume;
        master = master < 0 ? 0 : master > 100 ? 100 : master;
        speech = speech < 0 ? 0 : speech > 100 ? 100 : speech;
        return master * speech / 100;
    }

    // plays a 16-bit PCM file and returns its length in ms, 0 if it could not
    DWORD play(const char *name) {
        char file[MAX_PATH];
        int loud = volume();
        if (loud == 0 || !path(file, name)) return 0;
        FILE *f = fopen(file, "rb");
        if (!f) return 0;
        std::vector<uint8_t> d;
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (size > 44 && size < 16 * 1024 * 1024) d.resize(size);
        bool ok = !d.empty() && fread(d.data(), 1, d.size(), f) == d.size();
        fclose(f);
        if (!ok || memcmp(d.data(), "RIFF", 4) != 0 || memcmp(d.data() + 8, "WAVE", 4) != 0) return 0;
        uint32_t rate = 0, length = 0;
        for (size_t at = 12; at + 8 <= d.size();) {
            uint32_t n;
            memcpy(&n, &d[at + 4], 4);
            size_t left = d.size() - at - 8;
            if (memcmp(&d[at], "fmt ", 4) == 0 && n >= 16 && n <= left) {
                uint16_t kind, bits;
                memcpy(&kind, &d[at + 8], 2);
                memcpy(&bits, &d[at + 22], 2);
                if (kind != 1 || bits != 16) return 0;
                memcpy(&rate, &d[at + 16], 4);               // bytes per second
            } else if (memcmp(&d[at], "data", 4) == 0) {
                length = n < left ? n : (uint32_t) left;
                for (size_t i = at + 8; i + 2 <= at + 8 + length; i += 2) {
                    int16_t v;
                    memcpy(&v, &d[i], 2);
                    v = (int16_t) (v * loud / 100);
                    memcpy(&d[i], &v, 2);
                }
                break;
            }
            if (n > left) break;
            at += 8 + (size_t) n + (n & 1);
        }
        if (!rate || !length) return 0;
        PlaySoundA(nullptr, nullptr, 0);                     // the line before stops, then its memory may go
        g_sound.swap(d);
        ok = PlaySoundA((LPCSTR) g_sound.data(), nullptr, SND_MEMORY | SND_ASYNC | SND_NODEFAULT) != 0;
        mc::log("menu voice: %s%s", name, ok ? "" : " could not be played");
        return ok ? (DWORD) ((uint64_t) length * 1000 / rate) : 0;
    }
}

void patch::menu_voice::init() {}

void patch::menu_voice::menuShown() {
    static bool done = false;                                // once each time the game is started
    static DWORD first = 0;
    if (done) return;
    DWORD now = GetTickCount();
    if (!first) first = now | 1;
    if (now - first < WAIT) return;
    done = true;
    int count = 0;
    char name[16], file[MAX_PATH];
    while (count < MOST) {
        snprintf(name, sizeof(name), "Open%d", count + 1);
        if (!path(file, name)) break;
        count++;
    }
    if (!count) return;
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    uint32_t x = t.LowPart ^ (now * 2654435761u) ^ GetCurrentProcessId() * 40503u;
    x ^= x >> 15; x *= 0x2C1B3C6Du; x ^= x >> 12; x *= 0x297A2D39u; x ^= x >> 15;
    snprintf(name, sizeof(name), "Open%d", (int) (x % (uint32_t) count) + 1);
    play(name);
}

void patch::menu_voice::quitPressed() {
    DWORD ms = play("Quit");
    g_quitUntil = ms ? (GetTickCount() + ms) | 1 : 0;
}

void patch::menu_voice::finish() {
    if (g_quitUntil) {
        int left = (int) (g_quitUntil - GetTickCount());
        if (left > 0) Sleep(left < 6000 ? left : 6000);
    }
    PlaySoundA(nullptr, nullptr, 0);
}
