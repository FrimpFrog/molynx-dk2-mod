//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0. See arrivals.h.
//
// 1. "A new species of creature has entered your Dungeon" (Mentor event 0x0D, recording portl003)
//    The Portal (sub_4DC9A0) raises it when the creature that comes out is of a type the keeper has not had yet, but:
//      - never in My Pet Dungeon (game mode 4);
//      - the "had it" flag is also set for creatures that start beside the Dungeon Heart, and for types 47 and up it lives
//        in our own table by game tick, where a flag from an earlier game of the same session could still count.
//    So for the mod's creatures the Portal asks announced() instead: false for the first of each type that comes through
//    the keeper's Portal in this level, in every mode. The game then goes on as it does for its own creatures.
//      0x004DCA8A  E8 rel32 call sub_4C0480 (thiscall player, type; ret 4) -> announced
// 2. The mod's creatures were made from copies of vanilla ones, so the Mentor called them by the donor's name ("A Bile
//    Demon has become unhappy because it has no Lair" for the Dragon). A creature type holds three line numbers: unhappy
//    and angry (nine reasons each) and leaving. Numbers that still point at a vanilla creature's lines are replaced with
//    the game's own nameless ones ("One of your creatures has become unhappy ..."). A line of the mod's own stays.
//    The Classic Reaper keeps "A Horned Reaper".
//
#include <Windows.h>
#include <cstdint>
#include <cstring>
#include "patches/arrivals.h"
#include "patches/molynx_creatures.h"

namespace {
    namespace mc = patch::molynx_creatures;
    constexpr uint32_t FIRST_NEW = 47, CLASSIC_REAPER = 50;
    constexpr uintptr_t SITE = 0x004DCA8A, SEEN_FN = 0x004C0480, EVENT_FN = 0x004C4600, TICK_FN = 0x00517490;
    constexpr uint32_t NEW_SPECIES = 0x0D, PET_DUNGEON = 4, MENTOR_AT = 0x2E54, LINES_AT = 0x6CD;

    typedef uint32_t (__thiscall *seen_fn)(uint8_t *player, uint32_t type);
    typedef uint32_t (__thiscall *event_fn)(uint8_t *mentor, uint32_t event, uint32_t player, uint32_t creature, uint32_t arg, uint32_t show);
    typedef uint32_t (__thiscall *get_fn)(void *world);
    typedef uint32_t (__thiscall *by_index_fn)(void *world, uint32_t index);
    typedef uint8_t *(__thiscall *by_type_fn)(void *world, uint32_t type);

    uint8_t *world() { return *(uint8_t **) 0x006ED484; }
    void *slot(void *w, uint32_t at) { return (*(void ***) w)[at / 4]; }

    // which types each keeper's Portal has announced in this level; the player's tag is below 256
    uint32_t g_announced[256][8];
    uint32_t g_lastTick = 0;

    void newLevel(uint32_t tick) {                           // the game tick starts again with every level
        if (tick < g_lastTick) memset(g_announced, 0, sizeof(g_announced));
        g_lastTick = tick;
    }

    // the creature that just came out, for the message's "show me" button: the keeper's list, as the game walks it
    uint32_t newest(uint8_t *player, uint32_t type) {
        uint8_t **objects = (uint8_t **) 0x006EE540;
        for (uint8_t *c = objects[*(uint16_t *) (player + 6)]; c; c = objects[*(uint16_t *) (c + 0x10)])
            if (c[0x36F] == type) return *(uint16_t *) (c + 4);
        return 0;
    }

    uint32_t __fastcall announced(uint8_t *player, void * /*edx*/, uint32_t type) {
        type &= 0xFF;
        if (type < FIRST_NEW) return ((seen_fn) SEEN_FN)(player, type);
        newLevel(((get_fn) TICK_FN)(world()));
        uint32_t tag = *(uint16_t *) (player + 4), bit = 1u << (type & 31);
        uint32_t &bits = g_announced[tag & 0xFF][type >> 5];
        if (bits & bit) return 1;
        bits |= bit;
        if (*(uint32_t *) 0x0075AD4B == PET_DUNGEON)         // here the game skips its own announcement; elsewhere it follows
            ((event_fn) EVENT_FN)(world() + MENTOR_AT, NEW_SPECIES, tag, newest(player, type), 0, 1);
        return 0;
    }

    struct Family { uint16_t first, last, nameless; };       // line numbers of the vanilla creatures' versions
    constexpr Family FAMILIES[3] = {{576, 827, 828}, {846, 1097, 1098}, {1116, 1143, 1144}};   // unhappy, angry, leaving

    void nameless(void *w) {
        uint32_t count = ((get_fn) slot(w, 0xC4))(w), changed = 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t type = ((by_index_fn) slot(w, 0xB8))(w, i) & 0xFF;
            if (type < FIRST_NEW || type == CLASSIC_REAPER) continue;
            uint8_t *data = ((by_type_fn) slot(w, 0xC0))(w, type);
            if (!data) continue;
            uint16_t *line = (uint16_t *) (data + LINES_AT);
            for (int k = 0; k < 3; k++)
                if (line[k] >= FAMILIES[k].first && line[k] <= FAMILIES[k].last) { line[k] = FAMILIES[k].nameless; changed++; }
        }
        if (changed) mc::log("arrivals: %u Mentor lines no longer use another creature's name", (unsigned) changed);
    }
}

void patch::arrivals::portal_pass(void *w) {
    newLevel(((get_fn) TICK_FN)(w));
    nameless(w);
}

void patch::arrivals::init() {
    uint8_t *p = (uint8_t *) SITE;
    if (*p != 0xE8 || SITE + 5 + *(uint32_t *) (p + 1) != SEEN_FN) { mc::log("arrivals: NOT patched, %08X differs from the game's 1.70 bytes", (unsigned) SITE); return; }
    DWORD old;
    if (!VirtualProtect(p, 5, PAGE_EXECUTE_READWRITE, &old)) { mc::log("arrivals: NOT patched (VirtualProtect failed)"); return; }
    *(uint32_t *) (p + 1) = (uint32_t) ((uintptr_t) announced - (SITE + 5));
    VirtualProtect(p, 5, old, &old);
    FlushInstructionCache(GetCurrentProcess(), p, 5);
    mc::log("arrivals: patched (the first of each new creature through the Portal is announced, in every mode)");
}
