//
// Molynx mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
//
// Portal Lures, DKII.EXE 1.70 run by Flame f6e2a3d. Hover the mouse over one of your own Portals and the
// game's world tooltip ("Portal.  Health: 100%.  Creatures attracted: 3 / 15.  Portals owned: 1.") goes on:
//     "  Your rooms lure: Goblin, Warlock, Krefft.  Not yet: Dragon (Lair 12/25, Hatchery 0/25), Orc (Workshop)."
// Same box, same font, same wording style as the game's own tooltips. Nothing in the game's state is written,
// so it cannot desync a multiplayer game; it only reads what the Portal itself reads.
//
// Which types are listed: those the Portal can bring here at all (in this keeper's creature pool for the
// level, AVAILABLE_VIA_PORTAL 0x400, not IS_UNIQUE 0x8000000: the same tests as Entrance_cpp_4DBF90).
// "lure" = every attraction entry holds (the game's own CPlayer::sub_4DC810 is asked, and
// portal_lures_text.h explains which entry fails) and the first entry's room still weighs more than the
// creatures of that type you have (Entrance's weight, from the game's own sub_4DCE70 per room).
// See portal_lures_text.h for the rules.
//
// Hook (address: expected bytes -> new bytes; checked first, logs "NOT patched" to flame\molynx.log if they differ)
//   0x0042E78C  E8 rel32 call CDefaultPlayerInterface::sub_42D4A0 (builds the world tooltip's wide text in
//               g_wchar_buf 0x00740780, 512 wchar; the caller turns it into MBStr_741120, 512 bytes, and draws it
//               with FontObj_3 in the tooltip view) inside CDefaultPlayerInterface::sub_42E590 -> tooltipText
//   0x00419425  C7 44 24 30 90 01 00 00 (the tooltip view's height, 400 of 1920, when the view is made)
//   0x0042E6EB  C7 44 24 40 90 01 00 00 (the same height as the tooltip's layout limit)
//               -> 800 at both, together or not at all: the game's own tooltips hold 1 to 3 lines; the Portal's now
//               needs more. The box is sized to the text, so every other tooltip looks as before. Without these two
//               the lures text is kept to MAX_SUFFIX_SMALL characters.
//   0x004DBE1C  E8 rel32 call CPlayer::sub_4DC810 in sub_4DBD90 (the Portal's slot pass)
//   0x004DC089  E8 rel32 call CPlayer::sub_4DC810 in Entrance_cpp_4DBF90 (the Portal's candidate pass)
//               -> attractCheck: the game's answer, and for the Tentacle (type 55) also a Lair tile of the keeper's
//               own touching Water on one of its four sides. Both sites or neither. Flame f6e2a3d replaces neither
//               function (Flame.dll exports checked). The tooltip and the page call 0x004DC810 itself, not these sites.
// Game functions called (their first bytes are checked too):
//   0x004DC810  CPlayer::sub_4DC810(type)                thiscall, ret 4   every attraction entry holds
//   0x004DCE70  sub_4DCE70(CRoom *)                      cdecl            a room's lure weight
//   0x004DC760  CPlayer::sub_4DC760()                 thiscall         the creatures the keeper's Portals allow in all
//   0x00506400  CCreaturePool::sub_506400(type)          thiscall, ret 4   type is in the pool (CPlayer +0x1109)
//   0x00553A60  MyMbStringList_idx1091_getMbString(id)   cdecl            a text of Text.str
//   0x00553B90  MBToUni_convert(src, dst, cap)           cdecl
//   0x00517490  CWorld::getGameTick                      thiscall
//   CWorld vtable +0xB8 type by index, +0xC0 data by type, +0xC4 type count, +0x1D8 map tile, +0x1FC tile valid,
//   +0x2BC the Water terrain id (CWorld +0x9BAE, from the level's Globals)
//

#include <Windows.h>
#include <cstdint>
#include <cstring>
#include <cwchar>
#include <string>
#include <vector>
#include "patches/portal_lures.h"
#include "patches/portal_lures_text.h"
#include "patches/molynx_creatures.h"

namespace {
    namespace mc = patch::molynx_creatures;
    namespace lt = portal_lures_text;

    // ------------------------------------------------------------------ the game (DKII.EXE 1.70)
    constexpr uintptr_t TOOLTIP_CALL = 0x0042E78C, TOOLTIP_TEXT_FN = 0x0042D4A0;
    constexpr uintptr_t ATTRACT_OK_FN = 0x004DC810, ROOM_LURE_FN = 0x004DCE70, POOL_HAS_FN = 0x00506400;
    constexpr uintptr_t PORTAL_LIMIT_FN = 0x004DC760;    // CPlayer::sub_4DC760(): how many creatures the keeper's Portals allow
    bool g_limitOk = false;
    constexpr uintptr_t GET_STRING_FN = 0x00553A60, MB_TO_UNI_FN = 0x00553B90, GAME_TICK_FN = 0x00517490;
    constexpr uintptr_t ATTRACT_CALLS[2] = {0x004DBE1C, 0x004DC089};
    wchar_t *const g_wcharBuf = (wchar_t *) 0x00740780;
    constexpr size_t WCHAR_BUF_LEN = 512;       // g_wchar_buf is 1024 bytes; MBStr_741120 512 bytes
    constexpr size_t BUF_SAFETY = 16;           // keep clear of the end (the MB copy is 512 bytes as well)
    constexpr size_t MAX_SUFFIX = 300;          // with the view 600 x 800 (of 2560 x 1920)
    constexpr size_t MAX_SUFFIX_SMALL = 150;    // with the game's 600 x 400
    size_t g_maxSuffix = MAX_SUFFIX_SMALL;
    constexpr uintptr_t VIEW_HEIGHT_MAKE = 0x00419425, VIEW_HEIGHT_LAYOUT = 0x0042E6EB;
    constexpr uint32_t VIEW_HEIGHT_GAME = 400, VIEW_HEIGHT_NEW = 800;
    void **const g_sceneObjects = (void **) 0x006EE540;
    void **const g_pCWorld = (void **) 0x006E5054;

    enum : uint32_t {
        // CDefaultPlayerInterface
        DPI_PLAYER_TAG = 0x08 /*u16*/, DPI_WORLD = 0x53, DPI_CURSOR_X = 0x1070, DPI_CURSOR_Y = 0x1074,
        DPI_HOVER_KIND = 0x1084, DPI_TOOLTIP_KEY = 0x10BE /*u16, the room branch writes the room's tag*/,
        // map tile
        TILE_ROOM = 0x02 /*u16 & 0xFFF*/, TILE_NEXT = 0x04 /*u8 x, u8 y: the room's next tile, 0,0 = end*/,
        TILE_TERRAIN = 0x0A /*u8*/,
        // CRoom
        ROOM_TAG = 0x04 /*u16*/, ROOM_NEXT = 0x08 /*u16*/, ROOM_TYPE = 0x18 /*u8*/, ROOM_OWNER = 0x1D /*u16*/,
        ROOM_TILES = 0xA7 /*u16*/, ROOM_FIRST_TILE = 0x2D /*u8 x, u8 y*/,
        // CPlayer
        PLAYER_TAG = 0x04 /*u16*/, PLAYER_CREATURES = 0x06 /*u16*/, PLAYER_ROOMS = 0x36 /*u16*/, PLAYER_MONEY = 0x7E, PLAYER_MANA = 0x82, PLAYER_POOL = 0x1109,
        // CCreature
        CREATURE_NEXT = 0x10 /*u16*/, CREATURE_TYPE = 0x36F /*u8*/, CREATURE_FLAGS_3E6 = 0x3E6 /*u8, bit 1: counts towards the Portals' limit*/,
        // MyCreatureDataObj
        DATA_ENTRIES = 0x5DA, DATA_FLAGS = 0x686, DATA_NAME_ID = 0x6AA /*u16*/, DATA_ENTRY_COUNT = 0x788 /*u8*/,
    };
    constexpr uint8_t ROOM_PORTAL = 3;
    constexpr uint32_t FLAG_AVAILABLE_VIA_PORTAL = 0x400, FLAG_IS_UNIQUE = 0x8000000;

    // Text.str ids of the room names (Rooms.kwd nameStringId, room type = index)
    constexpr uint16_t ROOM_NAME_IDS[] = {0, 2438, 2434, 2432, 2436, 460, 2440, 2442, 2462, 2446, 2444, 2452, 2450,
                                          2458, 2456, 2460, 2448, 2464};

    typedef int (__thiscall *text_fn)(void *dpi);
    typedef int (__thiscall *attract_fn)(void *player, uint32_t type);
    typedef int (__thiscall *limit_fn)(void *player);
    typedef int (__cdecl *lure_fn)(void *room);
    typedef int (__thiscall *pool_fn)(void *pool, uint32_t type);
    typedef uint8_t *(__cdecl *get_string_fn)(uint32_t id);
    typedef BOOL (__cdecl *mb_to_uni_fn)(uint8_t *src, wchar_t *dst, int cap);
    typedef uint32_t (__thiscall *count_fn)(void *world);
    typedef uint32_t (__thiscall *type_by_index_fn)(void *world, uint32_t index);
    typedef uint8_t *(__thiscall *data_by_type_fn)(void *world, uint32_t type);
    typedef uint8_t *(__thiscall *tile_fn)(void *world, int x, int y);
    typedef int (__thiscall *tile_valid_fn)(void *world, int x, int y);
    typedef uint8_t (__thiscall *water_id_fn)(void *world);
    typedef uint32_t (__thiscall *game_tick_fn)(void *world);

    template<typename T> T at(const void *base, uint32_t off) { T v; memcpy(&v, (const uint8_t *) base + off, sizeof(T)); return v; }
    void **vtable(void *obj) { return *(void ***) obj; }
    uint8_t *scene(uint16_t tag) { return (uint8_t *) g_sceneObjects[tag]; }

    // a text of Text.str as wide characters ("" when the game has none)
    std::wstring gameText(uint32_t id) {
        if (id == 0) return std::wstring();
        uint8_t *mb = ((get_string_fn) GET_STRING_FN)(id);
        if (!mb || !*mb) return std::wstring();
        wchar_t wide[128] = {0};
        if (!((mb_to_uni_fn) MB_TO_UNI_FN)(mb, wide, 127)) return std::wstring();
        wide[127] = 0;
        return std::wstring(wide);
    }

    std::vector<bool> g_mismatchLogged;

    // ------------------------------------------------------------------ the Tentacle's water rule
    lt::TileView tileView(void *world, int x, int y) {
        if (x < 0 || y < 0 || !((tile_valid_fn) vtable(world)[0x1FC / 4])(world, x, y)) return {false, 0, 0, 0};
        uint8_t *tile = ((tile_fn) vtable(world)[0x1D8 / 4])(world, x, y);
        if (!tile) return {false, 0, 0, 0};
        uint16_t tag = at<uint16_t>(tile, TILE_ROOM) & 0xFFF;
        uint8_t *room = tag ? scene(tag) : nullptr;
        return {true, tile[TILE_TERRAIN], room ? room[ROOM_TYPE] : (uint8_t) 0, room ? at<uint16_t>(room, ROOM_OWNER) : (uint16_t) 0};
    }

    // Walks the keeper's Lairs tile by tile (the chain sub_4DCE70 walks: CRoom +0x2D, then MyMapElement +4) and stops at
    // the first tile touching Water. A few hundred tiles at most; the Portal code asks through the cache below.
    bool lairNextToWaterNow(uint8_t *player) {
        void *world = *g_pCWorld;
        if (!world || !player) return false;
        uint8_t water = ((water_id_fn) vtable(world)[0x2BC / 4])(world);
        uint16_t me = at<uint16_t>(player, PLAYER_TAG);
        auto view = [world](int x, int y) { return tileView(world, x, y); };
        uint16_t tag = at<uint16_t>(player, PLAYER_ROOMS);
        for (int guard = 0; tag != 0 && guard < 4096; ++guard) {
            uint8_t *room = scene(tag);
            if (!room) break;
            if (room[ROOM_TYPE] == lt::ROOM_LAIR) {
                int x = room[ROOM_FIRST_TILE], y = room[ROOM_FIRST_TILE + 1];
                for (int n = 0; (x || y) && n < 4096; ++n) {
                    if (lt::lairTileTouchesWater(x, y, me, water, view)) return true;
                    if (!((tile_valid_fn) vtable(world)[0x1FC / 4])(world, x, y)) break;
                    uint8_t *tile = ((tile_fn) vtable(world)[0x1D8 / 4])(world, x, y);
                    if (!tile) break;
                    x = tile[TILE_NEXT]; y = tile[TILE_NEXT + 1];
                }
            }
            tag = at<uint16_t>(room, ROOM_NEXT);
        }
        return false;
    }

    // The Portal code's answer, cached per keeper. Only the game's simulation (attractCheck) reads or writes it, so
    // every machine in a multiplayer game sees the same values; the tooltip and the page compute it afresh.
    // Recomputed when the keeper's Lairs change (tile total or room tags), on a new world or a jump back in time
    // (a loaded save), and at least every WATER_RECHECK ticks (a bridge built over the water).
    constexpr uint32_t WATER_RECHECK = 64;
    struct WaterCache { void *world = nullptr; uint8_t *player = nullptr; uint32_t tick = 0, lairs = 0; bool result = false; };
    WaterCache g_water[16];
    uint32_t g_waterChecks = 0, g_waterScans = 0;

    bool lairNextToWaterCached(uint8_t *player) {
        void *world = *g_pCWorld;
        if (!world) return false;
        uint32_t tick = ((game_tick_fn) GAME_TICK_FN)(world);
        uint32_t lairs = 0;     // the keeper's Lairs in one number: tile counts and tags
        uint16_t tag = at<uint16_t>(player, PLAYER_ROOMS);
        for (int guard = 0; tag != 0 && guard < 4096; ++guard) {
            uint8_t *room = scene(tag);
            if (!room) break;
            if (room[ROOM_TYPE] == lt::ROOM_LAIR) lairs = lairs * 31 + tag * 4099u + at<uint16_t>(room, ROOM_TILES) + 1;
            tag = at<uint16_t>(room, ROOM_NEXT);
        }
        ++g_waterChecks;
        WaterCache *slot = nullptr;
        for (WaterCache &c : g_water) if (c.player == player) { slot = &c; break; }
        if (!slot) {
            slot = &g_water[at<uint16_t>(player, PLAYER_TAG) % 16];
            slot->world = nullptr;
        }
        if (slot->world != world || slot->player != player || slot->lairs != lairs || tick < slot->tick || tick - slot->tick >= WATER_RECHECK) {
            slot->world = world; slot->player = player; slot->lairs = lairs; slot->tick = tick;
            slot->result = lairNextToWaterNow(player);
            ++g_waterScans;
        }
        return slot->result;
    }

    // in place of `call CPlayer::sub_4DC810` (thiscall player, type; ret 4) at the two Portal sites
    int __fastcall attractCheck(uint8_t *player, void *, uint32_t type) {
        int ok = ((attract_fn) ATTRACT_OK_FN)(player, type);
        if (!ok || (uint8_t) type != lt::TYPE_TENTACLE) return ok;
        return lairNextToWaterCached(player) ? ok : 0;
    }

    // the keeper's rooms, once: tiles and lure weight per room type
    void readKeeper(uint8_t *player, lt::Keeper &k) {
        memset(&k, 0, sizeof(k));
        k.gold = at<int32_t>(player, PLAYER_MONEY);
        k.mana = at<int32_t>(player, PLAYER_MANA);
        k.lairByWater = lairNextToWaterNow(player);
        uint16_t tag = at<uint16_t>(player, PLAYER_ROOMS);
        for (int guard = 0; tag != 0 && guard < 4096; ++guard) {
            uint8_t *room = scene(tag);
            if (!room) break;
            uint8_t type = room[ROOM_TYPE];
            k.tiles[type] += at<uint16_t>(room, ROOM_TILES);
            k.lure[type] += ((lure_fn) ROOM_LURE_FN)(room);
            tag = at<uint16_t>(room, ROOM_NEXT);
        }
        tag = at<uint16_t>(player, PLAYER_CREATURES);
        for (int guard = 0; tag != 0 && guard < 4096; ++guard) {
            uint8_t *c = scene(tag);
            if (!c) break;
            k.owned[c[CREATURE_TYPE]] += 1;
            if (c[CREATURE_FLAGS_3E6] & 2) k.portalCreatures += 1;      // as the Portal counts them (0x004DC0B8)
            tag = at<uint16_t>(c, CREATURE_NEXT);
        }
        if (g_limitOk) k.portalLimit = ((limit_fn) PORTAL_LIMIT_FN)(player);
    }

    // Every creature type that can come through a Portal on this level, judged for this keeper: the one copy of
    // the rules that both the Portal tooltip and the Portal Lures page use. Names point into `store`.
    struct Judged {
        lt::Keeper keeper;
        std::vector<lt::Result> results;
        lt::Names names;
        std::vector<std::wstring> store;    // creature names at [type], room names at [256 + room]
    };
    bool judge(uint8_t *player, Judged &j) {
        void *world = *g_pCWorld;
        if (!world || !player) return false;
        readKeeper(player, j.keeper);
        j.results.clear();
        j.store.assign(512, std::wstring());
        memset(&j.names, 0, sizeof(j.names));
        for (uint32_t r = 1; r < sizeof(ROOM_NAME_IDS) / sizeof(ROOM_NAME_IDS[0]); ++r) {
            j.store[256 + r] = gameText(ROOM_NAME_IDS[r]);
            j.names.room[r] = j.store[256 + r].c_str();
        }
        uint32_t count = ((count_fn) vtable(world)[0xC4 / 4])(world);
        if (count > 255) count = 255;
        bool listed[256] = {};      // the hidden "Unique ..." entries answer +0xB8 with the ordinary type: list each type once
        if (g_mismatchLogged.size() < 256) g_mismatchLogged.assign(256, false);
        for (uint32_t i = 0; i < count; ++i) {
            uint8_t type = (uint8_t) ((type_by_index_fn) vtable(world)[0xB8 / 4])(world, i);
            if (listed[type]) continue;
            listed[type] = true;
            uint8_t *data = ((data_by_type_fn) vtable(world)[0xC0 / 4])(world, type);
            if (!data) continue;
            uint32_t flags = at<uint32_t>(data, DATA_FLAGS);
            if (!(flags & FLAG_AVAILABLE_VIA_PORTAL) || (flags & FLAG_IS_UNIQUE)) continue;
            if (!((pool_fn) POOL_HAS_FN)(player + PLAYER_POOL, type)) continue;

            lt::Entry entries[lt::MAX_ENTRIES];
            int n = data[DATA_ENTRY_COUNT];
            if (n > lt::MAX_ENTRIES) n = lt::MAX_ENTRIES;
            for (int e = 0; e < n; ++e) {
                entries[e].value = at<uint16_t>(data, DATA_ENTRIES + 3 * e);
                entries[e].kind = data[DATA_ENTRIES + 3 * e + 2];
            }
            lt::Result r = lt::evaluate(type, entries, n, j.keeper);
            bool game = ((attract_fn) ATTRACT_OK_FN)(player, type) != 0;   // the game's own verdict wins
            if (game != r.entriesHold) {
                if (!g_mismatchLogged[type]) {
                    g_mismatchLogged[type] = true;
                    mc::log("portal lures: type %u: the game says entries %s, the mod read %s (the game's verdict is shown)",
                            (unsigned) type, game ? "hold" : "fail", r.entriesHold ? "hold" : "fail");
                }
                r.entriesHold = game;
                if (game) {     // keep only the "working room" need
                    int kept = 0;
                    for (int k = 0; k < r.needCount; ++k) if (r.needs[k].need == 0) r.needs[kept++] = r.needs[k];
                    r.needCount = kept;
                }
            }
            j.store[type] = gameText(at<uint16_t>(data, DATA_NAME_ID));
            j.names.creature[type] = j.store[type].c_str();
            j.results.push_back(r);
        }
        return true;
    }

    // the suffix for this keeper's Portal tooltip; `room` = characters left
    std::wstring luresText(uint8_t *player, size_t room) {
        static Judged j;
        if (!judge(player, j)) return std::wstring();
        return lt::tooltipSuffix(j.results.data(), (int) j.results.size(), j.names, room);
    }

    // in place of `call CDefaultPlayerInterface::sub_42D4A0` (thiscall, no stack args)
    int __fastcall tooltipText(uint8_t *dpi, void *) {
        int made = ((text_fn) TOOLTIP_TEXT_FN)(dpi);
        if (!made || at<int32_t>(dpi, DPI_HOVER_KIND) == 0) return made;
        void *world = at<void *>(dpi, DPI_WORLD);
        if (!world) return made;
        int x = at<int32_t>(dpi, DPI_CURSOR_X), y = at<int32_t>(dpi, DPI_CURSOR_Y);
        if (!((tile_valid_fn) vtable(world)[0x1FC / 4])(world, x, y)) return made;
        uint8_t *tile = ((tile_fn) vtable(world)[0x1D8 / 4])(world, x, y);
        if (!tile) return made;
        uint16_t roomTag = at<uint16_t>(tile, TILE_ROOM) & 0xFFF;
        uint8_t *room = roomTag ? scene(roomTag) : nullptr;
        if (!room || room[ROOM_TYPE] != ROOM_PORTAL) return made;
        if (at<uint16_t>(dpi, DPI_TOOLTIP_KEY) != at<uint16_t>(room, ROOM_TAG)) return made;   // not the room text
        uint8_t *owner = scene(at<uint16_t>(room, ROOM_OWNER));
        uint8_t *me = scene(at<uint16_t>(dpi, DPI_PLAYER_TAG));
        if (!owner || owner != me) return made;                                                // not your Portal

        size_t len = wcsnlen(g_wcharBuf, WCHAR_BUF_LEN);
        if (len + BUF_SAFETY >= WCHAR_BUF_LEN) return made;
        size_t left = WCHAR_BUF_LEN - BUF_SAFETY - len;
        std::wstring more = luresText(owner, left < g_maxSuffix ? left : g_maxSuffix);
        if (more.empty()) return made;
        memcpy(g_wcharBuf + len, more.c_str(), (more.size() + 1) * sizeof(wchar_t));
        return made;
    }

    // ------------------------------------------------------------------ patching
    bool same(uintptr_t at, std::initializer_list<uint8_t> expect, const char *what) {
        std::vector<uint8_t> e(expect);
        if (memcmp((void *) at, e.data(), e.size()) == 0) return true;
        mc::log("NOT patched (portal lures): %s at %08X differs from the game's 1.70 bytes", what, (unsigned) at);
        return false;
    }

    bool write(uintptr_t at, const std::vector<uint8_t> &bytes) {
        DWORD old = 0, tmp = 0;
        if (!VirtualProtect((void *) at, bytes.size(), PAGE_EXECUTE_READWRITE, &old)) return false;
        memcpy((void *) at, bytes.data(), bytes.size());
        VirtualProtect((void *) at, bytes.size(), old, &tmp);
        FlushInstructionCache(GetCurrentProcess(), (void *) at, bytes.size());
        return true;
    }

    std::vector<uint8_t> movEspImm(uint8_t disp, uint32_t v) {   // C7 44 24 disp imm32: mov dword ptr [esp + disp], v
        return {0xC7, 0x44, 0x24, disp, (uint8_t) v, (uint8_t) (v >> 8), (uint8_t) (v >> 16), (uint8_t) (v >> 24)};
    }

    std::vector<uint8_t> callTo(uintptr_t at, uintptr_t to) {   // E8 rel32
        uint32_t rel = (uint32_t) (to - (at + 5));
        return {0xE8, (uint8_t) rel, (uint8_t) (rel >> 8), (uint8_t) (rel >> 16), (uint8_t) (rel >> 24)};
    }

    // the Tentacle's water rule: both Portal calls of CPlayer::sub_4DC810, or neither
    void patchWaterRule() {
        bool ok = same(ATTRACT_OK_FN, {0x53, 0x8B, 0x54, 0x24, 0x08, 0x55, 0x56, 0x57, 0x8B, 0xF9}, "CPlayer::sub_4DC810");
        ok &= same(GAME_TICK_FN, {0x8B, 0x41, 0x04, 0x8B, 0x40, 0x04, 0xC3}, "CWorld::getGameTick");
        for (uintptr_t site : ATTRACT_CALLS) {
            std::vector<uint8_t> was = callTo(site, ATTRACT_OK_FN);
            if (memcmp((void *) site, was.data(), was.size()) != 0) {
                mc::log("NOT patched (portal lures): the attraction call at %08X differs from the game's 1.70 bytes", (unsigned) site);
                ok = false;
            }
        }
        if (!ok) { mc::log("portal lures: Tentacle water rule NOT patched (the Tentacle comes on Lair 25 + Temple 25 alone)"); return; }
        if (!write(ATTRACT_CALLS[0], callTo(ATTRACT_CALLS[0], (uintptr_t) &attractCheck))) {
            mc::log("portal lures: Tentacle water rule NOT patched (VirtualProtect failed)");
            return;
        }
        if (!write(ATTRACT_CALLS[1], callTo(ATTRACT_CALLS[1], (uintptr_t) &attractCheck))) {
            write(ATTRACT_CALLS[0], callTo(ATTRACT_CALLS[0], ATTRACT_OK_FN));
            mc::log("portal lures: Tentacle water rule NOT patched (VirtualProtect failed; first site put back)");
            return;
        }
        mc::log("portal lures: Tentacle water rule patched (%08X, %08X): type %u also needs a Lair tile beside Water",
                (unsigned) ATTRACT_CALLS[0], (unsigned) ATTRACT_CALLS[1], (unsigned) lt::TYPE_TENTACLE);
    }

    void patchGame() {
        patchWaterRule();
        g_limitOk = same(PORTAL_LIMIT_FN, {0x33, 0xC0, 0x66, 0x8B, 0x41, 0x36, 0x56, 0x33, 0xF6, 0x57}, "CPlayer::sub_4DC760");
        bool ok = true;
        ok &= same(TOOLTIP_TEXT_FN, {0x53, 0x55, 0x56, 0x8B, 0xF1, 0x57, 0x8B, 0x86, 0x84, 0x10, 0x00, 0x00}, "CDefaultPlayerInterface::sub_42D4A0");
        ok &= same(ATTRACT_OK_FN, {0x53, 0x8B, 0x54, 0x24, 0x08, 0x55, 0x56, 0x57, 0x8B, 0xF9}, "CPlayer::sub_4DC810");
        ok &= same(ROOM_LURE_FN, {0x8B, 0x54, 0x24, 0x04, 0x83, 0xEC, 0x08, 0x33, 0xC9}, "sub_4DCE70");
        ok &= same(POOL_HAS_FN, {0x8B, 0x54, 0x24, 0x04, 0x56, 0x8B, 0x71, 0x0C}, "CCreaturePool::sub_506400");
        ok &= same(GET_STRING_FN, {0x8B, 0x44, 0x24, 0x04, 0x8B, 0x0D, 0x50, 0x15, 0x74, 0x00}, "getMbString");
        ok &= same(MB_TO_UNI_FN, {0x51, 0x56, 0x8B, 0x74, 0x24, 0x10}, "MBToUni_convert");
        std::vector<uint8_t> was = callTo(TOOLTIP_CALL, TOOLTIP_TEXT_FN);
        if (memcmp((void *) TOOLTIP_CALL, was.data(), was.size()) != 0) {
            mc::log("NOT patched (portal lures): the tooltip call at %08X differs from the game's 1.70 bytes", (unsigned) TOOLTIP_CALL);
            ok = false;
        }
        if (!ok) { mc::log("portal lures: NOT patched (the Portal tooltip stays as the game's)"); return; }
        // the taller tooltip: both heights or neither
        std::vector<uint8_t> makeWas = movEspImm(0x30, VIEW_HEIGHT_GAME), layoutWas = movEspImm(0x40, VIEW_HEIGHT_GAME);
        bool tall = memcmp((void *) VIEW_HEIGHT_MAKE, makeWas.data(), makeWas.size()) == 0
                    && memcmp((void *) VIEW_HEIGHT_LAYOUT, layoutWas.data(), layoutWas.size()) == 0;
        if (!tall) mc::log("portal lures: the tooltip heights at %08X / %08X differ from the game's 1.70 bytes; kept as they are",
                           (unsigned) VIEW_HEIGHT_MAKE, (unsigned) VIEW_HEIGHT_LAYOUT);
        if (tall) {
            if (write(VIEW_HEIGHT_MAKE, movEspImm(0x30, VIEW_HEIGHT_NEW))) {
                if (write(VIEW_HEIGHT_LAYOUT, movEspImm(0x40, VIEW_HEIGHT_NEW))) g_maxSuffix = MAX_SUFFIX;
                else { write(VIEW_HEIGHT_MAKE, makeWas); tall = false; }
            } else tall = false;
        }
        if (!write(TOOLTIP_CALL, callTo(TOOLTIP_CALL, (uintptr_t) &tooltipText))) {
            mc::log("portal lures: NOT patched (VirtualProtect failed)");
            return;
        }
        mc::log("portal lures: Portal tooltip hook patched (%08X); tooltip height %s; lures text up to %u characters",
                (unsigned) TOOLTIP_CALL, tall ? "800 (was 400)" : "400 (the game's)", (unsigned) g_maxSuffix);
    }
}

namespace patch::portal_lures {
    void init() { patchGame(); }

    // the Portal Lures page for the keeper at this machine (CDefaultPlayerInterface_instance 0x006CEA10, +8 player tag)
    portal_lures_text::Page pageForLocalKeeper() {
        static Judged j;
        uint8_t *dpi = (uint8_t *) 0x006CEA10;
        uint8_t *me = scene(at<uint16_t>(dpi, DPI_PLAYER_TAG));
        if (!judge(me, j)) return {L"Portal Lures", {}};
        return {lt::pageTitle(j.keeper), lt::pageLines(j.results.data(), (int) j.results.size(), j.names, j.keeper.tiles[ROOM_PORTAL] > 0)};
    }
}
