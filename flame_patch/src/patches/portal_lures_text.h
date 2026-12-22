//
// Molynx mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
//
// Portal Lures, the part without the game: which creature types a keeper's rooms lure through a Portal,
// and the text the Portal's world tooltip gets. No Windows and no game addresses here, so the unit tests
// (tests/portal_lures) build this same file natively and check it against every creature record.
//
// The rules are DKII.EXE 1.70's own (read in its disassembly):
//  * CPlayer::sub_4DC810 (the attraction check): every entry of the creature's attraction list must hold.
//    The list is MyCreatureDataObj +0x788 (u8 count) and +0x5DA (3-byte entries: u16 value, u8 kind).
//    The loader (loadCreatureType 0x00493567) builds each entry from the record's Attraction
//    {u32 kind, u16 roomId, u16 roomSize}: value = roomId (low byte) | (roomSize & 0xFF) << 8.
//      kind 1 (room): the keeper's tiles of that room type, all rooms summed (CPlayer::fun_4C6EB0),
//                     >= roomSize (unsigned).
//      kind 2 (gold): CPlayer money (+0x7E) >= value (unsigned).
//      kind 3 (mana): CPlayer mana (+0x82) >= value (signed).
//      kind 4 (creatures): the game compares with 0 (a bug in 1.70): always holds.
//      kind 0 or > 4: holds.
//  * Entrance_cpp_4DBF90 (a Portal's tick) then weighs the type by its FIRST entry's low byte as a room
//    type: Lair (2) always weighs 1; any other room type weighs the sum of sub_4DCE70 over the keeper's
//    rooms of that type (a room's total capacity; a Temple only with its Temple Hand; Prison and Combat
//    Pit by tiles) minus 1 for every creature of that type the keeper already has; weight 0 or less
//    means the type does not come. A type with no entries uses room type 0 (none): never.
// So a type is lured when every entry holds AND its first room works.
// The mod's one extra rule (the owner's, 2026-12-20): the Tentacle (type 55) also needs a Lair tile of the keeper's
// own that touches Water on one of its four sides (not diagonally). portal_lures.cpp adds it to the game's attraction
// check (the two calls of CPlayer::sub_4DC810 in the Portal code); `lairNextToWater` below is that test. The game also needs the type in
// the level's creature pool, the AVAILABLE_VIA_PORTAL flag, no IS_UNIQUE flag (the caller checks those),
// and room in the Portals (the tooltip's own "Creatures attracted: a / b").
//

#ifndef FLAME_PORTAL_LURES_TEXT_H
#define FLAME_PORTAL_LURES_TEXT_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace portal_lures_text {

    enum : uint8_t { KIND_NONE = 0, KIND_ROOM = 1, KIND_GOLD = 2, KIND_MANA = 3, KIND_CREATURES = 4,
                     KIND_LAIR_WATER = 0x80 /* the mod's rule, never in data */ };
    constexpr uint8_t ROOM_LAIR = 2;
    constexpr uint8_t TYPE_TENTACLE = 55;   // Creatures.kwd and every installed Globals (checked 2026-12-20)

    // ------------------------------------------------------------------ the Tentacle's water rule
    // One map tile as the rule sees it: in the map or not, its terrain (MyMapElement +0xA), the type and owner of its
    // room (MyMapElement +2 -> CRoom +0x18, +0x1D; 0 when it has none).
    struct TileView { bool valid; uint8_t terrain; uint8_t roomType; uint16_t owner; };
    // True when (x, y) is a Lair tile of `owner` with Water (terrain `water`) right, left, below or above it.
    // `tileAt(x, y)` must say valid = false outside the map (x or y < 0, or past the edge): no wrapping to the next row.
    template<class TileAt> bool lairTileTouchesWater(int x, int y, uint16_t owner, uint8_t water, TileAt tileAt) {
        TileView t = tileAt(x, y);
        if (!t.valid || t.roomType != ROOM_LAIR || t.owner != owner) return false;
        static const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
        for (int d = 0; d < 4; ++d) {
            TileView n = tileAt(x + dx[d], y + dy[d]);
            if (n.valid && n.terrain == water) return true;
        }
        return false;
    }
    // Any of `tiles` (x, y pairs: the tiles of the keeper's Lairs; others are ignored) touching Water.
    template<class Tiles, class TileAt> bool lairNextToWater(const Tiles &tiles, uint16_t owner, uint8_t water, TileAt tileAt) {
        for (const auto &xy : tiles) if (lairTileTouchesWater(xy.first, xy.second, owner, water, tileAt)) return true;
        return false;
    }
    constexpr int MAX_ENTRIES = 8;          // the record holds 2; the count is a byte, so stay safe

    struct Entry { uint16_t value; uint8_t kind; };     // MyCreatureDataObj +0x5DA + 3 * i

    // What the rules read from the keeper (CPlayer): filled once per tooltip from the room list.
    struct Keeper {
        int32_t tiles[256];     // room type -> tiles of all the keeper's rooms of that type (CRoom +0xA7 summed)
        int32_t lure[256];      // room type -> sum of sub_4DCE70 over those rooms
        int32_t owned[256];     // creature type -> the keeper's creatures of that type (CPlayer +6 list)
        int32_t gold;           // CPlayer +0x7E
        int32_t mana;           // CPlayer +0x82
        bool lairByWater;       // one of the keeper's Lair tiles touches Water (lairNextToWater)
        int32_t portalCreatures, portalLimit;   // creatures that count towards the Portals' limit, and the limit
    };

    struct Need {               // one thing that is shown as missing
        uint8_t kind;           // KIND_ROOM, KIND_GOLD, KIND_MANA, KIND_LAIR_WATER
        uint8_t room;
        int32_t have, need;     // KIND_ROOM with need 0: the type's lure room (see `lureState`)
        uint8_t lureState;      // LURE_NONE (no such room), LURE_IDLE (rooms weigh 0), LURE_FULL (as many of the type as it lures)
    };
    enum : uint8_t { LURE_NONE = 0, LURE_IDLE = 1, LURE_FULL = 2 };

    struct Result {
        uint8_t type = 0;
        bool entriesHold = false;   // == CPlayer::sub_4DC810 (the data's entries)
        bool waterOk = true;        // the Tentacle's water rule (true for every other type)
        bool lureRoomWorks = false;
        uint8_t lureRoom = 0;
        int32_t owned = 0;          // the keeper's creatures of this type
        int32_t roomFor = -1;       // how many more the lure room has weight for; -1: no limit (the Lair)
        int needCount = 0;
        Need needs[MAX_ENTRIES + 2];
        bool attracted() const { return entriesHold && waterOk; }      // the patched game's attraction check
        bool lured() const { return attracted() && lureRoomWorks; }
    };

    inline Result evaluate(uint8_t type, const Entry *entries, int count, const Keeper &k) {
        Result r;
        r.type = type;
        if (count < 0) count = 0;
        if (count > MAX_ENTRIES) count = MAX_ENTRIES;
        r.entriesHold = true;
        if (type == TYPE_TENTACLE && !k.lairByWater) {
            r.waterOk = false;
            r.needs[r.needCount++] = {KIND_LAIR_WATER, ROOM_LAIR, 0, 0, LURE_NONE};
        }
        bool lureRoomListed = false;
        for (int i = 0; i < count; ++i) {
            const Entry &e = entries[i];
            switch (e.kind) {
                case KIND_ROOM: {
                    uint8_t room = (uint8_t) (e.value & 0xFF);
                    uint32_t need = (uint32_t) (e.value >> 8);
                    int32_t have = k.tiles[room];
                    if ((uint32_t) have < need) {
                        r.entriesHold = false;
                        r.needs[r.needCount++] = {KIND_ROOM, room, have, (int32_t) need, LURE_NONE};
                        if (i == 0) lureRoomListed = true;
                    }
                } break;
                case KIND_GOLD:
                    if ((uint32_t) k.gold < (uint32_t) e.value) {
                        r.entriesHold = false;
                        r.needs[r.needCount++] = {KIND_GOLD, 0, k.gold, (int32_t) e.value, LURE_NONE};
                    }
                    break;
                case KIND_MANA:
                    if (k.mana < (int32_t) e.value) {
                        r.entriesHold = false;
                        r.needs[r.needCount++] = {KIND_MANA, 0, k.mana, (int32_t) e.value, LURE_NONE};
                    }
                    break;
                default:    // 0, 4 (always holds in 1.70) and unknown kinds
                    break;
            }
        }
        // the Portal's weight: the first entry's low byte as a room type (the static zero entry when there is none)
        r.lureRoom = count > 0 ? (uint8_t) (entries[0].value & 0xFF) : 0;
        r.lureRoomWorks = r.lureRoom == ROOM_LAIR || k.lure[r.lureRoom] - k.owned[type] > 0;
        r.owned = k.owned[type];
        if (r.lureRoom != ROOM_LAIR) r.roomFor = r.lureRoomWorks ? k.lure[r.lureRoom] - r.owned : 0;
        if (!r.lureRoomWorks && !lureRoomListed && r.lureRoom != 0) {
            uint8_t state = k.tiles[r.lureRoom] <= 0 ? LURE_NONE : k.lure[r.lureRoom] <= 0 ? LURE_IDLE : LURE_FULL;
            r.needs[r.needCount++] = {KIND_ROOM, r.lureRoom, k.tiles[r.lureRoom], 0, state};
        }
        return r;
    }

    // Names come from the game's string table; the caller passes them in (nullptr or "" = unknown).
    struct Names {
        const wchar_t *creature[256];
        const wchar_t *room[256];
    };

    inline std::wstring needText(const Need &n, const Names &names) {
        std::wstring s;
        if (n.kind == KIND_LAIR_WATER) {
            const wchar_t *rn = names.room[ROOM_LAIR];
            return std::wstring((rn && *rn) ? rn : L"Lair") + L" touching water";
        }
        if (n.kind == KIND_GOLD) s = L"Gold";
        else if (n.kind == KIND_MANA) s = L"Mana";
        else {
            const wchar_t *rn = names.room[n.room];
            std::wstring room = (rn && *rn) ? rn : (L"Room " + std::to_wstring(n.room));
            if (n.need == 0) return n.lureState == LURE_FULL ? L"bigger " + room : n.lureState == LURE_IDLE ? L"working " + room : room;
            s = room;
        }
        return s + L" " + std::to_wstring(n.have) + L"/" + std::to_wstring(n.need);
    }

    inline std::wstring creatureName(uint8_t type, const Names &names) {
        const wchar_t *cn = names.creature[type];
        return (cn && *cn) ? std::wstring(cn) : (L"Creature " + std::to_wstring(type));
    }

    // The sentences added after the Portal's own tooltip text, in its style (sentences split by two spaces).
    // `room` = characters left in the game's buffer, NUL not counted. Whole names and whole "Not yet" items
    // only; what does not fit ends in "...".
    inline std::wstring tooltipSuffix(const Result *results, int n, const Names &names, size_t room) {
        if (n <= 0) {
            std::wstring s = L"  No creatures can answer a Portal here.";
            return s.size() <= room ? s : std::wstring();
        }
        std::wstring lured, missing;
        int luredCount = 0, missingCount = 0;
        for (int i = 0; i < n; ++i) (results[i].lured() ? luredCount : missingCount)++;

        std::wstring out = L"  Your rooms lure: ";
        const std::wstring more = L"...";
        const std::wstring notYet = L".  Not yet: ";
        if (out.size() + more.size() + 1 > room) return std::wstring();
        if (luredCount == 0) out += L"nothing yet";
        bool first = true, cut = false;
        for (int i = 0; i < n && !cut; ++i) {
            if (!results[i].lured()) continue;
            std::wstring item = (first ? L"" : L", ") + creatureName(results[i].type, names);
            if (out.size() + item.size() + more.size() + 1 > room) { out += first ? more : L", " + more; cut = true; break; }
            out += item;
            first = false;
        }
        if (cut) return out.size() <= room ? out : out.substr(0, room);
        if (missingCount == 0) { out += L"."; return out; }
        if (out.size() + notYet.size() + more.size() + 1 > room) { out += L"."; return out.size() <= room ? out : std::wstring(); }
        std::wstring withMissing = out + notYet;
        first = true;
        for (int i = 0; i < n; ++i) {
            const Result &r = results[i];
            if (r.lured()) continue;
            std::wstring item = (first ? L"" : L", ") + creatureName(r.type, names);
            if (r.needCount > 0) {
                item += L" (";
                for (int j = 0; j < r.needCount; ++j) item += (j ? L", " : L"") + needText(r.needs[j], names);
                item += L")";
            }
            if (withMissing.size() + item.size() + 1 > room - more.size()) {
                withMissing += first ? more : L", " + more;
                return withMissing.size() <= room ? withMissing : out + L".";
            }
            withMissing += item;
            first = false;
        }
        withMissing += L".";
        return withMissing;
    }

    // The Portal Lures page (the book button in the tab row): one line per creature, in two groups.
    //   group 0 "Your rooms lure": "Warlock: 2 here, room for 3 more", or "Goblin: 4 here" (the Lair lures without a
    //   limit); "Nothing yet" when none is.
    //   group 1 "Not yet": "Dragon: Lair 12/25, Hatchery 0/25" for each creature that is not lured.
    // With no Portal, group 0 starts with a line saying so (the rules still apply once one is claimed).
    // With no creature able to come through a Portal on this level, group 0 holds one line saying so.
    // The same evaluate() results as the tooltip; only the wording differs.
    // The title says how full the Portals are: "Portal Lures: 8 of 15 creatures", and at the limit ", claim another Portal".
    struct PageLine { uint8_t group; std::wstring text; };
    struct Page { std::wstring title; std::vector<PageLine> lines; };
    inline std::wstring pageTitle(const Keeper &k) {
        std::wstring s = L"Portal Lures";
        if (k.portalLimit <= 0) return s;
        s += L": " + std::to_wstring(k.portalCreatures) + L" of " + std::to_wstring(k.portalLimit) + L" creatures";
        if (k.portalCreatures >= k.portalLimit) s += L", claim another Portal for more";
        return s;
    }
    inline std::wstring luredLine(const Result &r, const Names &names) {
        std::wstring s = creatureName(r.type, names) + L": " + (r.owned ? std::to_wstring(r.owned) + L" here" : std::wstring(L"none yet"));
        if (r.roomFor >= 0) s += L", room for " + std::to_wstring(r.roomFor) + (r.owned ? L" more" : L"");
        return s;
    }
    inline std::vector<PageLine> pageLines(const Result *results, int n, const Names &names, bool hasPortal) {
        std::vector<PageLine> out;
        if (!hasPortal) out.push_back({0, L"No Portal yet: claim one to call these creatures"});

        if (n <= 0) { out.push_back({0, L"No creatures can answer a Portal in this realm."}); return out; }
        int lured = 0;
        for (int i = 0; i < n; ++i) if (results[i].lured()) { out.push_back({0, luredLine(results[i], names)}); ++lured; }
        if (lured == 0) out.push_back({0, L"Nothing yet"});
        for (int i = 0; i < n; ++i) {
            const Result &r = results[i];
            if (r.lured()) continue;
            std::wstring line = creatureName(r.type, names);
            if (r.needCount > 0) {
                line += L": ";
                for (int j = 0; j < r.needCount; ++j) line += (j ? L", " : L"") + needText(r.needs[j], names);
            }
            out.push_back({1, line});
        }
        return out;
    }
}

#endif // FLAME_PORTAL_LURES_TEXT_H
