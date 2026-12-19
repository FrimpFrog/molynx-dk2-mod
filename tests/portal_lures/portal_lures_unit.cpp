// Unit tests of portal_lures_text.h: named cases for the mod's creatures (records as in the mod's
// Creatures.kwd and map Globals files) and the tooltip text (wording, length limit, truncation).
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "patches/portal_lures_text.h"
namespace lt = portal_lures_text;

static int g_fail = 0, g_pass = 0;
#define CHECK(c) do { if (c) ++g_pass; else { ++g_fail; printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

static lt::Entry room(uint8_t r, uint8_t size) { return {(uint16_t) (r | (size << 8)), lt::KIND_ROOM}; }
enum { TREASURY = 1, LAIR = 2, HATCHERY = 4, LIBRARY = 6, TRAINING = 7, WORKSHOP = 10, TEMPLE = 13, GRAVEYARD = 14,
       CASINO = 15, PIT = 16 };

struct K : lt::Keeper {
    K() { memset((lt::Keeper *) this, 0, sizeof(lt::Keeper)); }
    K &has(int r, int tiles, int lure) { this->tiles[r] += tiles; this->lure[r] += lure; return *this; }
    K &own(int type, int n) { owned[type] += n; return *this; }
};

static lt::Names names() {
    static const wchar_t *cre[256] = {};
    static const wchar_t *rooms[256] = {};
    cre[3] = L"Bile Demon"; cre[5] = L"Warlock"; cre[7] = L"Goblin"; cre[23] = L"Dark Angel"; cre[48] = L"Necromancer";
    cre[49] = L"Orc"; cre[51] = L"Dragon"; cre[52] = L"Sejanus"; cre[53] = L"Gargoyle"; cre[54] = L"Krefft"; cre[55] = L"Tentacle";
    rooms[1] = L"Treasury"; rooms[2] = L"Lair"; rooms[4] = L"Hatchery"; rooms[6] = L"Library"; rooms[7] = L"Training Room";
    rooms[10] = L"Workshop"; rooms[13] = L"Temple"; rooms[14] = L"Graveyard"; rooms[15] = L"Casino"; rooms[16] = L"Combat Pit";
    lt::Names n; memcpy(n.creature, cre, sizeof(cre)); memcpy(n.room, rooms, sizeof(rooms)); return n;
}

static std::wstring needs(const lt::Result &r) {
    lt::Names n = names(); std::wstring s;
    for (int i = 0; i < r.needCount; ++i) s += (i ? L", " : L"") + lt::needText(r.needs[i], n);
    return s;
}

int main() {
    // Krefft (54): Casino 25 + Treasury 25; the Portal weighs him by Casino capacity
    lt::Entry krefft[] = {room(CASINO, 25), room(TREASURY, 25)};
    {
        auto r = lt::evaluate(54, krefft, 2, K().has(CASINO, 25, 4).has(TREASURY, 24, 8));
        CHECK(!r.entriesHold && !r.lured()); CHECK(needs(r) == L"Treasury 24/25");
        r = lt::evaluate(54, krefft, 2, K().has(CASINO, 25, 4).has(TREASURY, 25, 8));
        CHECK(r.entriesHold && r.lured());
        r = lt::evaluate(54, krefft, 2, K().has(CASINO, 13, 2).has(CASINO, 12, 2).has(TREASURY, 30, 8));   // two Casinos add up
        CHECK(r.lured());
        r = lt::evaluate(54, krefft, 2, K().has(CASINO, 25, 4).has(TREASURY, 25, 8).own(54, 4));        // 4 Kreffts fill 4 capacity
        CHECK(r.entriesHold && !r.lured()); CHECK(needs(r) == L"bigger Casino");
        r = lt::evaluate(54, krefft, 2, K());
        CHECK(needs(r) == L"Casino 0/25, Treasury 0/25");
    }
    // Tentacle (55): Lair 25 + Temple 25; Lair-weighted, so owning Tentacles never stops him
    lt::Entry tentacle[] = {room(LAIR, 25), room(TEMPLE, 25)};
    {
        auto r = lt::evaluate(55, tentacle, 2, K().has(LAIR, 25, 9).has(TEMPLE, 25, 0).own(55, 9));
        CHECK(r.lured());
        r = lt::evaluate(55, tentacle, 2, K().has(LAIR, 30, 9).has(TEMPLE, 9, 2));
        CHECK(!r.lured()); CHECK(needs(r) == L"Temple 9/25");
        r = lt::evaluate(55, tentacle, 2, K().has(LAIR, 24, 9).has(TEMPLE, 25, 2));
        CHECK(!r.lured()); CHECK(needs(r) == L"Lair 24/25");
    }
    // Dragon (51): Lair 25 + Hatchery 25. Sejanus (52): Training Room 25 + Combat Pit 25. Necromancer (48): Graveyard 25.
    lt::Entry dragon[] = {room(LAIR, 25), room(HATCHERY, 25)}, sejanus[] = {room(TRAINING, 25), room(PIT, 25)},
              necro[] = {room(GRAVEYARD, 25)}, gargoyle[] = {room(LAIR, 0), room(TRAINING, 9)}, orc[] = {room(WORKSHOP, 0)},
              angel[] = {room(TEMPLE, 0)}, goblin[] = {room(LAIR, 0)};
    {
        CHECK(lt::evaluate(51, dragon, 2, K().has(LAIR, 25, 1).has(HATCHERY, 25, 1)).lured());
        CHECK(needs(lt::evaluate(51, dragon, 2, K().has(LAIR, 12, 1))) == L"Lair 12/25, Hatchery 0/25");
        CHECK(lt::evaluate(52, sejanus, 2, K().has(TRAINING, 25, 3).has(PIT, 25, 0)).lured());    // weighed by the Training Room
        CHECK(needs(lt::evaluate(52, sejanus, 2, K().has(TRAINING, 25, 3).has(PIT, 24, 1))) == L"Combat Pit 24/25");
        CHECK(lt::evaluate(48, necro, 1, K().has(GRAVEYARD, 25, 5)).lured());
        CHECK(needs(lt::evaluate(48, necro, 1, K().has(GRAVEYARD, 20, 5))) == L"Graveyard 20/25");
        CHECK(lt::evaluate(53, gargoyle, 2, K().has(TRAINING, 9, 1)).lured());                  // Lair size 0: no Lair needed
        CHECK(needs(lt::evaluate(53, gargoyle, 2, K().has(TRAINING, 8, 1))) == L"Training Room 8/9");
        CHECK(needs(lt::evaluate(49, orc, 1, K())) == L"Workshop");                              // size 0: the room must exist and work
        CHECK(needs(lt::evaluate(49, orc, 1, K().has(WORKSHOP, 4, 0))) == L"working Workshop");
        CHECK(needs(lt::evaluate(23, angel, 1, K().has(TEMPLE, 9, 0))) == L"working Temple");     // no Temple Hand yet
        CHECK(lt::evaluate(7, goblin, 1, K()).lured());                                          // Goblin: Lair-weighted, always
    }
    // Sejanus with both rooms and capacity: lured
    CHECK(lt::evaluate(52, sejanus, 2, K().has(TRAINING, 25, 3).has(PIT, 25, 1)).lured());
    // a record with no entries never comes (room type 0)
    CHECK(!lt::evaluate(9, nullptr, 0, K()).lured());

    // ---- tooltip text
    lt::Names n = names();
    std::vector<lt::Result> rs = {
        lt::evaluate(7, goblin, 1, K()),
        lt::evaluate(54, krefft, 2, K().has(CASINO, 25, 4).has(TREASURY, 25, 8)),
        lt::evaluate(51, dragon, 2, K().has(LAIR, 12, 1)),
        lt::evaluate(49, orc, 1, K()),
        lt::evaluate(55, tentacle, 2, K().has(LAIR, 30, 9).has(TEMPLE, 9, 2)),
    };
    std::wstring s = lt::tooltipSuffix(rs.data(), (int) rs.size(), n, 400);
    printf("example: %ls\n", s.c_str());
    CHECK(s == L"  Your rooms lure: Goblin, Krefft.  Not yet: Dragon (Lair 12/25, Hatchery 0/25), Orc (Workshop), Tentacle (Temple 9/25).");
    std::vector<lt::Result> none = {lt::evaluate(51, dragon, 2, K())};
    CHECK(lt::tooltipSuffix(none.data(), 1, n, 400) == L"  Your rooms lure: nothing yet.  Not yet: Dragon (Lair 0/25, Hatchery 0/25).");
    std::vector<lt::Result> all = {lt::evaluate(7, goblin, 1, K())};
    CHECK(lt::tooltipSuffix(all.data(), 1, n, 400) == L"  Your rooms lure: Goblin.");
    CHECK(lt::tooltipSuffix(nullptr, 0, n, 400) == L"  No creatures can answer a Portal here.");
    // length: never past the room given, for every size, and whole items only (cut ends in "...")
    std::mt19937 rng(7);
    int lengthChecks = 0;
    for (int t = 0; t < 3000; ++t) {
        std::vector<lt::Result> many;
        int cnt = 1 + rng() % 40;
        for (int i = 0; i < cnt; ++i) {
            K k; int a = rng() % 30, b = rng() % 30; k.has(LAIR, a, rng() % 3).has(TEMPLE, b, rng() % 2).has(CASINO, rng() % 30, rng() % 3);
            lt::Entry *pick[] = {krefft, tentacle, dragon, sejanus, necro, gargoyle, orc, angel, goblin};
            int which = rng() % 9; int ne = (which >= 4) ? 1 + (which == 5) : 2;
            static const int types[] = {54, 55, 51, 52, 48, 53, 49, 23, 7};
            many.push_back(lt::evaluate((uint8_t) types[which], pick[which], ne, k));
        }
        size_t room = rng() % 520;
        std::wstring x = lt::tooltipSuffix(many.data(), (int) many.size(), n, room);
        ++lengthChecks;
        if (x.size() > room) { CHECK(x.size() <= room); break; }
        if (!x.empty() && x.find(L"...") == std::wstring::npos && x.back() != L'.') { CHECK(false); break; }
    }
    // the Portal Lures page (book button): same results, one line per creature, two groups
    {
        lt::Names n = names();
        lt::Entry dragon2[] = {room(LAIR, 25), room(HATCHERY, 25)};
        K k; k.has(LAIR, 12, 3).has(CASINO, 25, 4).has(TREASURY, 25, 8).has(3, 9, 0);
        std::vector<lt::Result> rs = {lt::evaluate(54, krefft, 2, k), lt::evaluate(51, dragon2, 2, k), lt::evaluate(55, tentacle, 2, k)};
        auto lines = lt::pageLines(rs.data(), (int) rs.size(), n, true);
        CHECK(lines.size() == 3);
        CHECK(lines[0].group == 0 && lines[0].text == L"Krefft");
        CHECK(lines[1].group == 1 && lines[1].text == L"Dragon: Lair 12/25, Hatchery 0/25");
        CHECK(lines[2].group == 1 && lines[2].text == L"Tentacle: Lair 12/25, Temple 0/25");
        // the page and the tooltip agree on who is lured
        std::wstring tip = lt::tooltipSuffix(rs.data(), (int) rs.size(), n, 500);
        CHECK(tip.find(L"lure: Krefft.") != std::wstring::npos && tip.find(L"Dragon (Lair 12/25, Hatchery 0/25)") != std::wstring::npos);
        auto none = lt::pageLines(rs.data() + 1, 2, n, false);   // no Portal, nothing lured
        CHECK(none.size() == 4 && none[0].group == 0 && none[0].text.find(L"No Portal yet") != std::wstring::npos && none[1].text == L"Nothing yet");
        auto empty = lt::pageLines(nullptr, 0, n, true);
        CHECK(empty.size() == 1 && empty[0].text.find(L"No creatures can answer") == 0);
        // groups come in order (the page layout needs it)
        bool ordered = true; for (size_t i = 1; i < lines.size(); ++i) ordered &= lines[i].group >= lines[i - 1].group;
        CHECK(ordered);
    }
    printf("%d random tooltips stayed within their room\n", lengthChecks);
    printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
