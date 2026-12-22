//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Sacrifice Encyclopedia, game-independent part: turns the world's sacrifice table into the lines the
// Encyclopedia shows (every recipe, always shown in full).
// No Windows or Flame headers, so the same file builds into Flame.dll and into the Linux unit test.
//

#ifndef SOLES_ENCYCLOPEDIA_CORE_H
#define SOLES_ENCYCLOPEDIA_CORE_H

#include <cstdint>

namespace soles_ency {

#pragma pack(push, 1)
    // DKII.EXE 1.70 MyWorldSacrifice (34 bytes), CWorld+0x2E70, 128 of them, count (u8) at CWorld+0x731B.
    // Filled by the GlobalVariables loader (0x0051DB40.. -> CWorld::addSacrifice 0x0050F7E0) straight from the
    // 12-byte kwd record: type1,id1,type2,id2,type3,id3 (type 0 = no item), reward type, speech, u32 value.
    struct Item { int32_t type; uint8_t typeId; uint8_t level; };
    struct Sacrifice {
        Item items[3];
        int32_t numberOfItems;
        int32_t rewardType;   // 1 creature, 2 object, 3 gold, 4 mana (CRoom 0x004F1780 switch)
        int32_t rewardValue;  // creature / object id, or the amount
        int32_t speech;       // the Mentor line (not shown)
    };
#pragma pack(pop)
    static_assert(sizeof(Item) == 6, "MyWorldSacrificeItem is 6 bytes");
    static_assert(sizeof(Sacrifice) == 34, "MyWorldSacrifice is 34 bytes");

    enum : int32_t { ING_CREATURE = 1, ING_KEEPER_SPELL = 3 };
    enum : int32_t { RW_CREATURE = 1, RW_OBJECT = 2, RW_GOLD = 3, RW_MANA = 4 };
    enum Group : int { G_MOD = 0, G_CREATURES = 1, G_CRATES = 2, G_SECRET = 3, G_COUNT = 4 };
    constexpr int MAX_SACRIFICES = 128;
    constexpr int TEXT_MAX = 96;
    constexpr int VANILLA_CREATURES = 46;   // creature ids above this are the mod's

    struct Entry {
        int group;
        char text[TEXT_MAX];   // "Bile Demon + Troll + Tremor  =  Molynx"
    };

    const char *groupTitle(int group);

    // Builds the entries for `count` sacrifices, grouped (G_MOD, G_CREATURES, G_CRATES, G_SECRET) and in
    // table order inside a group. Returns how many were written (<= max). Bad records are skipped.
    int build(const Sacrifice *table, int count, Entry *out, int max);

    // Page layout: `rowsPerColumn` x `columns` (1 or 2) per page; a group starts with a title (two rows: the title is
    // printed in a bigger font), groups are separated by one empty row; a title is always followed by an entry
    // in the same column.
    struct Row { int entry; int group; };       // entry -1: group title (group) or empty row (group -1)
    constexpr int MAX_ROWS = MAX_SACRIFICES + 8 * G_COUNT;
    int layout(const Entry *entries, int n, Row *rows, int maxRows, int rowsPerColumn, int *pages, int columns = 2,
               bool splitTwoGroups = false);   // group 1 starts the second column, when each group fits one column

    // name lookups (from encyclopedia_names.inc); never null
    const char *creatureName(int id);
    const char *keeperSpellName(int id);
    const char *objectName(int id);
    bool isSpecialObject(int id);
}

#endif // SOLES_ENCYCLOPEDIA_CORE_H
