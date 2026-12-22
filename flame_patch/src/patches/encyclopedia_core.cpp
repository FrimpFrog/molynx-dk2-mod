//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Sacrifice Encyclopedia, game-independent part (see encyclopedia_core.h).
//

#include "encyclopedia_core.h"
#include <cstdio>
#include <cstring>

namespace soles_ency {
namespace {
#include "encyclopedia_names.inc"

    template<size_t N> const char *lookup(const char *const (&names)[N], int id, const char *kind, char *buf) {
        if (id >= 0 && (size_t) id < N && names[id]) return names[id];
        std::snprintf(buf, 32, "%s %d", kind, id);   // data newer than the table: still readable
        return buf;
    }
    char g_unknown[3][32];

    void append(char *dst, const char *src) {
        size_t n = std::strlen(dst);
        if (n + 1 >= (size_t) TEXT_MAX) return;
        std::strncat(dst, src, TEXT_MAX - 1 - n);
    }

    const char *ingredient(const Item &it, char *buf) {
        switch (it.type) {
            case ING_CREATURE: return creatureName(it.typeId);
            case ING_KEEPER_SPELL: std::snprintf(buf, 32, "%s spell", keeperSpellName(it.typeId)); return buf;
            default: std::snprintf(buf, 32, "Item %d:%d", (int) it.type, (int) it.typeId); return buf;
        }
    }

    bool validRecord(const Sacrifice &s) {
        if (s.numberOfItems < 1 || s.numberOfItems > 3) return false;
        for (int i = 0; i < s.numberOfItems; i++) if (s.items[i].type == 0) return false;
        return s.rewardType >= RW_CREATURE && s.rewardType <= RW_MANA;
    }
}

    const char *creatureName(int id) { return lookup(kCreatureNames, id, "Creature", g_unknown[0]); }
    const char *keeperSpellName(int id) { return lookup(kKeeperSpellNames, id, "Spell", g_unknown[1]); }
    const char *objectName(int id) { return lookup(kObjectNames, id, "Object", g_unknown[2]); }
    bool isSpecialObject(int id) {
        for (unsigned char s : kSpecialObjects) if (s == id) return true;
        return false;
    }

    const char *groupTitle(int group) {
        switch (group) {
            case G_MOD: return "New Creatures";
            case G_CREATURES: return "Creatures";
            case G_CRATES: return "Imp Offerings: Trap and Door Crates";
            case G_SECRET: return "Secret Offerings";
        }
        return "";
    }

    int build(const Sacrifice *table, int count, Entry *out, int max) {
        if (!table || count <= 0 || !out) return 0;
        if (count > MAX_SACRIFICES) count = MAX_SACRIFICES;
        int n = 0;
        for (int g = 0; g < G_COUNT; g++) {
            for (int i = 0; i < count && n < max; i++) {
                const Sacrifice &s = table[i];
                if (!validRecord(s)) continue;
                bool modItem = false;
                for (int k = 0; k < s.numberOfItems; k++)
                    if (s.items[k].type == ING_CREATURE && s.items[k].typeId > VANILLA_CREATURES) modItem = true;
                int group;
                if (s.rewardType == RW_CREATURE)
                    group = ((s.rewardValue & 0xFFFF) > VANILLA_CREATURES || modItem) ? G_MOD : G_CREATURES;
                else if (s.rewardType == RW_OBJECT && !isSpecialObject(s.rewardValue & 0xFF))
                    group = G_CRATES;
                else
                    group = G_SECRET;                      // the "Special [ ... ]" rewards, gold and mana
                if (group != g) continue;
                Entry &e = out[n++];
                e.group = group;
                e.text[0] = 0;
                char buf[32];
                for (int k = 0; k < s.numberOfItems; k++) {
                    if (k) append(e.text, " + ");
                    append(e.text, ingredient(s.items[k], buf));
                }
                append(e.text, "  =  ");
                switch (s.rewardType) {
                    case RW_CREATURE: append(e.text, creatureName(s.rewardValue & 0xFFFF)); break;
                    case RW_OBJECT: append(e.text, objectName(s.rewardValue & 0xFF)); break;
                    case RW_GOLD: std::snprintf(buf, sizeof(buf), "%d Gold", (int) s.rewardValue); append(e.text, buf); break;
                    case RW_MANA: std::snprintf(buf, sizeof(buf), "%d Mana", (int) s.rewardValue); append(e.text, buf); break;
                }
            }
        }
        return n;
    }

    int layout(const Entry *entries, int n, Row *rows, int maxRows, int rowsPerColumn, int *pages, int columns, bool splitTwoGroups) {
        int r = 0;
        int first = 0;
        while (first < n && entries[first].group == 0) first++;
        bool split = splitTwoGroups && columns == 2 && first > 0 && first < n && first + 2 <= rowsPerColumn && n - first + 2 <= rowsPerColumn;
        auto push = [&](int entry, int group) { if (r < maxRows) rows[r++] = {entry, group}; };
        for (int i = 0; i < n; i++) {
            if (i == 0 || entries[i].group != entries[i - 1].group) {
                if (split && i == first) while (r < rowsPerColumn) push(-1, -1);   // side by side
                else if (i && r % rowsPerColumn != 0) push(-1, -1);                     // gap between groups
                while (r % rowsPerColumn > rowsPerColumn - 3) push(-1, -1);        // title, its 2nd row and an entry share a column
                push(-1, entries[i].group);
                push(-1, -1);                                                      // titles use a bigger font: two rows
            }
            push(i, entries[i].group);
        }
        if (pages) {
            int perPage = (columns == 1 ? 1 : 2) * rowsPerColumn;
            *pages = r ? (r + perPage - 1) / perPage : 1;
        }
        return r;
    }
}
