//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Which creature-table index sits in each of the Portal's 46 slots (no game headers: unit-tested on Linux).
//
// The Portal's draw (Entrance_cpp_4DBF90) is a weighted pick over the SLOTS, not over the types: a type in two slots has
// two tickets. In the game's own table every keeper creature except the Maiden has two, because its hidden "Unique ..."
// entry (types 32..44) answers CWorld +0xB8 with the ordinary type. The per-type timers (cooldown after an arrival) are
// also counted down once per slot. A new type with one slot therefore came through about 0.6-0.75 times as often as a
// vanilla one with the same rooms. So a new type that a Portal can bring gets a second slot too, in place of a type that
// no entrance ever brings; vanilla types keep exactly the slots they had.
//

#ifndef SOLES_PORTAL_SLOTS_H
#define SOLES_PORTAL_SLOTS_H

#include <cstdint>
#include <vector>

namespace soles_slots {
    // typeAt(index) -> type; never(type) -> no entrance ever brings it. Empty when the table fits the game's own slots.
    template<class TypeAt, class Never>
    std::vector<uint32_t> build(uint32_t count, uint32_t gameSlots, TypeAt typeAt, Never never) {
        std::vector<uint32_t> slots;
        if (count <= gameSlots) return slots;
        uint32_t extra = count - gameSlots;
        std::vector<bool> dropped(gameSlots, false);
        for (uint32_t i = gameSlots; i-- > 0 && extra > 0;)     // highest indexes first
            if (never(typeAt(i))) { dropped[i] = true; --extra; }
        for (uint32_t i = 0; i < gameSlots; ++i) if (!dropped[i]) slots.push_back(i);
        for (uint32_t i = gameSlots; i < count && slots.size() < gameSlots; ++i) slots.push_back(i);
        // the second ticket: from the end, slots of types no entrance brings
        size_t victim = slots.size();
        for (uint32_t i = gameSlots; i < count; ++i) {
            if (never(typeAt(i))) continue;
            size_t have = 0;
            for (uint32_t s : slots) have += typeAt(s) == typeAt(i);
            if (have != 1) continue;                            // not in the list at all, or twice already
            while (victim > 0 && !never(typeAt(slots[victim - 1]))) --victim;
            if (victim == 0) break;
            slots[--victim] = i;
        }
        return slots;
    }
}

#endif // SOLES_PORTAL_SLOTS_H
