//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// How many of a new creature a Skirmish or multiplayer map gets when the map doesn't say (no game headers: unit-tested on Linux).
//
// The lobby lists every creature a Portal can bring, but takes the numbers from the map's Variables file. A map made
// without the new creatures has no number for them, which the lobby shows as 0, and 0 means "never comes". So a new
// creature the map doesn't mention gets the map's usual number: the middle one of the ordinary creatures it does allow.
// A number the map does give is kept, 0 too, and so is anything the player sets in the lobby afterwards.
//

#ifndef SOLES_LOBBY_POOL_H
#define SOLES_LOBBY_POOL_H

#include <algorithm>
#include <cstdint>
#include <vector>

namespace soles_pool {
    constexpr uint8_t FIRST_NEW_TYPE = 47;

    // rows: 5 bytes each, the number in byte 1 (as the game writes it); mentioned[i]: the map gave row i a number.
    // Returns how many rows were filled.
    inline int fill(const uint8_t *types, uint8_t *rows, uint32_t count, const std::vector<bool> &mentioned) {
        std::vector<uint8_t> usual;
        for (uint32_t i = 0; i < count; ++i)
            if (types[i] < FIRST_NEW_TYPE && rows[5 * i + 1] != 0) usual.push_back(rows[5 * i + 1]);
        if (usual.empty()) return 0;                        // a map where nothing comes through a Portal
        std::sort(usual.begin(), usual.end());
        uint8_t number = usual[usual.size() / 2];
        int filled = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (types[i] < FIRST_NEW_TYPE || (i < mentioned.size() && mentioned[i])) continue;
            rows[5 * i + 1] = number;
            ++filled;
        }
        return filled;
    }
}

#endif // SOLES_LOBBY_POOL_H
