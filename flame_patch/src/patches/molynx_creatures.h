//
// Molynx mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Support for creature types beyond the game's 46, and diagnostics for it.
//

#ifndef FLAME_MOLYNX_CREATURES_H
#define FLAME_MOLYNX_CREATURES_H

namespace patch::molynx_creatures {
    void init();
    void log(const char *format, ...);
    void lobby_begin(void *frontEnd);   // around the lobby's reading of a map's creature numbers
    void lobby_end(void *frontEnd);
}

#endif // FLAME_MOLYNX_CREATURES_H
