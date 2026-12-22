//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// What the Mentor says about the mod's creatures (types 47 and up).
//
#pragma once

namespace patch::arrivals {
    void init();
    void portal_pass(void *world);      // called on every pass over the Portal's slots (molynx_creatures.cpp)
}
