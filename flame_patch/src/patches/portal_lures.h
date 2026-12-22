//
// Molynx mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Portal Lures: hover your Portal and its tooltip says which creatures your rooms lure now and what the
// others still need.
//

#ifndef FLAME_PORTAL_LURES_H
#define FLAME_PORTAL_LURES_H

#include <vector>
#include "patches/portal_lures_text.h"

namespace patch::portal_lures {
    void init();
    // the Portal Lures page (button in the tab row): title and lines for the keeper at this machine, from the same
    // rules as the Portal tooltip; no lines when there is no world
    portal_lures_text::Page pageForLocalKeeper();
}

#endif // FLAME_PORTAL_LURES_H
