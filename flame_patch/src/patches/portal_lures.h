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
    // the Portal Lures page (book button in the tab row): lines for the keeper at this machine, from the same
    // rules as the Portal tooltip; empty when there is no world
    std::vector<portal_lures_text::PageLine> pageForLocalKeeper();
}

#endif // FLAME_PORTAL_LURES_H
