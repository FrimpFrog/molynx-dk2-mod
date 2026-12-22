//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0. See menu_logo.h.
//

#include <dk2/button/CButton.h>
#include <dk2/components/CFrontEndComponent.h>
#include <dk2_functions.h>
#include <dk2_globals.h>
#include "patches/menu_logo.h"

int __cdecl patch::menu_logo::render(dk2::CButton *btn, dk2::CFrontEndComponent *front) {
    dk2::AABB tmp, box = *btn->getScreenAABB(&tmp);
    dk2::AABB s = *front->cgui_manager.scaleAabb_2560_1920(&tmp, &box);
    int x = s.minX + (s.maxX - s.minX - (int) front->Logo_surf.size.w) / 2;
    int free = s.maxY - s.minY - (int) front->Logo_surf.size.h;
    int y = s.minY + (free > 0 ? free / 2 : 0);         // small screens: from the top, as before
    int status = 0;
    dk2::MySurface_static_copy(&status, &front->surf65_btnRenderOut, x > 0 ? x : 0, y, &front->Logo_surf, NULL, 0);
    return 1;
}
