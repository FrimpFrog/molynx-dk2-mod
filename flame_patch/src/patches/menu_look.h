//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// The main menu's look: warmer light, glow and rolling red fog in the 3D room (see menu_grade.h).
//

#ifndef FLAME_MENU_LOOK_H
#define FLAME_MENU_LOOK_H

namespace patch::menu_look {
    void init();
    void main_menu_drawn();     // called by the logo, which only the main menu's first page draws
}

#endif // FLAME_MENU_LOOK_H
