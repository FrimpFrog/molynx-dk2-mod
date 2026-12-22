//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// The main menu's title logo in the middle of its box, above "Single Player Game".
//

#ifndef FLAME_MENU_LOGO_H
#define FLAME_MENU_LOGO_H

namespace dk2 {
    struct CButton;
    struct CFrontEndComponent;
}

namespace patch::menu_logo {
    // In place of CButton_render_5367D0 (win_main.cpp, laid in by apply.py). The game draws the logo at the top-left
    // corner of its box (x628, 1304 wide of 2560) at its own pixel size, so it only looks centred at 640 x 480.
    int __cdecl render(dk2::CButton *btn, dk2::CFrontEndComponent *front);
}

#endif // FLAME_MENU_LOGO_H
