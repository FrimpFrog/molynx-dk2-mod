//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Sacrifice Encyclopedia: an in-game list of the Temple's sacrifice recipes (see encyclopedia.cpp).
//

#ifndef FLAME_ENCYCLOPEDIA_H
#define FLAME_ENCYCLOPEDIA_H

namespace dk2 {
    struct WindowCfg;
    struct ButtonCfg;
}

namespace patch::encyclopedia {
    constexpr int GWID_ENCYCLOPEDIA = 54;   // after the game's last window id (53, GWID_TopPanel_ActiveDescription)

    dk2::WindowCfg *page_layout();          // laid into game_layout() by apply.py; also adds the panel button
    dk2::ButtonCfg esc_menu_button();       // laid into Game_EscOptions_layout() by apply.py
    void init();                            // called from patch::flameInit
}

#endif // FLAME_ENCYCLOPEDIA_H
