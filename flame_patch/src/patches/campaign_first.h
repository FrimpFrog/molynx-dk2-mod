//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// The campaign first: an entry of its own at the top of the main menu ("Campaign", then "Continue Campaign"), glowing until
// Level 1 has been won, and one question, asked once, when a player with no campaign yet opens Skirmish or My Pet Dungeon.
//
#pragma once

namespace dk2 { struct WindowCfg; }

namespace patch::campaign_first {
    void init();
    dk2::WindowCfg **layout(dk2::WindowCfg **windows);       // the menu's windows with the entry and the question's page added
}
