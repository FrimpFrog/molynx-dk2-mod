//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Map Select and Mission Briefing pages and the menu's scroll bars at resolutions above 640x480.
//
// The game places its menu boxes on a 2560x1920 grid and scales what the mouse can hit to the screen, but it paints the
// map table, its rows, the map's picture and the scroll bar at their 640x480 size and offsets. At 1080p that means:
//   - the scroll bar's arrows are painted far from the spot that reacts to them, and its marker is not painted at all;
//   - the table, the rows and their headers do not line up;
//   - the list thinks 18 rows fit (box height / 19 px) but paints 8, so the last 10 maps could never be scrolled to.
// Here the same drawing code runs, with its pictures, offsets and font sizes scaled like the boxes are.
//
#pragma once

namespace dk2 { struct CButton; struct CFrontEndComponent; struct CListBox; }

namespace patch::map_page {
    void init();                                                                    // the scroll bar, on every page that has it
    // renderers for the two Map Select pages (Skirmish, Multiplayer)
    int __cdecl table(dk2::CButton *btn, dk2::CFrontEndComponent *front);           // for CButton_render_541940
    int __cdecl picture(dk2::CButton *btn, dk2::CFrontEndComponent *front);         // for CButton_render_537C30
    int __cdecl card_skirmish(dk2::CButton *btn, dk2::CFrontEndComponent *front);   // for CButton_render_540600
    int __cdecl card_multi(dk2::CButton *btn, dk2::CFrontEndComponent *front);      // for CButton_render_540220
    int __cdecl header(dk2::CButton *btn, dk2::CFrontEndComponent *front);          // for CButton_render_5322F0
    int __cdecl rows_skirmish(dk2::CButton *btn, dk2::CFrontEndComponent *front);   // for CButton_render_5410C0
    int __cdecl rows_multi(dk2::CButton *btn, dk2::CFrontEndComponent *front);      // for CButton_render_540BC0
    // Mission Briefing. The same mistake there: pictures and bars at 640x480 places, away from the texts they belong to. Its
    // pictures (Obj_Shots) may now be any size up to 1024x1024; they are fitted to 185x144 of the 640x480 page.
    int __cdecl briefing_main(dk2::CButton *btn, dk2::CFrontEndComponent *front);   // for CButton_render_53A280, param 2
    int __cdecl briefing_sub(dk2::CButton *btn, dk2::CFrontEndComponent *front);    //                            param 3
    int __cdecl briefing_heading(dk2::CButton *btn, dk2::CFrontEndComponent *front);   // for CButton_render_532350
    // The glowing entries of the lobbies, Game Settings and the option pages: their font (1..9) at the menu's size
    int entry_font(dk2::CFrontEndComponent *front, int window, int asked);
    dk2::CListBox *__cdecl pick(dk2::CListBox *list, dk2::CFrontEndComponent *front);   // for CListBox_sub_530440
}
