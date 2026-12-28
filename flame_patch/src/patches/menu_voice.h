//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
//
// Voice lines on the main menu: one of Data/Sound/Menu/Open1.wav, Open2.wav, ... picked at random the first time the menu
// shows, and Data/Sound/Menu/Quit.wav when Quit is pressed. The files live in a mod's resource folder; without them, silence.
//
#ifndef FLAME_MENU_VOICE_H
#define FLAME_MENU_VOICE_H

namespace patch::menu_voice {
    void init();
    void menuShown();       // every frame of the main menu
    void quitPressed();
    void finish();          // the game is closing: lets a started Quit line end
}

#endif //FLAME_MENU_VOICE_H
