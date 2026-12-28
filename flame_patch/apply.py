"""Lay the Molynx patches over a Flame source tree (the flame-build workflow runs this).

Usage: python apply.py <flame source dir>
Copies flame_patch/src/** into <flame>/src, adds the new .cpp files to src/CMakeLists.txt and
calls each patch's init() at the end of patch::flameInit (src/patches/flame_main.cpp).
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCHES = ["molynx_creatures", "molynx_abilities", "sejanus_drag", "keeper_spells", "portal_lures", "encyclopedia", "menu_look", "map_page", "arrivals", "cutscenes", "menu_voice", "campaign_first"]   # src/patches/<name>.cpp with patch::<name>::init(),
                                                     # called in this order (molynx_creatures opens molynx.log)
EXTRA_SOURCES = ["encyclopedia_core", "menu_logo"]                # src/patches/<name>.cpp with no init()

# Flame's own recompiled GUI layout: (file under src/, anchor, lines put right after the anchor)
FLAME_EDITS = [
    ("dk2/gui/game/game_layout.cpp", "#include <dk2/button/button_types.h>\n",
     ['#include "patches/encyclopedia.h"\n']),
    ("dk2/gui/game/game_layout.cpp", "    windows.emplace_back(TopPanel_ActiveDescription_layout());\n",
     ["    windows.emplace_back(patch::encyclopedia::page_layout());\n"]),
    ("dk2/gui/game/win_esc_options.cpp", "#include \"game_layout.h\"\n",
     ['#include "patches/encyclopedia.h"\n']),
    ("dk2/gui/game/win_esc_options.cpp", "    buttons.emplace_back() = {  // Continue Game\n",
     []),   # anchor check only; the entry goes in front of it, see main()
    # Flame crash fix: when a hero party's first member cannot be spawned, hero_party_spawn_limit_fix still calls
    # finalizeSpawnParty with no members, and its spawn-effect block reads sceneObjects[0] (null) -> crash (19 Dec, L1).
    ("dk2/CWorld.cpp", "        if (v55_bool) {\n",
     ["            if (v68_leaderCreature == nullptr) return;  // Soles: the party spawned no one\n"]),
]
# The Flame launcher: a tester's "why do my settings keep resetting" (2026-12-23).
#  - "Game Display mode" wrote Screen_Width/Height but read back flame:game-res first, so with game-res set the choice was lost;
#  - the changes in a folded category were not saved;
#  - "Default" (or a lost config.toml) turned the mod off: the default list of resource folders did not name it;
#  - config.toml was emptied before it was written (a crash there loses it), and a file that can't be written was never reported.
LAUNCHER = [
    ("patches/welcome_window/welcome_window.cpp",
     "                _opt._options[op_Screen_Height]->value.int_value = height;\n                gameRes_autoConfigureDk2Options(width, height);\n",
     "                _opt._options[op_Screen_Height]->value.int_value = height;\n"
     "                gameRes = std::to_string(width) + \"x\" + std::to_string(height);  // read first, so it has to agree\n"
     "                gameRes_autoConfigureDk2Options(width, height);\n"),
    ("patches/welcome_window/options_section.cpp",
     "        if(!root.isChanged) continue;\n        for(auto& cat : root.categories) {\n            for(auto& o : cat.options) {\n                if(o.value == o.opt->value) continue;\n",
     "        // every changed value, also those of a category that is folded away (isChanged misses them)\n"
     "        for(auto& cat : root.categories) {\n            for(auto& o : cat.options) {\n                if(o.value == o.opt->value) continue;\n"),
    ("patches/alternative_resources.cpp",
     '    "Quuz_AudioFix;LevelFixes;Quuz_UniqueBatTex"\n',
     '    "SolesCampaign;MoreCreatures;Quuz_AudioFix;LevelFixes;Quuz_UniqueBatTex"\n'),
    # A config.toml that names [registry.configuration.video] without [registry] (the testers' one did) could never be saved:
    # toml11 calls the missing headers "implicit" and refuses to write a value into them. Found 2026-12-24 in the running game.
    ("tools/flame_config.cpp",
     "bool saveGameProgress_impl(toml_value &&root) {\n",
     "void writeAllHeaders(toml_value &value) {\n"
     "    if (!value.is_table()) return;\n"
     "    if (value.as_table_fmt().fmt == toml::table_format::implicit) value.as_table_fmt().fmt = toml::table_format::multiline;\n"
     "    for (auto &e : value.as_table()) writeAllHeaders(e.second);\n"
     "}\n\n"
     "bool saveGameProgress_impl(toml_value &&root) {\n"),
    ("tools/flame_config.cpp",
     "        auto config = toml::format<toml_type_config>(root);\n",
     "        writeAllHeaders(root);\n        auto config = toml::format<toml_type_config>(root);\n"),
    ("tools/flame_config.cpp",
     "        auto config = toml::format<toml_type_config>(copy);\n",
     "        writeAllHeaders(copy);\n        auto config = toml::format<toml_type_config>(copy);\n"),
    ("tools/flame_config.cpp",
     "            std::ofstream fout;\n            fout.open(toml_config_file);\n            fout << config << \"\\n\";\n",
     "            // into a new file first, so a crash while writing can't lose the settings\n"
     "            std::string tmp = toml_config_file + \".new\";\n"
     "            bool ok;\n"
     "            {\n"
     "                std::ofstream fout;\n"
     "                fout.open(tmp);\n"
     "                fout << config << \"\\n\";\n"
     "                fout.close();\n"
     "                ok = !fout.fail();\n"
     "            }\n"
     "            if (ok) ok = MoveFileExA(tmp.c_str(), toml_config_file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;\n"
     "            if (!ok) {                              // OneDrive or a virus scanner may hold the file: write it in place\n"
     "                std::ofstream fout;\n"
     "                fout.open(toml_config_file);\n"
     "                fout << config << \"\\n\";\n"
     "                fout.close();\n"
     "                ok = !fout.fail();\n"
     "                DeleteFileA(tmp.c_str());\n"
     "            }\n"
     "            static bool told = false;\n"
     "            if (!ok && !told) {\n"
     "                told = true;\n"
     "                MessageBoxA(NULL, \"Flame can't save its settings: flame\\\\config.toml can't be written.\\n\\n\"\n"
     "                            \"Move the game folder out of Program Files, for example to your Desktop.\", \"DungeonKeeper 2 Flame\", MB_OK | MB_ICONWARNING);\n"
     "            }\n"),
]
# Testers' reports of 2026-12-23/24.
#  - "a quarter of the screen is black" (Coolkid): Flame always asks for a 32-bit depth buffer, and took a 24-bit depth buffer when it got no 32-bit one.
#    Nvidia's driver makes that 3 bytes a pixel and clears it as if it had 4, so only 3/4 of the width is ever cleared and nothing
#    3D shows in the rest. (Same finding in Wine's ddraw tests.) Now such a buffer is refused and the 16-bit one is used.
#  - "doesn't want to load anymore" (Impboy): the game closed when the renderer had no mode of the size asked for. Picking
#    1024x768 in the launcher turns the GOG renderer on, and that one didn't know the sizes of menu-res and game-res.
SCREEN = [
    ("dk2/MyWindow.cpp",
     """               && !this->createZBufferSurf(0x20u)
               && !this->createZBufferSurf(0x18u)) {
        this->createZBufferSurf(0x10u);
    }
""",
     """               && !this->createZBufferSurf(0x20u)
               && !this->createZBufferSurf(0x18u)
               && !this->createZBufferSurf(0x10u)) {
        patch::molynx_creatures::log("screen: no depth buffer for %ux%u", dwWidth, dwHeight);
    }
"""),
    ("dk2/MyWindow.cpp",
     """    if ( lpdd->CreateSurface(&desc, &this->zbufferSurf, NULL) >= 0 ) {
""",
     """    if ( lpdd->CreateSurface(&desc, &this->zbufferSurf, NULL) >= 0 ) {
        if (!*o_gog_enabled) {  // the GOG renderer makes its own, always 32 bits wide
            DDSURFACEDESC got;
            memset(&got, 0, sizeof(got));
            got.dwSize = sizeof(DDSURFACEDESC);
            bool known = (*p_f275_zbufferSurf)->GetSurfaceDesc(&got) >= 0;
            bool refuse = dwMipMapCount == 24 && (!known || got.lPitch < dwWidth * 4);  // 3 bytes a pixel: 3/4 of the screen
            patch::molynx_creatures::log("screen: %dx%d, depth buffer %u bit, row %d%s", dwWidth, dwHeight,
                                         (unsigned) dwMipMapCount, known ? (int) got.lPitch : -1, refuse ? ", refused" : "");
            if (refuse) {
                (*p_f275_zbufferSurf)->Release();
                *p_f275_zbufferSurf = NULL;
                return 0;
            }
        }
"""),
    ("dk2/MyWindow.cpp",
     """#include "patches/micro_patches.h"
""",
     """#include "patches/micro_patches.h"
#include "patches/molynx_creatures.h"
#include <tools/flame_config.h>

extern flame_config::define_flame_option<bool> o_gog_enabled;
"""),
    ("dk2/MyWindow.cpp",
     """        case 1600: w = 1280; h = 1024; return true;
        }
        return false;
""",
     """        case 1600: w = 1280; h = 1024; return true;
        }
        if (w > 1024) { w = 1024; h = 768; return true; }  // 1920x1080 and the like: not the end of the game
        if (w > 640) { w = 640; h = 480; return true; }
        return false;
"""),
    ("dk2/MyWindow.cpp",
     "        winCreated = !this->prepareScreenEx(\n",
     "        winCreated = this->prepareScreenEx(\n"),
    ("dk2/components/CFrontEndComponent.cpp",
     """    if (!MyWindow_instance.prepareScreenEx(
               screenWidth, screenHeight,
               MyResources_instance.video_settings.display_bitnes,
               MyResources_instance.video_settings.isWindowed,
               this->isUseFe3d != 1,
               this->isUseFe3d == 1
               )) return 0;
""",
     """    while (!MyWindow_instance.prepareScreenEx(
               screenWidth, screenHeight,
               MyResources_instance.video_settings.display_bitnes,
               MyResources_instance.video_settings.isWindowed,
               this->isUseFe3d != 1,
               this->isUseFe3d == 1
               )) {  // menu-res isn't there on this screen: a smaller menu, not the end of the game
        if (screenWidth > 1024) { screenWidth = 1024; screenHeight = 768; }
        else if (screenWidth > 640) { screenWidth = 640; screenHeight = 480; }
        else return 0;
    }
"""),
    ("gog_patch_dll/fake/FakeDirectDraw1.cpp",
     """    HKEY phkResult;
    LSTATUS iResult;
    iResult = RegOpenKeyExA(
""",
     """    // the sizes set in flame/config.toml: this renderer scales its picture to the screen, so any size will do
    for (const std::string &res : {*o_menuRes, *o_gameRes}) {
        unsigned resWidth = 0, resHeight = 0;
        if (sscanf(res.c_str(), "%ux%u", &resWidth, &resHeight) != 2 || !resWidth || !resHeight) continue;
        desc.dwWidth = resWidth;
        desc.dwHeight = resHeight;
        cb(&desc, a4);
    }
    HKEY phkResult;
    LSTATUS iResult;
    iResult = RegOpenKeyExA(
"""),
    ("gog_patch_dll/fake/FakeDirectDraw1.cpp",
     """#include <fake/FakeZBuffer.h>
""",
     """#include <fake/FakeZBuffer.h>
#include <cstdio>
#include <string>
#include <tools/flame_config.h>

extern flame_config::define_flame_option<std::string> o_menuRes;
extern flame_config::define_flame_option<std::string> o_gameRes;
"""),
]
# The Skirmish and multiplayer lobby: new creatures a map doesn't mention get its usual number (molynx_creatures.cpp, 3.)
LOBBY = [
    ("dk2/button/button_functions.cpp",
     "    this->loadVariable_data(filePath, Level_data);\n",
     "    patch::molynx_creatures::lobby_begin(this);\n"
     "    this->loadVariable_data(filePath, Level_data);\n"
     "    patch::molynx_creatures::lobby_end(this);\n"),
    ("dk2/button/button_functions.cpp",
     '#include "dk2_functions.h"\n',
     '#include "dk2_functions.h"\n#include "patches/molynx_creatures.h"\n'),
]
BRIEFING = "dk2/gui/main/single_player/win_mission_briefing.cpp"
# (file under src/, text, its replacement), each found exactly once
FLAME_REPLACE = [
    ("dk2/gui/main/win_main.cpp", '#include "main_layout.h"\n', '#include "main_layout.h"\n#include "patches/menu_logo.h"\n'),
    ("dk2/gui/main/win_main.cpp", "NULL, dk2::CButton_render_5367D0, NULL,", "NULL, (void *) patch::menu_logo::render, NULL,"),
    # the campaign entry at the top of the main menu, and the question for new players (campaign_first.h)
    ("main.cpp", "            cur = next;\n        }\n", "            cur = next;\n        }\n        patch::menu_voice::finish();   // Soles: the line for Quit ends before the game closes\n"),
    ("main.cpp", "#include \"dk2_globals.h\"\n", "#include \"dk2_globals.h\"\n#include \"patches/menu_voice.h\"\n"),
    ("dk2/gui/main_gui.cpp", "this->cgui_manager.createElements(main_layout(), ", "this->cgui_manager.createElements(patch::campaign_first::layout(main_layout()), "),
    ("dk2/gui/main_gui.cpp", "#include <patches/gui/main/single_player/win_custom_campaign.h>\n", "#include <patches/gui/main/single_player/win_custom_campaign.h>\n#include <patches/campaign_first.h>\n"),
    # the small glowing entries ("Kick Player", "Change map", "High", ...): their font at the menu's size
    ("dk2/gui/button_render.cpp", "#include <patches/micro_patches.h>\n", "#include <patches/micro_patches.h>\n#include <patches/map_page.h>\n"),
    ("dk2/gui/button_render.cpp", "    switch (a4_fontTy) {\n", "    switch (patch::map_page::entry_font(this, a2_wndId, a4_fontTy)) {\n"),
    ("dk2/gui/button_render.cpp", "    switch (a5_font) {\n", "    switch (patch::map_page::entry_font(this, a2_bufElementsCount, a5_font)) {\n"),
    # Map Select pages (Skirmish, Multiplayer): the same renderers, scaled to the screen (map_page.h)
] + [r for page, rows, card in (("single_player/win_skirmish_map_select", "5410C0", "540600"), ("multiplayer/win_map_select", "540BC0", "540220"))
     for f in [f"dk2/gui/main/{page}.cpp"] for kind in ["skirmish" if rows == "5410C0" else "multi"] for r in [
    (f, '#include "../main_layout.h"\n', '#include "../main_layout.h"\n#include "patches/map_page.h"\n'),
    (f, "NULL, dk2::CButton_render_541940,", "NULL, (void *) patch::map_page::table,"),
    (f, "NULL, dk2::CButton_render_537C30,", "NULL, (void *) patch::map_page::picture,"),
    (f, f"NULL, dk2::CButton_render_{card},", f"NULL, (void *) patch::map_page::card_{kind},"),
    (f, "dk2::CListBox_sub_530440, dk2::CButton_render_" + rows + ",", f"(void *) patch::map_page::pick, (void *) patch::map_page::rows_{kind},"),
    (f, "NULL, dk2::CButton_render_5322F0, 0x00000000, 1544,", "NULL, (void *) patch::map_page::header, 0x00000000, 1544,"),
    (f, "NULL, dk2::CButton_render_5322F0, 0x00000000, 194,", "NULL, (void *) patch::map_page::header, 0x00000000, 194,"),
    (f, "NULL, dk2::CButton_render_5322F0, 0x00000000, 1545,", "NULL, (void *) patch::map_page::header, 0x00000000, 1545,"),
]] + [(BRIEFING, a, b) for a, b in [
    ('#include "../main_layout.h"\n', '#include "../main_layout.h"\n#include "patches/map_page.h"\n'),
    ("764, 576, 1720, 296, 0, 0, 0, 0, 0, NULL, dk2::CButton_render_53A280,", "764, 576, 1720, 296, 0, 0, 0, 0, 0, NULL, (void *) patch::map_page::briefing_main,"),
    ("764, 1104, 1720, 480, 0, 0, 0, 0, 0, NULL, dk2::CButton_render_53A280,", "764, 1104, 1720, 480, 0, 0, 0, 0, 0, NULL, (void *) patch::map_page::briefing_sub,"),
    ("764, 436, 1720, 128, 0, 0, 0, 0, 0, NULL, dk2::CButton_render_532350,", "892, 436, 1592, 128, 0, 0, 0, 0, 0, NULL, (void *) patch::map_page::briefing_heading,"),
    ("764, 964, 1720, 128, 0, 0, 0, 0, 0, NULL, dk2::CButton_render_532350,", "892, 1040, 1592, 128, 0, 0, 0, 0, 0, NULL, (void *) patch::map_page::briefing_heading,"),
]]
ESC_ENTRY = "    buttons.emplace_back() = patch::encyclopedia::esc_menu_button();  // Soles: Encyclopedia of Sacrifices\n"


def insert_after(text: str, anchor: str, lines: list[str], path: Path) -> str:
    """Put the lines not yet in `text` right after `anchor`, in list order."""
    if anchor not in text:
        sys.exit(f"apply.py: {path} has no {anchor!r}; is this Flame f6e2a3d?")
    new = "".join(line for line in lines if line not in text)
    return text.replace(anchor, anchor + new, 1)


def main(flame: Path) -> None:
    src = flame / "src"
    for f in (HERE / "src").rglob("*"):
        if f.is_file():
            out = src / f.relative_to(HERE / "src")
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
            print("copied", out.relative_to(flame))
    cmake = src / "CMakeLists.txt"
    text = cmake.read_text()
    text = insert_after(text, "        patches/alternative_resources.cpp\n",
                        [f"        patches/{name}.cpp\n" for name in PATCHES + EXTRA_SOURCES], cmake)
    cmake.write_text(text)
    main_cpp = src / "patches" / "flame_main.cpp"
    text = main_cpp.read_text()
    text = insert_after(text, '#include "alternative_resources.h"\n',
                        [f'#include "patches/{name}.h"\n' for name in PATCHES], main_cpp)
    text = insert_after(text, "    patch::screen_resolution::init();\n",
                        [f"    patch::{name}::init();\n" for name in PATCHES], main_cpp)
    main_cpp.write_text(text)
    for rel, anchor, lines in FLAME_EDITS:
        path = src / rel
        text = insert_after(path.read_text(), anchor, lines, path)
        if rel.endswith("win_esc_options.cpp") and ESC_ENTRY not in text and anchor.endswith("// Continue Game\n"):
            text = text.replace(anchor, ESC_ENTRY + anchor, 1)
        path.write_text(text)
    for rel, old, new in FLAME_REPLACE + LAUNCHER + SCREEN + LOBBY:
        path = src / rel
        text = path.read_text()
        if new in text:
            continue
        if text.count(old) != 1:
            sys.exit(f"apply.py: {path} has {text.count(old)} x {old!r}; is this Flame f6e2a3d?")
        path.write_text(text.replace(old, new))
    print("applied:", ", ".join(PATCHES))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
