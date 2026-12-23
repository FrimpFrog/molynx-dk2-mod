"""Lay the Molynx patches over a Flame source tree (the flame-build workflow runs this).

Usage: python apply.py <flame source dir>
Copies flame_patch/src/** into <flame>/src, adds the new .cpp files to src/CMakeLists.txt and
calls each patch's init() at the end of patch::flameInit (src/patches/flame_main.cpp).
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCHES = ["molynx_creatures", "molynx_abilities", "sejanus_drag", "keeper_spells", "portal_lures", "encyclopedia", "menu_look", "map_page", "arrivals"]   # src/patches/<name>.cpp with patch::<name>::init(),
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
BRIEFING = "dk2/gui/main/single_player/win_mission_briefing.cpp"
# (file under src/, text, its replacement), each found exactly once
FLAME_REPLACE = [
    ("dk2/gui/main/win_main.cpp", '#include "main_layout.h"\n', '#include "main_layout.h"\n#include "patches/menu_logo.h"\n'),
    ("dk2/gui/main/win_main.cpp", "NULL, dk2::CButton_render_5367D0, NULL,", "NULL, (void *) patch::menu_logo::render, NULL,"),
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
    for rel, old, new in FLAME_REPLACE + LAUNCHER:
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
