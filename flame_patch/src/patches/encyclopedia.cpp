//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Sacrifice Encyclopedia for DKII.EXE 1.70 run by Flame f6e2a3d.
//
// What the player sees
//   - A Temple button in the control panel's top row, right after the Objective and Player Info buttons (the
//     "message tab" group). It has the same frame, size (88 x 128) and three states as those buttons. Its art is
//     GUI\Tabs\Messages\mt-sacrifice-00/01/02 (MoreCreatures EngineTextures), made from the game's own
//     mt-objective frame and Temple room icon. The event-message icons that appear to its right start one slot later.
//     A click pauses like Esc does and opens the Encyclopedia.
//   - "Encyclopedia of Sacrifices" in the Esc menu (right column, under Restart Level) opens it too.
//   - The Encyclopedia (window 54, the Esc menu's frame): EVERY Temple recipe of this level, always shown in full,
//     read live from the world (CWorld::sacrifices, the table the Temple itself uses). Two columns, 17 rows each,
//     paged. Groups: New Creatures (mod), Creatures, Imp Offerings (crates), Secret Offerings.
//   - Buttons: Previous / Next page, Continue Game (closes the menu), Back (to the Esc menu).
//
// GUI: window 54 and the Esc menu entry are laid into Flame's own recompiled layout (game_layout(),
// win_esc_options.cpp) by apply.py. The panel button is added to the Objective/notifications window's button list
// (ActivePanel_ObjectiveAndNotifications_layout()) when window 54 is first built, after a shape check. Everything uses
// the game's own button kinds, frame, renderers (0x004129E0 icons, 0x00428A30 menu items), fonts and printText.
//
// Hooks (address: expected bytes -> new bytes), all-or-nothing, logged to flame\molynx.log:
//   CGuiManager::CWorldEntry_createArr277 (0x0052CB40) builds the panel's 277 icon surfaces from the table at
//   0x006A7DF0 (69-byte records: u32 index, char name[64], u8 kind). Four immediates are pointed at a copy of that
//   table with 3 more records (277..279 = mt-sacrifice-00/01/02):
//     0x0052CB6A  68 37 1D 00 00     push 277*27       -> push 280*27
//     0x0052CBA8  BB 15 01 00 00     mov ebx, 277      -> mov ebx, 280
//     0x0052CBDE  BE 34 7E 6A 00     mov esi, table+44 -> the copy's
//     0x0052CC5A  81 FE DD C8 6A 00  cmp esi, end      -> the copy's
// If they are not patched, the panel button is not added (it would point past the 277 surfaces); the Esc entry and
// the Encyclopedia still work.
//

#include <Windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <dk2/gui/ButtonCfg.h>
#include <dk2/gui/WindowCfg.h>
#include <dk2/gui/CWindow.h>
#include <dk2/button/CButton.h>
#include <dk2/button/button_types.h>
#include <dk2/CDefaultPlayerInterface.h>
#include <dk2/CWorld.h>
#include <dk2/gui/game/game_layout.h>
#include <dk2_functions.h>
#include <dk2_globals.h>
#include "patches/encyclopedia.h"
#include "patches/encyclopedia_core.h"
#include "patches/molynx_creatures.h"

namespace {
    using namespace soles_ency;
    namespace mc = patch::molynx_creatures;

    // CWorld::sacrifices is at 0x2E70 and numberOfSacrificeCombinations at 0x731B (Flame's generated headers;
    // tests/verify_hooks.py checks them against the game's code)

    constexpr int ESC_FIRST = 22, ESC_LAST = 35;        // the windows toggleMenu (0x00428710) hides
    constexpr int RPC = 17, ROW_H = 52, TOP = 100, COL_W = 1220;
    constexpr int COL_X[2] = {60, 1320};

    int g_page = 0;
    Entry g_entries[MAX_SACRIFICES];
    int g_n = 0;
    Row g_rows[MAX_ROWS];
    int g_rowCount = 0, g_pages = 1;
    uint8_t g_mb[MAX_SACRIFICES][TEXT_MAX * 2];
    const void *g_builtWorld = nullptr;
    int g_builtCount = -1;

    // ------------------------------------------------------------------ text
    void toMb(const char *ascii, uint8_t *mb, int size) {
        wchar_t w[TEXT_MAX * 2];
        int i = 0;
        for (; ascii[i] && i < TEXT_MAX * 2 - 1; i++) w[i] = (wchar_t) (unsigned char) ascii[i];
        w[i] = 0;
        dk2::UniToMb_convert(w, mb, size);
    }

    // one string, cached by pointer (titles, labels: static strings only)
    struct MbCache { const char *src = nullptr; uint8_t mb[TEXT_MAX * 2]; };
    uint8_t *mbOf(MbCache &c, const char *ascii) {
        if (c.src != ascii) { toMb(ascii, c.mb, sizeof(c.mb)); c.src = ascii; }
        return c.mb;
    }

    // print at a spot given in the GUI's 2560 x 1920 space, relative to the button's top-left
    int print(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d, int dx, int dy, uint8_t *mb, dk2::FontObj &font, uint8_t bright) {
        dk2::AABB at = *(dk2::AABB *) &btn->pos;
        dk2::AABB v{at.minX + dx, at.minY + dy, at.minX + dx + COL_W, at.minY + dy + ROW_H};
        dk2::AABB tmp;
        dk2::AABB s = *d->cgui_manager.scaleAabb_2560_1920(&tmp, &v);
        dk2::Bgraf color{bright, bright, bright, 0, 0};
        return d->printText(&d->_options, s.minX, s.minY, mb, &color, 0x11, 0, font, 1);
    }

    // ------------------------------------------------------------------ data
    void rebuild(bool force) {
        dk2::CWorld *w = dk2::g_pWorld;
        int count = w ? (int) w->numberOfSacrificeCombinations : 0;
        if (count > MAX_SACRIFICES) count = MAX_SACRIFICES;
        if (!force && w == g_builtWorld && count == g_builtCount) return;
        g_builtWorld = w; g_builtCount = count;
        g_n = w ? build(reinterpret_cast<const Sacrifice *>(w->sacrifices), count, g_entries, MAX_SACRIFICES) : 0;
        for (int i = 0; i < g_n; i++) toMb(g_entries[i].text, g_mb[i], sizeof(g_mb[i]));
        g_rowCount = layout(g_entries, g_n, g_rows, MAX_ROWS, RPC, &g_pages);
        if (g_page >= g_pages) g_page = g_pages - 1;
        if (g_page < 0) g_page = 0;
    }

    dk2::CWindow *window(dk2::CDefaultPlayerInterface *d, int id) { return d->cgui_manager.findGameWindowById(id); }

    void openPage(dk2::CDefaultPlayerInterface *d) {
        for (int id = ESC_FIRST; id <= ESC_LAST; id++)
            if (dk2::CWindow *w = window(d, id)) w->f44_isCurrent = 0;
        if (dk2::CWindow *w = window(d, patch::encyclopedia::GWID_ENCYCLOPEDIA)) w->f44_isCurrent = 1;
    }

    // ------------------------------------------------------------------ click handlers (game convention)
    void __cdecl onOpenFromEsc(uint32_t, uint32_t, dk2::CDefaultPlayerInterface *) {   // the menu then shows window 54
        g_page = 0;
        rebuild(true);
    }

    void __cdecl onOpenFromPanel(uint32_t, uint32_t, dk2::CDefaultPlayerInterface *d) {
        if (!d || d->inMenu) return;
        dk2::CButton_handleLeftClick_428710_toggleMenu(0, 0, d);   // as Esc: pause, show the menu
        if (!d->inMenu) return;                                    // the game refused the menu
        g_page = 0;
        rebuild(true);
        openPage(d);
    }

    void __cdecl onPage(uint32_t arg1, uint32_t, dk2::CDefaultPlayerInterface *) {
        int p = g_page + (arg1 ? 1 : -1);
        if (p >= 0 && p < g_pages) g_page = p;
    }

    // ------------------------------------------------------------------ renders (game convention)
    MbCache c_title, c_empty, c_prev, c_next, c_menu, c_group[G_COUNT];
    char g_pageText[32];
    MbCache c_page;

    int __cdecl renderTitle(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d) {
        if (btn->f5D_isVisible != 1) return 0;
        return print(btn, d, 0, 0, mbOf(c_title, "Encyclopedia of Sacrifices"), dk2::FontObj_1_instance, 255);
    }

    // the page (also closes the window when the menu was closed some other way, e.g. by Esc)
    int __cdecl renderPage(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d) {
        if (!d->inMenu) {
            if (dk2::CWindow *w = window(d, patch::encyclopedia::GWID_ENCYCLOPEDIA)) w->f44_isCurrent = 0;
            return 0;
        }
        if (btn->f5D_isVisible != 1) return 0;
        rebuild(false);
        if (g_n == 0) return print(btn, d, COL_X[0], 0, mbOf(c_empty, "There are no sacrifices in this realm."), dk2::FontObj_3_instance, 220);
        int first = g_page * 2 * RPC;
        for (int r = first; r < g_rowCount && r < first + 2 * RPC; r++) {
            const Row &row = g_rows[r];
            int col = (r - first) / RPC, line = (r - first) % RPC;
            int x = COL_X[col], y = line * ROW_H;
            if (row.entry >= 0)
                print(btn, d, x + 40, y, g_mb[row.entry], dk2::FontObj_3_instance, 230);
            else if (row.group >= 0)
                print(btn, d, x, y, mbOf(c_group[row.group], groupTitle(row.group)), dk2::FontObj_1_instance, 255);
        }
        return 1;
    }

    int __cdecl renderPageButton(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d) {
        if (btn->f5D_isVisible != 1 || !d->inMenu) return 0;
        bool next = btn->f63_clickHandler_arg1 != 0;
        bool can = next ? g_page + 1 < g_pages : g_page > 0;
        if (!can) return 0;
        bool hot = btn->f45_containsCursor != 0;
        return print(btn, d, 0, 0, next ? mbOf(c_next, "Next Page") : mbOf(c_prev, "Previous Page"),
                     hot ? dk2::FontObj_1_instance : dk2::FontObj_2_instance, 255);
    }

    int __cdecl renderPageNumber(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d) {
        if (btn->f5D_isVisible != 1 || !d->inMenu || g_pages < 2) return 0;
        std::snprintf(g_pageText, sizeof(g_pageText), "Page %d of %d", g_page + 1, g_pages);
        c_page.src = nullptr;   // the text changes with the page
        return print(btn, d, 0, 0, mbOf(c_page, g_pageText), dk2::FontObj_3_instance, 200);
    }

    int __cdecl renderEscEntry(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d) {   // looks like 0x00428A30's items
        if (btn->f5D_isVisible != 1) return 0;
        bool hot = btn->f45_containsCursor != 0;
        return print(btn, d, 140, 0, mbOf(c_menu, "Encyclopedia of Sacrifices"),
                     hot ? dk2::FontObj_1_instance : dk2::FontObj_2_instance, 255);
    }

    // ------------------------------------------------------------------ panel icons: 277 -> 280 surfaces
    constexpr uintptr_t ICON_TABLE = 0x006A7DF0;
    constexpr int ICON_REC = 0x45, ICON_COUNT = 277, ICON_NEW = 3, ICON_FIRST_NEW = ICON_COUNT;
    const char *const ICON_NAMES[ICON_NEW] = {"gui\\tabs\\messages\\mt-sacrifice-00", "gui\\tabs\\messages\\mt-sacrifice-01",
                                              "gui\\tabs\\messages\\mt-sacrifice-02"};
    uint8_t g_iconTable[(ICON_COUNT + ICON_NEW) * ICON_REC];
    bool g_iconsOk = false;

    struct Site { uintptr_t at; std::vector<uint8_t> was, now; };

    std::vector<uint8_t> op(std::initializer_list<uint8_t> opcode, uint32_t v) {
        std::vector<uint8_t> b(opcode);
        for (int i = 0; i < 4; i++) b.push_back((uint8_t) (v >> (8 * i)));
        return b;
    }

    bool patchIconTable() {
        const uint8_t *old = (const uint8_t *) ICON_TABLE;
        // the table must be the 1.70 one: record 0 = index 0 "gui\scroll bars\v-up_arrow", record 276 = index 276
        // "gui\tabs\messages\mt-allymsg-02"; the new records take the kind byte of the Objective button's (record 139)
        if (*(const uint32_t *) old != 0 || std::strcmp((const char *) old + 4, "gui\\scroll bars\\v-up_arrow") != 0
            || *(const uint32_t *) (old + 276 * ICON_REC) != 276
            || std::strcmp((const char *) old + 276 * ICON_REC + 4, "gui\\tabs\\messages\\mt-allymsg-02") != 0
            || old[139 * ICON_REC + 0x44] != 1) {
            mc::log("NOT patched encyclopedia panel icons: the icon table at %08X is not the 1.70 one", (unsigned) ICON_TABLE);
            return false;
        }
        std::memcpy(g_iconTable, old, ICON_COUNT * ICON_REC);
        for (int k = 0; k < ICON_NEW; k++) {
            uint8_t *r = g_iconTable + (ICON_FIRST_NEW + k) * ICON_REC;
            *(uint32_t *) r = ICON_FIRST_NEW + k;
            std::strncpy((char *) r + 4, ICON_NAMES[k], 63);
            r[0x44] = old[139 * ICON_REC + 0x44];
        }
        uint32_t first = (uint32_t) (uintptr_t) g_iconTable + 0x44, end = first + (ICON_COUNT + ICON_NEW) * ICON_REC;
        std::vector<Site> sites = {
            {0x0052CB6A, op({0x68}, ICON_COUNT * 27), op({0x68}, (ICON_COUNT + ICON_NEW) * 27)},
            {0x0052CBA8, op({0xBB}, ICON_COUNT), op({0xBB}, ICON_COUNT + ICON_NEW)},
            {0x0052CBDE, op({0xBE}, (uint32_t) ICON_TABLE + 0x44), op({0xBE}, first)},
            {0x0052CC5A, op({0x81, 0xFE}, (uint32_t) ICON_TABLE + 0x44 + ICON_COUNT * ICON_REC), op({0x81, 0xFE}, end)},
        };
        for (const Site &s : sites)
            if (std::memcmp((void *) s.at, s.was.data(), s.was.size()) != 0) {
                mc::log("NOT patched encyclopedia panel icons at %08X: the game's bytes differ", (unsigned) s.at);
                return false;
            }
        DWORD olds[4];
        size_t opened = 0;
        for (; opened < sites.size(); opened++)
            if (!VirtualProtect((void *) sites[opened].at, sites[opened].now.size(), PAGE_EXECUTE_READWRITE, &olds[opened])) break;
        if (opened == sites.size())
            for (const Site &s : sites) std::memcpy((void *) s.at, s.now.data(), s.now.size());
        for (size_t i = 0; i < opened; i++) {
            DWORD tmp;
            VirtualProtect((void *) sites[i].at, sites[i].now.size(), olds[i], &tmp);
            FlushInstructionCache(GetCurrentProcess(), (void *) sites[i].at, sites[i].now.size());
        }
        return opened == sites.size();
    }

    // ------------------------------------------------------------------ layouts
    std::vector<dk2::ButtonCfg> g_pageButtons, g_panelButtons;
    dk2::WindowCfg g_pageWin;

    dk2::ButtonCfg custom(int x, int y, int w, int h, void *click, uint32_t arg1, void *render) {
        return {
            BT_CClickButton, 3, 0, click, NULL, 0, 0, arg1, 0x00000000, 0,
            (int16_t) x, (int16_t) y, (uint16_t) w, (uint16_t) h, 0, 0, (uint16_t) w, (uint16_t) h,
            0, NULL, render, 0x00000000, 0, 0x00000000, 0x00000001, 21
        };
    }

    // Objective/notifications window (39): [Objective x0][Player Info x88][notification slots x176, 264, ...]
    //                                   -> [Objective x0][Player Info x88][Encyclopedia x176][notification slots x264, ...]
    void addPanelButton() {
        if (!g_iconsOk) return;
        dk2::WindowCfg *w = ActivePanel_ObjectiveAndNotifications_layout();
        if (!w || !w->pButtonCfg_list) return;
        dk2::ButtonCfg *src = w->pButtonCfg_list;
        if (!g_panelButtons.empty() && src == g_panelButtons.data()) return;   // done already
        int n = 0;
        while (src[n].idx != 0xFFFFFFFF && n < 64) n++;
        bool shape = n >= 3 && src[0].leftClickHandler == (void *) dk2::CButton_handleLeftClick_4288C0 && src[0].x == 0
                     && src[1].leftClickHandler == (void *) dk2::CButton_handleLeftClick_4247F0 && src[1].x == 88 && src[1].w == 88;
        for (int i = 2; shape && i < n; i++) shape = src[i].leftClickHandler == (void *) dk2::CButton_handleLeftClick_423F50;
        if (!shape) { mc::log("NOT patched encyclopedia panel button: the Objective/notifications layout is not the expected one"); return; }
        g_panelButtons.assign(src, src + 2);
        dk2::ButtonCfg mine = src[0];                       // the Objective button's kind, frame, size, sound and state count
        mine.idx = 720;
        mine.leftClickHandler = (void *) onOpenFromPanel;
        mine.rightClickHandler = NULL;
        mine.x = (int16_t) (src[1].x + src[1].w);
        mine.f30 = 0;                                       // no tooltip string (Text.str has none for it)
        mine.btn_arg1 = ICON_FIRST_NEW;                     // mt-sacrifice-00 (+1, +2: the other states, as 139..141)
        g_panelButtons.push_back(mine);
        for (int i = 2; i <= n; i++) {                      // the notification slots, one place right; and the end mark
            g_panelButtons.push_back(src[i]);
            if (i < n) g_panelButtons.back().x = (int16_t) (src[i].x + mine.w);
        }
        w->pButtonCfg_list = g_panelButtons.data();
        mc::log("encyclopedia: panel button added after Player Info (%d notification slots moved right)", n - 2);
    }
}

namespace patch::encyclopedia {

    dk2::WindowCfg *page_layout() {
        addPanelButton();
        if (!g_pageButtons.empty()) return &g_pageWin;
        // title, page text, page buttons, page number
        g_pageButtons.emplace_back() = custom(20, 0, 2520, 72, NULL, 0, (void *) renderTitle);
        g_pageButtons.emplace_back() = custom(0, TOP, 2560, RPC * ROW_H, NULL, 0, (void *) renderPage);
        g_pageButtons.emplace_back() = custom(COL_X[0] + 40, 1010, 560, 72, (void *) onPage, 0, (void *) renderPageButton);
        g_pageButtons.emplace_back() = custom(1100, 1010, 420, 72, NULL, 0, (void *) renderPageNumber);
        g_pageButtons.emplace_back() = custom(COL_X[1] + 640, 1010, 560, 72, (void *) onPage, 1, (void *) renderPageButton);
        g_pageButtons.emplace_back() = {  // Continue Game: the Esc menu's own button (text 142)
            BT_CClickButton, 3, 0, (void *) dk2::CButton_handleLeftClick_428710_toggleMenu, NULL, 0, 0, 0x00000000, 0x00000000, 0,
            20, 1100, 1240, 72, 0, 0, 1240, 96, 0, NULL, (void *) dk2::CButton_render_428A30, 0x00000002, 142, 0x000000C7, 0x00000001, 23
        };
        g_pageButtons.emplace_back() = {  // Back to the Esc menu: Level Objective's own button (text 20)
            BT_CClickButton, 3, 0, NULL, NULL, 22, 1, 0x00000001, 0x00000000, 0,
            1280, 1100, 1240, 72, 0, 0, 1240, 96, 0, (void *) dk2::fun_f34_4289D0, (void *) dk2::CButton_render_428A30, 0x00000002, 20, 0x000000B9, 0x00000001, 21
        };
        g_pageButtons.emplace_back() = {
            0, 0xFFFFFFFF, 0, NULL, NULL, 0, 0, 0x00000000, 0x00000000, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, NULL, NULL, 0, 0, 0x00000000, 0x00000000, 0
        };
        g_pageWin = {  // the Level Objective window's place and frame (style 8)
            GWID_ENCYCLOPEDIA, 0, 0, 0, 180, 2560, 1280, 0, 0, 2560, 1280, 0, NULL, NULL, 8,
            0, 0, 0, 0, 0, g_pageButtons.data(), 0
        };
        return &g_pageWin;
    }

    dk2::ButtonCfg esc_menu_button() {   // right column, under Restart Level; opens window 54 the game's way
        return {
            BT_CClickButton, 3, 0, (void *) onOpenFromEsc, NULL, GWID_ENCYCLOPEDIA, 1, 0x00000000, 0x00000000, 0,
            1280, 480, 1240, 72, 0, 0, 1240, 96, 0, NULL, (void *) renderEscEntry, 0x00000000, 0, 0x00000000, 0x00000001, 21
        };
    }

    void init() {
        g_iconsOk = patchIconTable();
        mc::log("encyclopedia: window %d; panel icons %s", GWID_ENCYCLOPEDIA,
                g_iconsOk ? "277 -> 280 (4/4 patched), Temple button goes after Player Info"
                          : "NOT patched: no panel button, the Esc menu entry still opens it");
    }
}
