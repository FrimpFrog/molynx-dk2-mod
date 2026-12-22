//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
// Sacrifice Encyclopedia for DKII.EXE 1.70 run by Flame f6e2a3d.
//
// What the player sees
//   - A Portal button in the control panel's tab row, right after the Workshop (hammer) tab, the same size (128 x 128)
//     and frame as the tabs, with the tooltip "Portal Lures" (if the mod's Text.str has it). Its art is
//     GUI\Tabs\Messages\mt-lures-00 (MoreCreatures EngineTextures), made from the game's own Portal icon; under
//     the mouse it gets the same frame light as the tabs (renderLuresTab). The panel-size arrows and the Objective / Player Info / event-message group move one tab
//     right. A click pauses like Esc does and opens the PORTAL LURES page: "Your rooms lure:" (the creatures that can
//     come now) and "Not yet:" ("Dragon: Lair 12/25, Hatchery 0/25"), for every creature that can come through a
//     Portal on this level, from the same rules as the Portal tooltip (patch::portal_lures::pageForLocalKeeper).
//   - "Encyclopedia of Sacrifices" in the Esc menu (right column, under Restart Level) opens the ENCYCLOPEDIA page:
//     EVERY Temple recipe of this level, always shown in full, read live from the world (CWorld::sacrifices, the
//     table the Temple itself uses). It has a book icon like its neighbours (mt-sacrifice-00), drawn and lit by the Esc
//     menu's own icon function 0x0042B7C0. Groups: New Creatures (mod), Creatures, Imp Offerings (crates), Secret Offerings.
//   - Both pages: window 54 (the Esc menu's frame), two columns of 17 rows, paged; Previous / Next page,
//     Continue Game (closes the menu), Back (to the Esc menu). A stone panel lies behind the text (page_panel.h) and
//     the title is in the middle of it, clear of the mana and gold dials.
//
// GUI: window 54 and the Esc menu entry are laid into Flame's own recompiled layout (game_layout(),
// win_esc_options.cpp) by apply.py. The book button is added to the tab row's button list (ActivePanel_PanelTabs_layout())
// when window 54 is first built, after a shape check (see addPanelButton). Everything uses
// the game's own button kinds, frame, renderers (0x004129E0 icons, 0x00428A30 menu items), fonts and printText.
//
// Hooks (address: expected bytes -> new bytes), all-or-nothing, logged to flame\molynx.log:
//   CGuiManager::CWorldEntry_createArr277 (0x0052CB40) builds the panel's 277 icon surfaces from the table at
//   0x006A7DF0 (69-byte records: u32 index, char name[64], u8 kind). Four immediates are pointed at a copy of that
//   table with 2 more records (277 = mt-lures-00, 278 = mt-sacrifice-00):
//     0x0052CB6A  68 37 1D 00 00     push 277*27       -> push 279*27
//     0x0052CBA8  BB 15 01 00 00     mov ebx, 277      -> mov ebx, 279
//     0x0052CBDE  BE 34 7E 6A 00     mov esi, table+44 -> the copy's
//     0x0052CC5A  81 FE DD C8 6A 00  cmp esi, end      -> the copy's (at run time Flame's loader has already turned
//                                                       0x006AC8DD into its own nameList + 0x3D: see patchIconTable)
// If they are not patched, the panel button is not added (it would point past the 277 surfaces); the Esc entry and
// the Encyclopedia still work.
//

#include <Windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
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
#include "patches/page_panel.h"
#include "patches/portal_lures.h"

namespace {
    using namespace soles_ency;
    namespace mc = patch::molynx_creatures;

    // CWorld::sacrifices is at 0x2E70 and numberOfSacrificeCombinations at 0x731B (Flame's generated headers;
    // tests/verify_hooks.py checks them against the game's code)

    constexpr int ESC_FIRST = 22, ESC_LAST = 35;        // the windows toggleMenu (0x00428710) hides
    constexpr int RPC = 17, ROW_H = 50, TOP = 144, COL_W = 1220, PAGE_H = 860;   // rows: TOP .. the page buttons at 1010
    constexpr int WIN_Y = 180, TITLE_Y = 68;                       // window 54's top; the title, below the HUD's dials
    // the stone panel, from window 54's top-left corner: the text view is 2560 x 1280 (0x0041946C) and is shown at y 180
    // (0x0041A068), so its own top row is the window's
    constexpr int PANEL[4] = {8, 48, 2552, 1236};

    // Rows per column for this screen. The game picks font sizes by screen width (0x00553690, from
    // loadFontByScreenWidth 0x005534D0): FontObj_2 = 14 +4 at exactly 1024 wide, +2 at 800, -2 at 512, +0 otherwise.
    // Its line height is about 1.8 x the size (FONT_INGAME14 25 px, 18 32 px, 22 38 px). 17 rows of 50 suit 1920x1080
    // (28 px rows, 25 px lines); at 1024x768 the 32 px lines need 12 rows of 30 px.
    int g_rpc = RPC, g_rowH = ROW_H, g_cols = 2;   // below 1280 wide one wide column per page
    void fitRows(const dk2::CDefaultPlayerInterface *d) {
        int w = (int) d->cgui_manager.width, h = (int) d->cgui_manager.height;
        if (w <= 0 || h <= 0) return;
        int size = 14 + (w == 1024 ? 4 : w == 800 ? 2 : w == 512 ? -2 : 0);
        int linePx = (size * 18 + 9) / 10;
        int rpc = (PAGE_H * h / 1920) / (linePx > 0 ? linePx : 1);
        if (rpc > RPC) rpc = RPC;
        if (rpc < 6) rpc = 6;
        g_rpc = rpc;
        g_rowH = rpc == RPC ? ROW_H : PAGE_H / rpc;
        g_cols = w >= 1280 ? 2 : 1;
    }
    constexpr int COL_X[2] = {60, 1320};   // text at +40: columns 100..1340 and 1360..2560

    int g_page = 0;
    Entry g_entries[MAX_SACRIFICES];
    int g_n = 0;
    Row g_rows[MAX_ROWS];
    int g_rowCount = 0, g_pages = 1;
    uint8_t g_mb[MAX_SACRIFICES][TEXT_MAX * 2];
    const void *g_builtWorld = nullptr;
    int g_builtCount = -1;

    // Window 54 shows one of two pages, with the same layout, fonts and per-frame cost:
    //   PAGE_ENCYCLOPEDIA (Esc menu entry): every Temple recipe;  PAGE_LURES (the book in the tab row): Portal Lures.
    enum Page { PAGE_ENCYCLOPEDIA, PAGE_LURES };
    Page g_mode = PAGE_ENCYCLOPEDIA;
    // the Temple compares the last offerings with a recipe one by one and in order (0x004F1660): the page says so
    const char *const ENCYCLOPEDIA_TITLE = "Encyclopedia of Sacrifices: offer them one by one, in this order";
    const char *const LURE_GROUPS[2] = {"Your rooms lure:", "Not yet:"};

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

    // print at a spot given in the GUI's 2560 x 1920 space, relative to the button's top-left.
    // printText (0x0042CB60) draws into the menu's shared text view (_options). Its 7th argument CLEARS that whole view
    // first (0x0042CBB4 -> RtGuiView_42C9B0), its last argument UPLOADS the whole view to the screen textures afterwards
    // (0x0042CDA5 -> 0x0042CDF0, one texture upload per 128x32 block of the screen). The game's menu items do each once
    // per frame: the window's first item clears (btn_arg1 bit 0), its last item uploads (bit 1); see 0x00428B3F.
    // So: our title (the window's first button) clears, renderFinish (its last) lays the panel under all of the text and
    // uploads, and everything between does neither.
    // The 6th argument places the text in the box from its x, y to the view's right and bottom edges: 0x11 left + top,
    // 0x14 middle + top (0x0042CCB0 -> 0x0062CA70), so x 0 and 0x14 is the middle of the screen.
    enum { PLAIN = 0, CLEAR = 1, CENTER = 4 };
    int print(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d, int dx, int dy, uint8_t *mb, dk2::FontObj &font, uint8_t bright, int flags = PLAIN) {
        dk2::AABB at = *(dk2::AABB *) &btn->pos;
        dk2::AABB v{at.minX + dx, at.minY + dy, at.minX + dx + COL_W, at.minY + dy + g_rowH};
        dk2::AABB tmp;
        dk2::AABB s = *d->cgui_manager.scaleAabb_2560_1920(&tmp, &v);
        dk2::Bgraf color{bright, bright, bright, 0, 0};
        return d->printText(&d->_options, (flags & CENTER) ? 0 : s.minX, s.minY, mb, &color, (flags & CENTER) ? 0x14 : 0x11, (flags & CLEAR) ? 1 : 0, font, 0);
    }

    // ------------------------------------------------------------------ data
    void toMbW(const wchar_t *wide, uint8_t *mb, int size) {
        wchar_t w[TEXT_MAX * 2];
        wcsncpy(w, wide, TEXT_MAX * 2 - 1);
        w[TEXT_MAX * 2 - 1] = 0;
        dk2::UniToMb_convert(w, mb, size);
    }

    uint8_t g_luresTitle[TEXT_MAX * 2];     // "Portal Lures: 8 of 15 creatures"

    // Portal Lures: judged once when the page opens (the game is paused under the menu, so nothing changes)
    void rebuildLures() {
        portal_lures_text::Page page = patch::portal_lures::pageForLocalKeeper();
        const std::vector<portal_lures_text::PageLine> &lines = page.lines;
        toMbW(page.title.c_str(), g_luresTitle, sizeof(g_luresTitle));
        g_n = 0;
        for (const auto &l : lines) {
            if (g_n >= MAX_SACRIFICES) break;
            Entry &e = g_entries[g_n];
            e.group = l.group;
            size_t k = 0;
            for (; k < l.text.size() && k < (size_t) TEXT_MAX - 1; k++) e.text[k] = l.text[k] < 128 ? (char) l.text[k] : '?';
            e.text[k] = 0;
            toMbW(l.text.c_str(), g_mb[g_n], sizeof(g_mb[g_n]));
            g_n++;
        }
        g_rowCount = layout(g_entries, g_n, g_rows, MAX_ROWS, g_rpc, &g_pages, g_cols, true);
        g_page = 0;
        g_builtWorld = nullptr;   // the Encyclopedia rebuilds itself next time it opens
        g_builtCount = -1;
    }

    void rebuild(bool force) {
        if (g_mode != PAGE_ENCYCLOPEDIA) return;
        dk2::CWorld *w = dk2::g_pWorld;
        int count = w ? (int) w->numberOfSacrificeCombinations : 0;
        if (count > MAX_SACRIFICES) count = MAX_SACRIFICES;
        if (!force && w == g_builtWorld && count == g_builtCount) return;
        g_builtWorld = w; g_builtCount = count;
        g_n = w ? build(reinterpret_cast<const Sacrifice *>(w->sacrifices), count, g_entries, MAX_SACRIFICES) : 0;
        for (int i = 0; i < g_n; i++) toMb(g_entries[i].text, g_mb[i], sizeof(g_mb[i]));
        g_rowCount = layout(g_entries, g_n, g_rows, MAX_ROWS, g_rpc, &g_pages, g_cols);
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
    void __cdecl onOpenFromEsc(uint32_t, uint32_t, dk2::CDefaultPlayerInterface *d) {   // the menu then shows window 54
        g_mode = PAGE_ENCYCLOPEDIA;
        if (d) fitRows(d);
        g_page = 0;
        rebuild(true);
    }

    void __cdecl onOpenFromPanel(uint32_t, uint32_t, dk2::CDefaultPlayerInterface *d) {
        if (!d || d->inMenu) return;
        dk2::CButton_handleLeftClick_428710_toggleMenu(0, 0, d);   // as Esc: pause, show the menu
        if (!d->inMenu) return;                                    // the game refused the menu
        g_mode = PAGE_LURES;
        fitRows(d);
        rebuildLures();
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
        if (btn->f5D_isVisible != 1 || !d->inMenu) return 0;
        // only one menu page at a time: the Esc menu windows (22..35) are not drawn under the Encyclopedia
        for (int id = ESC_FIRST; id <= ESC_LAST; id++)
            if (dk2::CWindow *w = window(d, id)) if (w->f44_isCurrent) w->f44_isCurrent = 0;
        return print(btn, d, 0, 0, g_mode == PAGE_LURES ? g_luresTitle : mbOf(c_title, ENCYCLOPEDIA_TITLE), dk2::FontObj_1_instance, 255, CLEAR | CENTER);
    }

    // the page (also closes the window when the menu was closed some other way, e.g. by Esc)
    int __cdecl renderPage(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d) {
        if (!d->inMenu) {
            if (dk2::CWindow *w = window(d, patch::encyclopedia::GWID_ENCYCLOPEDIA)) w->f44_isCurrent = 0;
            return 0;
        }
        if (btn->f5D_isVisible != 1) return 0;
        rebuild(false);
        if (g_n == 0) return print(btn, d, COL_X[0], 0, mbOf(c_empty, g_mode == PAGE_LURES ? "There is no realm to read." : "There are no sacrifices in this realm."), dk2::FontObj_2_instance, 220);
        int before = g_rpc * 10 + g_cols;
        fitRows(d);
        if (g_rpc * 10 + g_cols != before) {   // the screen changed: lay the same lines out again
            g_rowCount = layout(g_entries, g_n, g_rows, MAX_ROWS, g_rpc, &g_pages, g_cols, g_mode == PAGE_LURES);
            if (g_page >= g_pages) g_page = g_pages - 1;
        }
        int first = g_page * g_cols * g_rpc;
        for (int r = first; r < g_rowCount && r < first + g_cols * g_rpc; r++) {
            const Row &row = g_rows[r];
            int col = (r - first) / g_rpc, line = (r - first) % g_rpc;
            int x = COL_X[col], y = line * g_rowH;
            if (row.entry >= 0)
                print(btn, d, x + 40, y, g_mb[row.entry], dk2::FontObj_2_instance, 230);
            else if (row.group >= 0)
                print(btn, d, x, y, mbOf(c_group[row.group], g_mode == PAGE_LURES && row.group < 2 ? LURE_GROUPS[row.group] : groupTitle(row.group)),
                      dk2::FontObj_1_instance, 255);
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
        static int shown = -1;
        if (shown != g_page * 1000 + g_pages) {   // re-encode only when the page changes
            shown = g_page * 1000 + g_pages;
            std::snprintf(g_pageText, sizeof(g_pageText), "Page %d of %d", g_page + 1, g_pages);
            c_page.src = nullptr;
        }
        return print(btn, d, 0, 0, mbOf(c_page, g_pageText), dk2::FontObj_2_instance, 200);
    }

    int __cdecl renderEscEntry(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d) {   // looks like 0x00428A30's items
        if (btn->f5D_isVisible != 1) return 0;
        bool hot = btn->f45_containsCursor != 0;
        if (btn->f30_arg != 0) dk2::sub_42B7C0(btn, (int) d);   // the icon, as the game's own items draw theirs
        return print(btn, d, 140, 0, mbOf(c_menu, "Encyclopedia of Sacrifices"),
                     hot ? dk2::FontObj_1_instance : dk2::FontObj_2_instance, 255);
    }

    // the window's last button: the panel goes under everything the page printed, then the view is uploaded, once a frame
    int __cdecl renderFinish(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d) {
        if (btn->f5D_isVisible != 1 || !d->inMenu) return 0;
        dk2::RtGuiView &v = d->_options;
        dk2::AABB p{PANEL[0], PANEL[1], PANEL[2], PANEL[3]}, tmp;
        dk2::AABB s = *d->cgui_manager.scaleAabb_2560_1920(&tmp, &p);
        soles_panel::layUnder(v.surf.lpSurface, (int) v.surf.lPitch, (int) v.dwRGBBitCount, v.width, v.height, {s.minX, s.minY, s.maxX, s.maxY},
                              soles_panel::frameOf((int) d->cgui_manager.height));
        d->createSurfacesForView_42CDF0(&v);
        return 1;
    }

    // ------------------------------------------------------------------ panel icons: 277 -> 279 surfaces
    constexpr uintptr_t ICON_TABLE = 0x006A7DF0;
    constexpr int ICON_REC = 0x45, ICON_COUNT = 277, ICON_NEW = 2, ICON_LURES = ICON_COUNT, ICON_BOOK = ICON_COUNT + 1;
    const char *const ICON_NAMES[ICON_NEW] = {"gui\\tabs\\messages\\mt-lures-00", "gui\\tabs\\messages\\mt-sacrifice-00"};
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
            uint8_t *r = g_iconTable + (ICON_COUNT + k) * ICON_REC;
            *(uint32_t *) r = ICON_COUNT + k;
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
        // The loop's end, 0x006AC8DD, lies inside the game's nameList (0x006AC8A0, 38 x 48 bytes), a global that Flame
        // replaces (src/replace_globals.txt). Flame's loader rewrites every VA32 reference into a replaced global to the
        // same offset in Flame.dll's copy (flame_loader connectFlameAndDkii: newTo = flame address + offset), so at run
        // time this immediate is (Flame's nameList) + 0x3D, not 0x006AC8DD. Accept that value too, after checking that it
        // really is a nameList: its records 0 and 1 are {0, ""} and {1, "GUI_BUTTON_TAB_ROOMS"} (Flame's CGuiManager.cpp).
        // (Flame's own loop then ran on past record 276 into nameList's old bytes until a garbage record failed to load;
        // with the copy's end it stops after record 278, as the game did before Flame.)
        uint32_t runEnd = *(const uint32_t *) (sites[3].at + 2);
        if (runEnd != 0x006AC8DD) {
            const uint8_t *nl = (const uint8_t *) (uintptr_t) (runEnd - 0x3D);
            bool isNameList = !IsBadReadPtr(nl, 2 * 0x30) && *(const int32_t *) nl == 0 && nl[4] == 0
                              && *(const int32_t *) (nl + 0x30) == 1 && std::strcmp((const char *) nl + 0x34, "GUI_BUTTON_TAB_ROOMS") == 0;
            if (isNameList) sites[3].was = op({0x81, 0xFE}, runEnd);
            mc::log("encyclopedia: icon loop end is %08X (%s)", (unsigned) runEnd,
                    isNameList ? "Flame's relocated nameList + 3D, as expected" : "NOT a nameList");
        }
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

    // The Portal Lures tab, drawn as the game draws the tabs (0x00412260): the icon, and under the mouse the game's own
    // frame light over it: icon 121, gui\\icons\\hilight, drawn bright (0x0041290C..0x0041294E). 0x004129E0 draws bright
    // when the mouse is over the button and its textId is 0 (0x00412DEB), so the icon goes with textId 1, the light with 0.
    constexpr uint32_t ICON_TAB_LIGHT = 121;
    void __cdecl renderLuresTab(dk2::CButton *btn, dk2::CDefaultPlayerInterface *d) {
        const auto icon = btn->f28_surfIdx;
        const auto text = btn->f2C_textId;
        btn->f2C_textId = 1;
        dk2::CButton_render_4129E0(btn, d);
        if (btn->f45_containsCursor != 0) {
            btn->f28_surfIdx = ICON_TAB_LIGHT;
            btn->f2C_textId = 0;
            dk2::CButton_render_4129E0(btn, d);
            btn->f28_surfIdx = icon;
        }
        btn->f2C_textId = text;
    }

    // The tab row (Flame src/dk2/gui/game/active_panel/win_panel_tabs.cpp, window 18 at x472, 672 wide):
    //   [Creatures x0][Rooms x136][Spells x272][Workshop x408][panel size arrows x544, 88 wide]
    // -> [Creatures x0][Rooms x136][Spells x272][Workshop x408][Encyclopedia x544][panel size arrows x680]  (808 wide)
    // and the Objective / Player Info / event-message window (39, x1112, 948 wide) moves right by the same 136:
    //   x1248, 812 wide, so it still ends at x2060, before the alarm banner (window 43 at x2080). The wooden bar behind
    //   the row is drawn by the tab window's own callback (0x00418EE0) from the tab window's origin to x2080, so it
    //   is unchanged.
    constexpr int BOOK_STEP = 136;   // one tab: 128 wide + 8 gap

    // The book's tooltip: a button's tooltip is Text.str string f30 (title) and f30 + 1 (description), as the tabs'
    // 2153/2154 "Creatures" / "Display Creature Panel ...". The mod's Text.str gets two strings at its end (3305, 3306 in
    // the 2026-12-19 file). Used only if the game really has that title there (lookup 0x0062D960 is bounded).
    constexpr uint32_t BOOK_TOOLTIP_ID = 3305;
    uint32_t bookTooltipId() {
        uint8_t want[64];
        toMb("Portal Lures", want, sizeof(want));
        const uint8_t *have = dk2::MyMbStringList_idx1091_getMbString(BOOK_TOOLTIP_ID);
        bool ok = have && std::strcmp((const char *) have, (const char *) want) == 0
                  && dk2::MyMbStringList_idx1091_getMbString(BOOK_TOOLTIP_ID + 1);
        mc::log("encyclopedia: book tooltip %s (Text.str %u)", ok ? "found" : "not in this Text.str, none shown", (unsigned) BOOK_TOOLTIP_ID);
        return ok ? BOOK_TOOLTIP_ID : 0;
    }
    void addPanelButton() {
        if (!g_iconsOk) return;
        dk2::WindowCfg *tabs = ActivePanel_PanelTabs_layout();
        dk2::WindowCfg *msgs = ActivePanel_ObjectiveAndNotifications_layout();
        if (!tabs || !tabs->pButtonCfg_list || !msgs) return;
        dk2::ButtonCfg *src = tabs->pButtonCfg_list;
        if (!g_panelButtons.empty() && src == g_panelButtons.data()) return;   // done already
        int n = 0;
        while (src[n].idx != 0xFFFFFFFF && n < 16) n++;
        bool shape = n == 5 && tabs->x == 472 && tabs->w == 672 && msgs->x == 1112 && msgs->w == 948;
        for (int i = 0; shape && i < 4; i++)
            shape = src[i].leftClickHandler == (void *) dk2::CButton_handleLeftClick_416C20 && src[i].x == i * BOOK_STEP && src[i].w == 128;
        shape = shape && src[4].leftClickHandler == (void *) dk2::CButton_handleLeftClick_4167D0 && src[4].x == 4 * BOOK_STEP;
        if (!shape) { mc::log("NOT patched encyclopedia tab button: the panel tab row is not the expected one"); return; }
        g_panelButtons.assign(src, src + 4);                // the four tabs, untouched
        dk2::ButtonCfg mine = src[3];                       // the Workshop tab's kind, size (128 x 128), sound and placement flags
        mine.idx = 720;
        mine.f5 = 0;
        mine.leftClickHandler = (void *) onOpenFromPanel;   // Portal Lures
        mine.rightClickHandler = NULL;
        mine._nextWindowIdOnClick = 0;
        mine.f12 = 0;
        mine.clickHandler_arg1 = 0;
        mine.clickHandler_arg2 = 0;
        mine.x = (int16_t) (4 * BOOK_STEP);
        mine.f30 = bookTooltipId();                         // "Portal Lures" + next string as its description, or none
        mine.tickFun = NULL;                                // not a tab: no tab-selection tick
        mine.renderFun = (void *) renderLuresTab;           // lights up under the mouse as the tabs do
        mine.btn_arg1 = ICON_LURES;                         // mt-lures-00
        mine.textId = 1;
        g_panelButtons.push_back(mine);
        g_panelButtons.push_back(src[4]);                   // the panel size arrows, one tab further right
        g_panelButtons.back().x = (int16_t) (src[4].x + BOOK_STEP);
        g_panelButtons.push_back(src[5]);                   // end mark
        tabs->pButtonCfg_list = g_panelButtons.data();
        tabs->w = tabs->width = (uint16_t) (tabs->w + BOOK_STEP);
        msgs->x = (uint16_t) (msgs->x + BOOK_STEP);
        msgs->w = msgs->width = (uint16_t) (msgs->w - BOOK_STEP);
        mc::log("encyclopedia: Portal Lures button added to the tab row after Workshop (tab row 808 wide, messages window x1248, 812 wide)");
    }
}

namespace patch::encyclopedia {

    dk2::WindowCfg *page_layout() {
        addPanelButton();
        if (!g_pageButtons.empty()) return &g_pageWin;
        // title, page text, page buttons, page number
        g_pageButtons.emplace_back() = custom(20, TITLE_Y, 2520, 72, NULL, 0, (void *) renderTitle);
        g_pageButtons.emplace_back() = custom(0, TOP, 2560, PAGE_H, NULL, 0, (void *) renderPage);
        g_pageButtons.emplace_back() = custom(COL_X[0] + 40, 1010, 560, 72, (void *) onPage, 0, (void *) renderPageButton);
        g_pageButtons.emplace_back() = custom(1100, 1010, 420, 72, NULL, 0, (void *) renderPageNumber);
        g_pageButtons.emplace_back() = custom(COL_X[1] + 640, 1010, 560, 72, (void *) onPage, 1, (void *) renderPageButton);
        g_pageButtons.emplace_back() = {  // Continue Game: the Esc menu's own button (text 142); btn_arg1 0: no clear, no upload
            BT_CClickButton, 3, 0, (void *) dk2::CButton_handleLeftClick_428710_toggleMenu, NULL, 0, 0, 0x00000000, 0x00000000, 0,
            56, 1100, 1240, 72, 0, 0, 1240, 96, 0, NULL, (void *) dk2::CButton_render_428A30, 0x00000000, 142, 0x000000C7, 0x00000001, 23
        };
        g_pageButtons.emplace_back() = {  // Back to the Esc menu: Level Objective's own button (text 20); no upload either
            BT_CClickButton, 3, 0, NULL, NULL, 22, 1, 0x00000001, 0x00000000, 0,
            1316, 1100, 1220, 72, 0, 0, 1220, 96, 0, (void *) dk2::fun_f34_4289D0, (void *) dk2::CButton_render_428A30, 0x00000000, 20, 0x000000B9, 0x00000001, 21
        };
        g_pageButtons.emplace_back() = custom(0, 0, 8, 8, NULL, 0, (void *) renderFinish);   // last: panel + upload
        g_pageButtons.emplace_back() = {
            0, 0xFFFFFFFF, 0, NULL, NULL, 0, 0, 0x00000000, 0x00000000, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, NULL, NULL, 0, 0, 0x00000000, 0x00000000, 0
        };
        g_pageWin = {  // the Level Objective window's place and frame (style 8)
            GWID_ENCYCLOPEDIA, 0, 0, 0, WIN_Y, 2560, 1280, 0, 0, 2560, 1280, 0, NULL, NULL, 8,
            0, 0, 0, 0, 0, g_pageButtons.data(), 0
        };
        return &g_pageWin;
    }

    dk2::ButtonCfg esc_menu_button() {   // right column, under Restart Level; opens window 54 the game's way
        return {
            BT_CClickButton, 3, 0, (void *) onOpenFromEsc, NULL, GWID_ENCYCLOPEDIA, 1, 0x00000000, 0x00000000, 0,
            1280, 480, 1240, 72, 0, 0, 1240, 96, 0, NULL, (void *) renderEscEntry, 0x00000000, 0, g_iconsOk ? (uint32_t) ICON_BOOK : 0u, 0x00000001, 21
        };
    }

    void init() {
        g_iconsOk = patchIconTable();
        mc::log("encyclopedia: window %d; panel icons %s", GWID_ENCYCLOPEDIA,
                g_iconsOk ? "277 -> 279 (4/4 patched), Portal Lures goes after the Workshop tab"
                          : "NOT patched: no panel button, the Esc menu entry still opens it");
    }
}
