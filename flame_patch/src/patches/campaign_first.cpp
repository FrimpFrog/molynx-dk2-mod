//
// Soles Creatures Mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0. See campaign_first.h.
//
// The entries are the game's own glowing entries: they are drawn, lit and clicked like the others. Each page gets one more
// element without a picture of its own ("driver"), drawn before the entries, which sets them up for that frame.
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <dk2/button/CButton.h>
#include <dk2/button/button_types.h>
#include <dk2/components/CFrontEndComponent.h>
#include <dk2/gui/ButtonCfg.h>
#include <dk2/gui/CWindow.h>
#include <dk2/gui/WindowCfg.h>
#include <dk2/text/render/FontObj.h>
#include <dk2/MySurface.h>
#include <dk2_functions.h>
#include <dk2_globals.h>
#include "patches/campaign_first.h"
#include "patches/logo_scale.h"
#include "patches/menu_voice.h"
#include "patches/molynx_creatures.h"
#ifndef SOLES_TEST
#include "tools/flame_config.h"
#endif

namespace {
    namespace mc = patch::molynx_creatures;
    enum { WIN_MAIN = 1, WIN_SINGLE = 2, WIN_ASK = 51 };
    enum { ID_CAMPAIGN = 710, ID_CONTINUE, ID_MAIN_DRIVER, ID_ASK_DRIVER, ID_ASK_CAMPAIGN, ID_ASK_CARRY_ON };
    enum { ROW_MAIN = 4, ROW_ASK = 8 };                      // rows of the game's 16 for baked entries; 8 is not used by it
    enum { TEXT_CAMPAIGN = 0xF101, TEXT_CARRY_ON, TEXT_CONTINUE = 2059 };
    enum { NEW_CAMPAIGN = 1, CONTINUE_CAMPAIGN = 13 };       // what the game's handler does
    const char *const QUESTION = "Elbert has bought the realm. The new creatures and spells are introduced in the campaign. Play it first?";

    // ---- asked before? kept with the game's progress ----
#ifdef SOLES_TEST
    bool g_asked = false;
    bool asked() { return g_asked; }
    void setAsked() { g_asked = true; }
#else
    flame_config::define_flame_option<bool> o_asked(
        "soles:campaign_question_asked", flame_config::OG_GameProgress,
        "Soles Creatures Mod: the question about playing the campaign first has been asked\n", false);
    bool asked() { return *o_asked; }
    void setAsked() { o_asked.set(true); }
#endif

    // ---- the campaign's progress: level 1 is 2 = open or 1 = won ----
    void *const PLAYER = (void *) 0x00759B2C;
    bool g_fresh = true, g_won = false;
    void readProgress() {
        int status = ((int (__thiscall *)(void *, int)) 0x00560D40)(PLAYER, 1);
        g_won = status == 1;
        g_fresh = !g_won && ((int (__thiscall *)(void *, int)) 0x00561AF0)(PLAYER, 1) == 0;
    }

    bool g_texts = false;                                    // our texts are in place

    // ---- texts: the game's strings are numbers into its character table ----
    uint8_t *mb(const char *text) {
        struct Made { const char *text; uint8_t mb[512]; };
        static Made made[4] = {};
        for (Made &m : made) {
            if (m.text == text) return m.mb;
            if (m.text) continue;
            wchar_t w[256] = {0};
            for (int i = 0; i < 255 && text[i]; i++) w[i] = (wchar_t) (uint8_t) text[i];
            ((int (__cdecl *)(const wchar_t *, uint8_t *, int)) 0x00553B20)(w, m.mb, sizeof(m.mb));
            m.text = text;
            return m.mb;
        }
        return made[0].mb;
    }
    uint8_t *__cdecl menuText(int id) {
        if (id == TEXT_CAMPAIGN) return mb("Campaign");
        if (id == TEXT_CARRY_ON) return mb("Carry On");
        return ((uint8_t *(__thiscall *)(void *, int)) 0x0062D960)(*(void **) 0x00741550, id);
    }

    dk2::CButton *entry(dk2::CFrontEndComponent *front, int window, uint32_t id) {
        dk2::CWindow *w = front->cgui_manager.findGameWindowById(window);
        for (dk2::CButton *b = w ? w->f66_buttons : nullptr; b; b = b->f78_next) if (b->f70_id == id) return b;
        return nullptr;
    }

    // a slow glow on an entry the mouse is not on
    void glow(dk2::CFrontEndComponent *front, int row, int i, bool on) {
        if (!on || front->arr_x16x30_hovered[row][i]) return;
        float wave = 0.5f - 0.5f * std::cos((GetTickCount() % 2400) / 2400.0f * 6.2832f);
        char level = (char) (2 + (int) (wave * 3.99f));      // the renderer takes 1 off: its layers 1/4 to 4/4
        dk2::g_btnSoundLoaded_73E9A0_x30[i] = 0;
        if (dk2::g_buttonHighlight_x30[i] < level) dk2::g_buttonHighlight_x30[i] = level;
    }

    // ---- the main menu ----
    int __cdecl mainDriver(dk2::CButton *, dk2::CFrontEndComponent *front) {
        patch::menu_voice::menuShown();
        static DWORD read = 0;
        if (GetTickCount() - read > 400 || !read) { readProgress(); read = GetTickCount() | 1; }
        dk2::CButton *fresh = entry(front, WIN_MAIN, ID_CAMPAIGN), *more = entry(front, WIN_MAIN, ID_CONTINUE);
        if (!fresh || !more) return 0;
        fresh->f5D_isVisible = g_fresh;                      // one of the two, on the same spot
        more->f5D_isVisible = !g_fresh;
        front->arr_x16x30_hovered[ROW_MAIN][g_fresh ? 7 : 6] = 0;
        glow(front, ROW_MAIN, g_fresh ? 6 : 7, !g_won);
        return 1;
    }

    void act(int window, int action, dk2::CFrontEndComponent *front) {      // the game's own handler; 0xFF: we checked the click
        dk2::CButton_handleLeftClick_538000(window, 0xFF0000 | action, front);
    }

    void __cdecl clickQuit(uint32_t arg1, uint32_t arg2, dk2::CFrontEndComponent *front) {       // the box that asks "are you sure" opens as before
        if (front->arr_x16x30_hovered[ROW_MAIN][HIWORD(arg2)]) patch::menu_voice::quitPressed();
        dk2::CButton_handleLeftClick_538000(arg1, arg2, front);
    }

    void __cdecl clickCampaign(uint32_t, uint32_t, dk2::CFrontEndComponent *front) {
        if (!front->arr_x16x30_hovered[ROW_MAIN][6] && !front->arr_x16x30_hovered[ROW_MAIN][7]) return;
        readProgress();
        act(WIN_MAIN, g_fresh ? NEW_CAMPAIGN : CONTINUE_CAMPAIGN, front);
    }

    // ---- the question ----
    int g_wanted = 0;                                        // what was clicked: the action to carry on with
    DWORD g_opened = 0;

    void __cdecl clickOther(uint32_t arg1, uint32_t arg2, dk2::CFrontEndComponent *front) {      // Skirmish, My Pet Dungeon
        readProgress();
        int window = LOWORD(arg1), row = window == WIN_MAIN ? ROW_MAIN : 5;
        if (!g_fresh || asked() || !front->arr_x16x30_hovered[row][HIWORD(arg2)]) return dk2::CButton_handleLeftClick_538000(arg1, arg2, front);
        g_wanted = LOWORD(arg2);
        g_opened = GetTickCount();
        dk2::changeGui(0, window, front);
        std::memset(front->arr_x16x30_hovered, 0, sizeof(front->arr_x16x30_hovered));
        dk2::changeGui(1, WIN_ASK, front);
    }
    void __cdecl clickAnswer(uint32_t campaign, uint32_t, dk2::CFrontEndComponent *front) {
        if (!front->arr_x16x30_hovered[ROW_ASK][campaign ? 0 : 1]) return;
        setAsked();
        act(WIN_ASK, campaign ? NEW_CAMPAIGN : g_wanted, front);
    }

    // The page on the menu's 2560x1920 grid. Molynx (his hand held out to the right) stands left of the box.
    constexpr int BOX_X = 1180, BOX_Y = 580, BOX_W = 1120, BOX_H = 550, FEET = 1790, TALL = 1290, PAD = 60, ENTRIES = 180;
    constexpr int TIP_X = 1000, TIP_Y = 668;                 // where the box's point ends: beside his mouth

    dk2::AABB scaled(dk2::CFrontEndComponent *front, int x0, int y0, int x1, int y1) {
        dk2::AABB tmp, b{x0, y0, x1, y1};
        return *front->cgui_manager.scaleAabb_2560_1920(&tmp, &b);
    }

    struct Picture { std::vector<uint32_t> px, shown; int w = 0, h = 0; };
    Picture g_molynx, g_box;
    dk2::MySurface g_file;                                   // Data/FrontEnd/Helper, as it was read
    int g_fileState = 0;

    void draw(dk2::CFrontEndComponent *front, Picture &p, int x, int y, int alpha) {
        if (p.w < 1 || p.h < 1) return;
        const uint32_t *px = p.px.data();
        if (alpha < 255) {
            p.shown.resize(p.px.size());
            for (size_t i = 0; i < p.px.size(); i++) p.shown[i] = (p.px[i] & 0xFFFFFF) | (((p.px[i] >> 24) * alpha / 255) << 24);
            px = p.shown.data();
        }
        dk2::MySurface s = g_file;                           // the same kind of picture: 32 bits with alpha
        s.lpSurface = (void *) px;
        s.size.w = p.w; s.size.h = p.h;
        s.lPitch = p.w * 4;
        dk2::AABB part{x < 0 ? -x : 0, y < 0 ? -y : 0, p.w, p.h};
        int right = (int) front->surf65_btnRenderOut.size.w - x, bottom = (int) front->surf65_btnRenderOut.size.h - y, st = 0;
        if (right < part.maxX) part.maxX = right;
        if (bottom < part.maxY) part.maxY = bottom;
        if (part.maxX <= part.minX || part.maxY <= part.minY) return;
        dk2::MySurface_static_copy(&st, &front->surf65_btnRenderOut, x < 0 ? 0 : x, y < 0 ? 0 : y, &s, &part, 0);
    }

    bool loadMolynx(int h) {
        if (!g_fileState) {
            int st = -1;
            dk2::readSurfFromFile(&st, &g_file, &dk2::g_confSurfDesc, &dk2::MyResources_instance.frontEndFileMan, "Helper", dk2::getResourceExtensionFlags());
            bool ok = st >= 0 && g_file.lpSurface && g_file.desc.dwRGBBitCount == 32 && !g_file.desc.isBytePerPixel
                      && (uint32_t) g_file.desc.dwRGBAlphaBitMask == 0xFF000000u && (int) g_file.size.w > 0 && g_file.lPitch >= (int) g_file.size.w * 4;
            g_fileState = ok ? 1 : -1;
            if (!ok) mc::log("campaign first: Data/FrontEnd/Helper could not be used (%d)", st);
        }
        if (g_fileState < 0) return false;
        if (g_molynx.h != h) {
            int w = h * (int) g_file.size.w / (int) g_file.size.h;
            g_molynx.px.resize((size_t) w * h);
            soles_logo::resample((const uint8_t *) g_file.lpSurface, (int) g_file.size.w, (int) g_file.size.h, (int) g_file.lPitch, g_molynx.px.data(), w, h);
            g_molynx.w = w; g_molynx.h = h;
        }
        return true;
    }

    // distance to the speech box's edge, below 0 inside: a box with its corners cut, and the point towards the mouth
    float edge(float x, float y, float x0, float y0, float x1, float y1, float cut, float tx, float ty, float half) {
        float dx = std::max(x0 - x, x - x1), dy = std::max(y0 - y, y - y1);
        float corner = (std::max(dx, -1e6f) + std::max(dy, -1e6f) + cut) * 0.7071f;
        float box = dx > 0 && dy > 0 ? std::hypot(dx, dy) : std::max(dx, dy);
        box = std::max(box, corner);
        // the point: a triangle (tip, two spots inside the box)
        float bx = x0 + cut, a[3][2] = {{tx, ty}, {bx, ty + half * 0.4f}, {bx, ty + half * 2.4f}}, d = -1e6f;
        for (int i = 0; i < 3; i++) {
            float ex = a[(i + 1) % 3][0] - a[i][0], ey = a[(i + 1) % 3][1] - a[i][1], l = std::hypot(ex, ey);
            d = std::max(d, ((x - a[i][0]) * ey - (y - a[i][1]) * ex) / l);
        }
        return std::min(box, d);
    }

    void makeBox(int w, int h, float k, float x0, float tipX, float tipY) {      // k: pixels for one of the 480 lines
        if (g_box.w == w && g_box.h == h) return;
        g_box.w = w; g_box.h = h;
        g_box.px.assign((size_t) w * h, 0);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            float d = edge(x + .5f, y + .5f, x0 + k, k, w - k, h - k, 7 * k, tipX + k, tipY, 11 * k);
            float cover = std::clamp(.5f - d, 0.f, 1.f);
            if (cover <= 0) continue;
            float t = (float) y / h, in = -d / k;            // stone, darker below, in a bronze edge with a red glow inside it
            float r = 38 - 16 * t, g = 26 - 12 * t, b = 24 - 11 * t, a = 236;
            float red = std::exp(-in * .42f) * 70;
            r += red; g += red * .16f; b += red * .10f;
            float rim = std::clamp((1.5f - in) * k + .5f, 0.f, 1.f), lit = 1.12f - .5f * t;
            r += (188 * lit - r) * rim; g += (134 * lit - g) * rim; b += (62 * lit - b) * rim; a += (255 - a) * rim;
            float dark = std::clamp((.45f - in) * k + .5f, 0.f, 1.f) * .75f;
            r *= 1 - dark; g *= 1 - dark; b *= 1 - dark;
            auto c = [](float v) { return (uint32_t) std::clamp(v, 0.f, 255.f); };
            g_box.px[(size_t) y * w + x] = c(a * cover) << 24 | c(r) << 16 | c(g) << 8 | c(b);
        }
    }

    typedef int *(__thiscall *text_fn)(void *self, int *st, dk2::AABB *area, uint8_t *str, dk2::FontObj *font, uint32_t *opt);
    int paragraph(dk2::AABB r, uint8_t *text, dk2::FontObj *font, bool show) {
        alignas(4) uint8_t writer[0x80];
        int st = 0, used[4] = {0, 0, 0, 0};
        ((void *(__thiscall *)(void *)) 0x0062C8F0)(writer);
        ((text_fn) (show ? 0x0062CAE0 : 0x0062CD80))(writer, &st, &r, text, font, (uint32_t *) used);
        ((int (__thiscall *)(void *)) 0x0062C9B0)(writer);
        return used[3] - used[1];
    }
    dk2::AABB questionArea(dk2::CFrontEndComponent *front) {
        return scaled(front, BOX_X + PAD, BOX_Y + PAD, BOX_X + BOX_W - PAD, BOX_Y + BOX_H - ENTRIES);
    }
    int g_font = 6;                                          // the game's number for it, 2 (12 points) to 9 (36 points)
    dk2::FontObj *fontNumber(int n) {
        dk2::FontObj *const fonts[] = {&dk2::g_FontObj2_instance, &dk2::g_FontObj3_instance, &dk2::g_FontObj4_instance, &dk2::g_FontObj5_instance,
                                       &dk2::g_FontObj6_instance, &dk2::g_FontObj7_instance, &dk2::g_FontObj8_instance, &dk2::g_FontObj9_instance};
        return fonts[n - 2];
    }
    void pickFont(dk2::CFrontEndComponent *front) {          // the biggest of the menu's fonts that suits the screen and fits
        const int points[] = {12, 14, 16, 18, 20, 24, 28, 36};
        float k = std::min((int) front->cgui_manager.width / 640.0f, (int) front->cgui_manager.height / 480.0f);
        dk2::AABB r = questionArea(front);
        for (g_font = 9; g_font > 2; g_font--)
            if (fontNumber(g_font)->font && points[g_font - 2] <= 15 * k && paragraph(r, mb(QUESTION), fontNumber(g_font), false) <= r.maxY - r.minY) return;
    }
    void question(dk2::CFrontEndComponent *front) {
        dk2::AABB r = questionArea(front);
        dk2::FontObj *font = fontNumber(g_font);
        r.minY += std::max(0, (r.maxY - r.minY - paragraph(r, mb(QUESTION), font, false)) / 2);
        dk2::Bgraf old = font->color, ivory{196, 224, 240, 255, 0};
        int st = 0;
        font->setColor(&st, &ivory);
        paragraph(r, mb(QUESTION), font, true);
        font->setColor(&st, &old);
    }

    int __cdecl askDriver(dk2::CButton *, dk2::CFrontEndComponent *front) {
        if (!front->f6709) { pickFont(front); front->bakeButton(WIN_ASK, ROW_ASK, g_font); front->f6709 = 1; }
        float t = (GetTickCount() - g_opened) / 1000.0f, in = std::clamp(t / .38f, 0.f, 1.f), out = 1 - (1 - in) * (1 - in) * (1 - in);
        int fade = (int) (255 * std::clamp((t - .30f) / .16f, 0.f, 1.f));
        dk2::AABB s = scaled(front, TIP_X, FEET - TALL, BOX_X, FEET), b = scaled(front, TIP_X, BOX_Y, BOX_X + BOX_W, BOX_Y + BOX_H);
        bool picture = loadMolynx(s.maxY - s.minY);
        if (picture) {
            int x = s.maxX - g_molynx.w - (int) front->cgui_manager.height / 200;                  // his claws just before the box
            draw(front, g_molynx, x - (int) ((1 - out) * (x + g_molynx.w)), s.minY, 255);
            float k = (int) front->cgui_manager.height / 480.0f;
            dk2::AABB tip = scaled(front, TIP_X, TIP_Y, BOX_X, BOX_Y);
            makeBox(b.maxX - b.minX, b.maxY - b.minY, k, (float) (s.maxX - b.minX), 0, (float) (tip.minY - b.minY));
            draw(front, g_box, b.minX, b.minY, fade);
        }
        bool open = fade == 255 || !picture;
        for (uint32_t id : {ID_ASK_CAMPAIGN, ID_ASK_CARRY_ON}) if (dk2::CButton *e = entry(front, WIN_ASK, id)) e->f5D_isVisible = open;
        if (open) { question(front); glow(front, ROW_ASK, 0, true); }
        return 1;
    }

    // ---- the menu's windows ----
    std::vector<dk2::ButtonCfg> g_main, g_single, g_ask;
    dk2::ButtonCfg g_like{};                                 // the game's "Single Player Game" entry: kind, renderer, sizes

    dk2::ButtonCfg makeEntry(uint32_t id, void *click, uint32_t arg1, int x, int y, int w, int h, uint32_t text, int i, int row) {
        dk2::ButtonCfg c = g_like;
        c.idx = id; c.leftClickHandler = click; c.clickHandler_arg1 = arg1; c.clickHandler_arg2 = 0;
        c.x = (int16_t) x; c.y = (int16_t) y; c.w = c.width = (uint16_t) w; c.h = c.height = (uint16_t) h;
        c.textId = text; c.p_idxLow = (uint32_t) i; c.idxHigh = (uint32_t) MAKELONG(2, row);
        return c;
    }
    dk2::ButtonCfg makeDriver(uint32_t id, void *render) {
        dk2::ButtonCfg c{};
        c.kind = BT_CTextBox; c.idx = id; c.renderFun = render;
        c.w = 2560; c.h = 1920;
        return c;
    }
    std::vector<dk2::ButtonCfg> copyOf(const dk2::ButtonCfg *list, dk2::ButtonCfg &end) {
        std::vector<dk2::ButtonCfg> v;
        for (; list->idx != 0xFFFFFFFFu && v.size() < 60; list++) v.push_back(*list);
        end = *list;
        return v;
    }
}

dk2::WindowCfg **patch::campaign_first::layout(dk2::WindowCfg **windows) {
    static std::vector<dk2::WindowCfg *> list;
    static dk2::WindowCfg page{};
    if (!list.empty()) return list.data();
    if (!g_texts) return windows;
    dk2::WindowCfg *menu = nullptr, *single = nullptr, *last = nullptr;
    for (dk2::WindowCfg **w = windows; ; w++) {
        if ((*w)->idx == WIN_MAIN) menu = *w;
        if ((*w)->idx == WIN_SINGLE) single = *w;
        if ((*w)->idx == -1) { last = *w; break; }
        list.push_back(*w);
    }
    if (!menu || !single) { list.clear(); mc::log("campaign first: NOT added, the menu's pages were not found"); return windows; }

    dk2::ButtonCfg end{};
    g_main = copyOf(menu->pButtonCfg_list, end);
    // four rows where three were, closer together: the logo above stays where it is, and so does the bright window below
    struct Row { uint32_t id; int y; };
    constexpr int TOP = 516, STEP = 124;
    for (dk2::ButtonCfg &b : g_main)
        for (Row r : {Row{1, TOP + STEP}, Row{2, TOP + 2 * STEP}, Row{10, TOP + 3 * STEP}}) if (b.kind == BT_CClickButton && b.idx == r.id) {
            b.y = (int16_t) r.y;
            b.h = b.height = STEP;
            if (b.idx == 1) g_like = b;
            if (b.idx == 10) b.leftClickHandler = (void *) clickOther;
        }
    for (dk2::ButtonCfg &b : g_main) if (b.kind == BT_CClickButton && b.idx == 5) b.leftClickHandler = (void *) clickQuit;
    g_main.insert(g_main.begin(), makeDriver(ID_MAIN_DRIVER, (void *) mainDriver));
    g_main.push_back(makeEntry(ID_CAMPAIGN, (void *) clickCampaign, 0, g_like.x, TOP, g_like.w, g_like.h, TEXT_CAMPAIGN, 6, ROW_MAIN));
    g_main.push_back(makeEntry(ID_CONTINUE, (void *) clickCampaign, 0, g_like.x, TOP, g_like.w, g_like.h, TEXT_CONTINUE, 7, ROW_MAIN));
    g_main.push_back(end);
    menu->pButtonCfg_list = g_main.data();

    g_single = copyOf(single->pButtonCfg_list, end);
    for (dk2::ButtonCfg &b : g_single) if (b.kind == BT_CClickButton && b.idx == 8) b.leftClickHandler = (void *) clickOther;
    g_single.push_back(end);
    single->pButtonCfg_list = g_single.data();

    int half = BOX_W / 2, y = BOX_Y + BOX_H - ENTRIES - 10;
    g_ask = {makeDriver(ID_ASK_DRIVER, (void *) askDriver),
             makeEntry(ID_ASK_CAMPAIGN, (void *) clickAnswer, 1, BOX_X, y, half, 160, TEXT_CAMPAIGN, 0, ROW_ASK),
             makeEntry(ID_ASK_CARRY_ON, (void *) clickAnswer, 0, BOX_X + half, y, half, 160, TEXT_CARRY_ON, 1, ROW_ASK), end};
    page = *single;
    page.idx = WIN_ASK;
    page.pButtonCfg_list = g_ask.data();
    page.isCurrent = 0;
    list.push_back(&page);
    list.push_back(last);
    mc::log("campaign first: ready");
    return list.data();
}

void patch::campaign_first::init() {
    // the menu asks for its texts here (0x00553A60): ours have numbers of their own, above the game's
    uint8_t *p = (uint8_t *) 0x00553A60;
    static const uint8_t before[] = {0x8B, 0x44, 0x24, 0x04, 0x8B, 0x0D, 0x50, 0x15, 0x74, 0x00, 0x50, 0xE8};
    DWORD old;
    if (std::memcmp(p, before, sizeof(before)) != 0 || !VirtualProtect(p, 5, PAGE_EXECUTE_READWRITE, &old)) {
        mc::log("campaign first: NOT patched, 00553A60 differs from the game's 1.70 bytes");
        return;
    }
    p[0] = 0xE9;
    *(uint32_t *) (p + 1) = (uint32_t) ((uintptr_t) menuText - ((uintptr_t) p + 5));
    VirtualProtect(p, 5, old, &old);
    FlushInstructionCache(GetCurrentProcess(), p, 5);
    g_texts = true;
}
