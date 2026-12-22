// Runs the menu look on a raw BGRX picture: menu_grade_tool in.raw out.raw W H x0 y0 x1 y1 strength seconds
// g++ -std=c++20 -O2 -msse2 -I flame_patch/src tests/engine/menu_grade_tool.cpp -o menu_grade_tool
#include "patches/menu_grade.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
int main(int c, char **v) {
    if (c < 11) return 1;
    int W = atoi(v[3]), H = atoi(v[4]), x0 = atoi(v[5]), y0 = atoi(v[6]), x1 = atoi(v[7]), y1 = atoi(v[8]);
    std::vector<uint8_t> in((size_t) W * H * 4), px;
    FILE *f = fopen(v[1], "rb"); if (!f || fread(in.data(), 1, in.size(), f) != in.size()) return 2; fclose(f);
    soles_menu::Grade g; double ms = 0;
    for (int i = 0; i < 24; i++) {                       // the glow follows the picture one frame behind
        px = in; auto a = std::chrono::steady_clock::now();
        g.apply(px.data() + ((size_t) y0 * W + x0) * 4, W * 4, x1 - x0, y1 - y0, (float) atof(v[9]), (float) atof(v[9]), (float) atof(v[10]) + i * 0.016f);
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    }
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++)
        if (x < x0 || x >= x1 || y < y0 || y >= y1) for (int k = 0; k < 4; k++)
            if (px[((size_t) y * W + x) * 4 + k] != in[((size_t) y * W + x) * 4 + k]) { puts("wrote outside the picture"); return 3; }
    printf("%.2f ms a frame\n", ms / 24);
    f = fopen(v[2], "wb"); fwrite(px.data(), 1, px.size(), f); fclose(f);
}
