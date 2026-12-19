// Runs portal_lures_text.h's lairNextToWater on maps read through the game's own tile code (see emulate_water.py).
// A case: W H water owner, then W*H "terrain roomType owner" (row by row), then n and n "x y" Lair tiles.
// Prints 1 or 0.
#include <cstdio>
#include <utility>
#include <vector>
#include "patches/portal_lures_text.h"
namespace lt = portal_lures_text;
int main() {
    int W, H, water, owner;
    while (scanf("%d %d %d %d", &W, &H, &water, &owner) == 4) {
        std::vector<lt::TileView> map(W * H);
        for (auto &t : map) { int a, b, c; if (scanf("%d %d %d", &a, &b, &c) != 3) return 2; t = {true, (uint8_t) a, (uint8_t) b, (uint16_t) c}; }
        int n; if (scanf("%d", &n) != 1) return 2;
        std::vector<std::pair<int, int>> tiles(n);
        for (auto &p : tiles) if (scanf("%d %d", &p.first, &p.second) != 2) return 2;
        auto at = [&](int x, int y) -> lt::TileView {
            if (x < 0 || y < 0 || x >= W || y >= H) return {false, 0, 0, 0};
            return map[y * W + x];
        };
        printf("%d\n", lt::lairNextToWater(tiles, (uint16_t) owner, (uint8_t) water, at) ? 1 : 0);
    }
    return 0;
}
