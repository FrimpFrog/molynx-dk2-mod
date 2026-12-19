// Runs portal_lures_text.h (the very header the game build uses) on cases from stdin; see emulate_check.py.
// A case: type n [value kind]*n gold mana nt [room tiles]*nt nl [room lure]*nl no [type owned]*no
// Prints: entriesHold lured needCount
#include <cstdio>
#include <cstring>
#include "patches/portal_lures_text.h"
namespace lt = portal_lures_text;
int main() {
    int type, n;
    while (scanf("%d %d", &type, &n) == 2) {
        lt::Entry e[lt::MAX_ENTRIES];
        for (int i = 0; i < n; ++i) { int v, k; scanf("%d %d", &v, &k); e[i] = {(uint16_t) v, (uint8_t) k}; }
        static lt::Keeper kp; memset(&kp, 0, sizeof(kp));
        scanf("%d %d", &kp.gold, &kp.mana);
        int c, a, b;
        scanf("%d", &c); while (c--) { scanf("%d %d", &a, &b); kp.tiles[a] += b; }
        scanf("%d", &c); while (c--) { scanf("%d %d", &a, &b); kp.lure[a] += b; }
        scanf("%d", &c); while (c--) { scanf("%d %d", &a, &b); kp.owned[a] += b; }
        lt::Result r = lt::evaluate((uint8_t) type, e, n, kp);
        printf("%d %d %d\n", r.entriesHold ? 1 : 0, r.lured() ? 1 : 0, r.needCount);
    }
    return 0;
}
