// Prints the Portal tooltip suffix that portal_lures_text.h builds for a keeper state (for the preview image).
// stdin: "K gold mana" then "R roomtype tiles lure name..." lines, "O type count" lines, "C type n v k ... name..." lines.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <sstream>
#include <iostream>
#include "patches/portal_lures_text.h"
namespace lt = portal_lures_text;
int main() {
    static lt::Keeper k; memset(&k, 0, sizeof(k));
    static std::wstring cn[256], rn[256]; lt::Names names; memset(&names, 0, sizeof(names));
    std::vector<lt::Result> rs; std::string line; size_t room = 300;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line); std::string tag; in >> tag;
        auto rest = [&]() { std::string s; std::getline(in, s); if (!s.empty() && s[0] == ' ') s.erase(0, 1); return std::wstring(s.begin(), s.end()); };
        if (tag == "K") in >> k.gold >> k.mana >> room;
        else if (tag == "R") { int r, t, l; in >> r >> t >> l; k.tiles[r] += t; k.lure[r] += l; rn[r] = rest(); names.room[r] = rn[r].c_str(); }
        else if (tag == "O") { int t, c; in >> t >> c; k.owned[t] += c; }
        else if (tag == "C") {
            int t, n; in >> t >> n; lt::Entry e[8];
            for (int i = 0; i < n; ++i) { int v, kd; in >> v >> kd; e[i] = {(uint16_t) v, (uint8_t) kd}; }
            cn[t] = rest(); names.creature[t] = cn[t].c_str();
            rs.push_back(lt::evaluate((uint8_t) t, e, n, k));
        }
    }
    std::wstring s = lt::tooltipSuffix(rs.data(), (int) rs.size(), names, room);
    printf("%ls\n", s.c_str());
}
