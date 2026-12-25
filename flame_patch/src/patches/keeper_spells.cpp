//
// Molynx mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
//
// Keeper spells Bribe (KeeperSpells id 12) and Resurrect (id 15), DKII.EXE 1.70 run by Flame f6e2a3d.
// Every address was read in the game's disassembly; every write checks the game's own bytes first
// and logs "NOT patched" to flame\molynx.log if they differ, so another game build is left alone.
// Without the mod's KeeperSpells data (ids 12 and 15) nothing here ever triggers.
//
// Bribe     Target: one hero (a creature of the Good player) in reach of the cast rule (own land).
//           Cost: 200 x level^2 GOLD x (1 + heroes this keeper has already bought on this level), paid only when the
//           bribe works, never any mana (the record's mana is 0). Coins spill from the hero as he is paid.
//           The hero changes owner for good through the game's own conversion (the Mesmerise shot's
//           process, shot process type 24 -> CCreature::fun_48D050), the Turncoat shot and effect play.
//           Shares its cooldown with Turncoat (both validators look at the other's last cast).
//           At most one Bribe per hero party (CCreature party id +0x417; a hero with no party is not limited). Not on creatures with
//           the record flag IMMUNE_TO_TURNCOAT (0x200: the lords/princes and bosses).
// Resurrect Target: a creature corpse on the clicked tile of the keeper's own land (cast rule 1).
//           The corpse becomes a creature of the keeper: same type and level, at full health, with a
//           green flash. Not heroes (record flag IS_GOOD 0x100), not lord corpses (0x200), not a
//           corpse an Imp is carrying. Mana and cooldown are the record's (data).
// Availability: new spells are hidden (state 1) in every existing map. Whenever the game sets a
//           keeper's spell state for Turncoat (7), the same state is set for Bribe (12); for Heal (10),
//           for Resurrect (15). So a keeper who has Turncoat has Bribe, one who has Heal has Resurrect.
// AI keepers never cast either (the AI chooses spells by fixed ids; it never asks for 12 or 15).
//
// Hooks (address: expected bytes -> new bytes)
//   0x004BC056 0x0050361D 0x0050E57F   E8 rel32 call CPlayer::sub_4BBA40 (cast on a creature: execute,
//                                      AI, UI check) -> creatureValidator
//   0x0050365F 0x0050E54F              E8 rel32 call CPlayer::sub_4BB8A0 (cast on land: AI, UI check) -> landValidator
//   0x004BBDDE                         the same call inside the cast (0x004BBD30) -> castLandValidator (also notes the mana paid)
//   0x004E138A 0x004E167A 0x00505C6E 0x0050C678 0x0050CB46 0x00519045 0x0051CB5E
//                                      E8 rel32 call CPlayer::sub_4BAF40 (set spell state) -> setState
//   0x00509B53 0x00513A5C              E8 rel32 call MyCreatureCollection::createCreatures (0x004B5A10, thiscall, 1 stack arg):
//                                      runs once for every new world (CWorld::create_objects, a new or loaded level; the
//                                      editor's load_level) -> createCreaturesHook: forgets the bribed parties, the shots
//                                      already processed and the mana paid. This is the level-start event; the world pointer
//                                      is not used (the allocator can hand out the same address again).
//   0x0069E92D   shot process type 13 (Turncoat, 0x004AE550)    -> shotTurncoat
//   0x0069E982   shot process type 18 (Raise Dead, 0x004AE880)  -> shotRaiseDead
//   0x0069E9E8   shot process type 24 (0x004AEE50): only read, never written
//   0x004AB281   E8 rel32 call CShot::fun_4AD730 (event 0x40, the shot's first tick) -> shotFirstTick. The Raise Dead shot's
//                record only runs its process on event 4, "the shot touched something", and its collision test only finds a
//                body right under the shot. A Resurrect cast beside the body (allowed: 1.5 tiles) therefore took the mana and
//                did nothing. Resurrect now does its work on the first tick, wherever the click was.
//

#include <Windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "patches/keeper_spells.h"
#include "patches/molynx_creatures.h"

namespace {
    namespace mc = patch::molynx_creatures;

    // ------------------------------------------------------------------ ids and tuning
    constexpr uint8_t SP_TURNCOAT = 7, SP_HEAL = 10, SP_BRIBE = 12, SP_RESURRECT = 15;   // KeeperSpells ids
    constexpr uint32_t BRIBE_MARK = 1;          // shotData2 of Bribe's record (Turncoat shot 31, process type 13)
    constexpr uint8_t PROCESS_RAISE_DEAD = 18;
    constexpr uint32_t RESURRECT_MARK = 1;      // shotData2 of Resurrect's record (Raise Dead shot 40, type 18)
    constexpr int32_t BRIBE_GOLD_PER_LEVEL_SQ = 200;
    constexpr uint32_t EFFECT_BRIBE_COINS = 32;  // Effects: "Gold From Hand"
    constexpr uint32_t EFFECT_RESURRECT = 187;  // Effects: "Special Resurrect Creature"

    // ------------------------------------------------------------------ layouts
    enum : uint32_t {
        // things
        TAG = 0x04, NEXT = 0x08 /*u16, creature collection list*/, THING_NEXT = 0x0C /*u16 chain on a tile*/, THING_TYPE = 0x12 /*0 creature, 6 dead body*/,
        POS = 0x1A /*3 x i32 (bodies and creatures)*/, OWNER = 0x28 /*u16*/,
        // creature
        RECORD = 0x370, PARTY = 0x417 /*u8, 0xFF = none*/, FLAGS1 = 0x3E6, LEVEL = 0x403 /*u8*/,
        // creature record
        REC_FLAGS = 0x686,
        // dead body
        BODY_TYPE = 0x128 /*u8*/, BODY_LEVEL = 0x12D /*u8*/,
        // shot
        SHOT_OWNER = 0x28 /*u16*/, SHOT_POS = 0x131 /*3 x i32*/, SHOT_DATA2 = 0x141 /*u32*/, SHOT_TARGET = 0x147 /*u16*/, SHOT_RECORD = 0x125 /*ptr*/, SHOT_REC_PROCESS = 0x6C /*u8, in that record*/, SHOT_AGE = 0x12D /*u32, ++ at the start of every CShot::tick (0x004AB180)*/,
        // CPlayer
        PLAYER_TAG = 0x04, PLAYER_MONEY = 0x7E /*i32*/, PLAYER_MANA_SPENT = 0x10F2 /*i32, += cost at cast*/,
        // per-player spell info (stride 0x11): +5 last cast tick
        INFO_LAST_CAST = 0x05,
        // runtime keeper spell (CWorld vtable +0x110): recharge ticks
        SPELL_RECHARGE = 0x3E, SPELL_MANA_COST = 0x58 /*i32, read by 0x004BBD72*/,
    };
    constexpr uint32_t F1_IN_HAND = 0x1, F1_POSSESSED = 0x80, F1_LEAVING = 0x4000, F1_DYING = 0x200000;
    constexpr uint32_t RF_IS_GOOD = 0x100, RF_IMMUNE_TO_TURNCOAT = 0x200;   // creature record flags (+0x686)

    // ------------------------------------------------------------------ the game's functions
    typedef uint32_t (__thiscall *game_tick_fn)(void *world);                                        // 0x00517490
    typedef int (__thiscall *shot_event_fn)(uint8_t *shot, uint32_t event);                          // 0x004AD730
    typedef int (__thiscall *validate_creature_fn)(void *player, uint32_t spell, uint32_t target, uint32_t flags); // 0x004BBA40
    typedef int (__thiscall *validate_land_fn)(void *player, uint32_t spell, int32_t *pos, uint32_t flags);        // 0x004BB8A0
    typedef void (__thiscall *set_state_fn)(void *player, uint32_t spell, uint32_t state);           // 0x004BAF40
    typedef uint8_t *(__thiscall *spell_info_fn)(void *player, uint32_t spell);                      // 0x004BB010
    typedef int (__thiscall *spell_exists_fn)(void *cworld, uint32_t spell);                         // CWorld vtable +0x10C
    typedef uint8_t *(__thiscall *spell_rec_fn)(void *cworld, uint32_t spell);                       // CWorld vtable +0x110
    typedef uint8_t *(__thiscall *creature_rec_fn)(void *world, uint32_t type);                      // CWorld vtable +0xC0
    typedef uint8_t *(__thiscall *tile_at_fn)(void *world, int32_t *pos);                            // CWorld vtable +0x1D4
    typedef int (__thiscall *create2_fn)(void *coll, uint32_t type, uint32_t owner, int32_t *pos, void **out); // 0x004B78D0
    typedef uint32_t (__thiscall *level_up_fn)(void *c);                                             // 0x0048B120
    typedef void (__thiscall *cur_state_fn)(void *c, uint32_t state);                                // 0x0048AD30
    typedef void (__thiscall *c_fun_48fd70_fn)(void *c, uint32_t *arg);                              // 0x0048FD70
    typedef uint32_t (__thiscall *set_seen_fn)(void *player, uint32_t type);                         // 0x004C04A0
    typedef int (__thiscall *add_mana_fn)(void *player, int32_t amount);                             // 0x004C19C0, ret 4
    typedef int (__thiscall *money_fn)(void *player, int32_t amount, uint32_t a, uint32_t b, uint32_t c); // 0x004BA420
    typedef int (__thiscall *effect_fn)(void *world, uint32_t effect, uint32_t owner, int32_t *pos, uint16_t *facing, uint32_t *out); // vtable +0x38C
    typedef int (__thiscall *thing_bool_fn)(void *thing);                                            // vtable +0x74
    typedef void (__thiscall *thing_void_fn)(void *thing);                                           // vtable +0x20 (destroy)
    typedef int (__thiscall *shot_fn)(uint8_t *shot);                                                // shot process functions

    void **const g_pWorld = (void **) 0x006E5050;
    void **const g_pCWorld = (void **) 0x006E5054;
    uint8_t *const g_sceneObjectsPresent = (uint8_t *) 0x006ED540;   // [4096]
    uint8_t **const g_sceneObjects = (uint8_t **) 0x006EE540;        // [4096]
    uint16_t goodPlayer() { return *(uint16_t *) 0x006F254C; }

    template<class T> T &at(uint8_t *p, uint32_t off) { return *(T *) (p + off); }
    void **vtable(void *obj) { return *(void ***) obj; }
    void *world() { return *g_pWorld; }
    uint32_t gameTick() { void *w = *g_pCWorld; return w ? ((game_tick_fn) 0x00517490)(w) : 0; }

    uint8_t *thingByTag(uint32_t tag) {
        tag &= 0xFFFF;
        return (tag && tag < 4096 && g_sceneObjectsPresent[tag]) ? g_sceneObjects[tag] : nullptr;
    }
    uint8_t *creatureByTag(uint32_t tag) {
        uint8_t *t = thingByTag(tag);
        return (t && at<uint32_t>(t, THING_TYPE) == 0) ? t : nullptr;
    }
    uint8_t *creatureRecord(uint32_t type) {
        void *w = world();
        return w ? ((creature_rec_fn) vtable(w)[0xC0 / 4])(w, type) : nullptr;
    }
    uint8_t *spellRecord(uint32_t id) {
        void *w = *g_pCWorld;
        if (!w || !((spell_exists_fn) vtable(w)[0x10C / 4])(w, id)) return nullptr;   // no such spell in the data
        return ((spell_rec_fn) vtable(w)[0x110 / 4])(w, id);
    }
    uint8_t *tileAt(int32_t *pos) {
        void *w = world();
        return w ? ((tile_at_fn) vtable(w)[0x1D4 / 4])(w, pos) : nullptr;
    }
    int32_t playerMoney(void *player) { return at<int32_t>((uint8_t *) player, PLAYER_MONEY); }

    // -------------------------------------------------------------------------------- logging
    // the UI asks the validators every frame: write a refusal to the log once per spell, target and reason
    void logOnce(uint32_t spell, uint32_t target, const char *why) {
        static uint32_t lastSpell = 0, lastTarget = 0;
        static const char *lastWhy = nullptr;
        if (spell == lastSpell && target == lastTarget && why == lastWhy) return;
        lastSpell = spell; lastTarget = target; lastWhy = why;
        mc::log("keeper spells: spell %u on %u refused: %s", (unsigned) spell, (unsigned) target, why);
    }

    // How the game spends keeper gold (CPlayer::moneyRoom 0x004BA420, ret 0x10, args amount/a/b/c; read in the disassembly):
    //   amount > 0: adds gold. amount < 0 with a == 0 (what the room builder 0x4C5CFD and the trap/door code pass): takes
    //   |amount| out of the keeper's Treasury / heart rooms, removing gold objects (CRoom::sub_4F4510), and each removal calls
    //   moneyRoom(-n, 1, 0, 0) which lowers the counter CPlayer+0x7E. amount < 0 with a != 0: only lowers the counter +0x7E.
    // The treasury walk removes nothing when no room holds gold (counter-only gold, e.g. from a script), so after it the
    // counter is checked and any rest is taken from the counter directly. Returns the gold the counter really lost.
    int32_t treasuryGold(void *player) {
        int32_t sum = 0;
        uint8_t *r = thingByTag(at<uint16_t>((uint8_t *) player, 0x36));
        for (int guard = 0; r && guard < 4096; ++guard) {
            uint8_t k = r[0x18];
            if (k == 1 || (k == 5 && !(r[0x9A] & 1))) sum += at<int32_t>(r, 0x49);
            r = thingByTag(at<uint16_t>(r, 0x08));
        }
        return sum;
    }
    int32_t payGold(void *player, int32_t cost) {
        int32_t counter0 = playerMoney(player), rooms0 = treasuryGold(player);
        int taken = ((money_fn) 0x004BA420)(player, -cost, 0, 0, 0);
        int32_t counter1 = playerMoney(player), rooms1 = treasuryGold(player);
        int32_t rest = cost - (counter0 - counter1);
        if (rest > 0) ((money_fn) 0x004BA420)(player, -rest, 1, 0, 0);
        int32_t counter2 = playerMoney(player);
        at<int32_t>((uint8_t *) player, 0x177) += cost;   // gold spent statistic, as the room builder does
        mc::log("Bribe: gold counter %d -> %d -> %d (treasuries %d -> %d, treasury walk returned %d, %d taken from the counter alone)",
                (int) counter0, (int) counter1, (int) counter2, (int) rooms0, (int) rooms1, taken, (int) (rest > 0 ? rest : 0));
        return counter0 - counter2;
    }

    // -------------------------------------------------------------------------------- Bribe
    // hero parties already bribed once (CCreature +0x417, which the game sets to 0xFF when a creature leaves the Good player,
    // see CCreature::fun_48D050). The list is written ONLY by the Bribe shot (it runs on every client in the same tick, like
    // any game logic). The validators (called by the UI every frame, per client) only read it, so they cannot desync:
    // an entry counts while a creature of the Good player still carries its id. The list is emptied by resetLevelState()
    // when the game builds a new world (createCreaturesHook, see the header). A hero with no party (0xFF) is not limited.
    std::vector<uint8_t> g_bribedParties;

    // does a creature of the Good player still carry this party id? (walks the 8 lists as MyCreatureCollection::tick does)
    bool partyAlive(uint8_t party) {
        void *w = world();
        if (!w) return false;
        uint8_t *coll = (uint8_t *) w + 8;
        for (int list = 0; list < 8; ++list) {
            uint16_t tag = at<uint16_t>(coll, 2 * list);
            for (int guard = 0; tag != 0 && tag < 4096 && guard < 4096; ++guard) {
                uint8_t *c = g_sceneObjects[tag];
                if (!c) break;
                if (at<uint32_t>(c, THING_TYPE) == 0 && at<uint16_t>(c, OWNER) == goodPlayer() && c[PARTY] == party) return true;
                tag = at<uint16_t>(c, NEXT);
            }
        }
        return false;
    }

    // read-only (validators)
    bool partyBribed(uint8_t party) {
        if (party == 0xFF) return false;
        for (uint8_t p : g_bribedParties)
            if (p == party) return partyAlive(p);
        return false;
    }

    // the only writer besides the level reset, called from the shot only: forget the parties that are gone
    void purgeBribedParties() {
        for (size_t i = 0; i < g_bribedParties.size();) {
            if (!partyAlive(g_bribedParties[i])) g_bribedParties.erase(g_bribedParties.begin() + i);
            else ++i;
        }
    }

    // heroes each keeper has bought on this level (by player tag); written only by the Bribe shot, like g_bribedParties
    struct Bought { uint16_t player; int32_t count; };
    std::vector<Bought> g_bought;
    int32_t &boughtBy(void *player) {
        uint16_t tag = at<uint16_t>((uint8_t *) player, PLAYER_TAG);
        for (Bought &b : g_bought)
            if (b.player == tag) return b.count;
        g_bought.push_back({tag, 0});
        return g_bought.back().count;
    }

    int32_t bribeCost(void *player, uint8_t *c) {
        int32_t level = c[LEVEL] ? c[LEVEL] : 1;
        return BRIBE_GOLD_PER_LEVEL_SQ * level * level * (1 + boughtBy(player));
    }

    // null = fine, otherwise why not
    const char *bribeRefusal(void *player, uint8_t *c) {
        if (!c) return "no creature";
        if (at<uint16_t>(c, OWNER) != goodPlayer()) return "not a hero";
        uint8_t *rec = at<uint8_t *>(c, RECORD);
        if (!rec) return "no creature record";
        if (at<uint32_t>(rec, REC_FLAGS) & RF_IMMUNE_TO_TURNCOAT) return "immune (lord or boss)";
        if (at<uint32_t>(c, FLAGS1) & (F1_IN_HAND | F1_POSSESSED | F1_LEAVING | F1_DYING)) return "busy or dying";
        if (partyBribed(c[PARTY])) return "this party was bribed already";
        if (playerMoney(player) < bribeCost(player, c)) return "not enough gold";
        return nullptr;
    }

    // shared cooldown: true when the other spell of the pair was cast less than its recharge ago
    bool otherOnCooldown(void *player, uint32_t other) {
        uint8_t *info = ((spell_info_fn) 0x004BB010)(player, other);
        uint8_t *rec = spellRecord(other);
        if (!info || !rec) return false;
        uint32_t last = at<uint32_t>(info, INFO_LAST_CAST), now = gameTick();
        if (last == 0 || now < last) return false;
        return (int32_t) (now - last) < at<int32_t>(rec, SPELL_RECHARGE);
    }

    // -------------------------------------------------------------------------------- Resurrect
    // null = this body can be raised, otherwise why not
    const char *bodyRefusal(uint8_t *b) {
        if (at<uint32_t>(b, THING_TYPE) != 6) return "not a body";
        // removing a body (vtable +0x20 -> 0x004B2AD0) only empties +0x40; it leaves the lists later in the same tick
        if (at<int32_t>(b, 0x40) <= 0) return "already being removed";
        if (((thing_bool_fn) vtable(b)[0x74 / 4])(b)) return "an Imp is carrying it";
        uint8_t *rec = creatureRecord(b[BODY_TYPE]);
        if (!rec) return "no creature record for its type";
        uint32_t f = at<uint32_t>(rec, REC_FLAGS);
        if (f & RF_IS_GOOD) return "a hero's body";
        if (f & RF_IMMUNE_TO_TURNCOAT) return "a lord's body";
        return nullptr;
    }

    // MyCreatureCollection::createCreature (0x004B7900) refuses at `cmp [coll+0x1E], 0x1C0; jae` (the pool of things)
    constexpr uint32_t POOL_LIMIT = 0x1C0;
    bool poolFull() {
        void *w = world();
        return !w || at<uint32_t>((uint8_t *) w + 8, 0x1E) >= POOL_LIMIT;
    }

    // ---- Resurrect: per-shot guard and the mana this cast really paid
    // CShot::fun_4AD730 (0x004AD730) runs the process function once for EVERY event bit (0x40 first tick, 0x2, 0x8, 0x80, 0x4)
    // that is in the shot record's mask, so the process can run twice for one shot (first call raises the corpse, the second
    // would find none and refund). Every Resurrect shot is therefore handled once: it is remembered by {object, tag, birth tick};
    // birth = game tick - CShot age (+0x12D), constant for the life of the shot, different for a new shot in a reused slot.
    // Entries whose slot no longer holds the object are dropped on the next call.
    struct ShotMark { uint8_t *obj; uint16_t tag; uint32_t birth; };
    std::vector<ShotMark> g_doneShots;

    // true when this shot already ran its Resurrect (success or failure); otherwise records it
    bool shotAlreadyDone(uint8_t *shot) {
        for (size_t i = 0; i < g_doneShots.size();) {
            const ShotMark &m = g_doneShots[i];
            if (m.tag < 4096 && g_sceneObjectsPresent[m.tag] && g_sceneObjects[m.tag] == m.obj) ++i;
            else g_doneShots.erase(g_doneShots.begin() + i);
        }
        ShotMark now{shot, (uint16_t) at<uint32_t>(shot, TAG), gameTick() - at<uint32_t>(shot, SHOT_AGE)};
        for (const ShotMark &m : g_doneShots)
            if (m.obj == now.obj && m.tag == now.tag && m.birth == now.birth) return true;
        for (ShotMark &m : g_doneShots)
            if (m.obj == now.obj && m.tag == now.tag) { m = now; return false; }   // same slot, new shot
        g_doneShots.push_back(now);
        return false;
    }

    // The cast (0x004BBD30) takes mana only when its flag bit 0 is clear; with bit 0 set it skips the validator AND the payment.
    // The validator call inside the cast (0x004BBDDE) is hooked on its own (castLandValidator): when it accepts a Resurrect it
    // records {player tag, tick, cost} = what that cast is about to pay. A refund needs such a record near the shot's birth
    // and gives back exactly its cost, then removes it; a flag-1 cast has none, so it is never refunded.
    // (If the mana check 0x004C1740 right after the validator fails, no shot exists and the record just expires.)
    struct PaidMark { uint16_t player; uint32_t tick; int32_t cost; };
    std::vector<PaidMark> g_paid;

    void notePaid(void *player, uint8_t *rec) {
        uint32_t now = gameTick();
        for (size_t i = 0; i < g_paid.size();) {
            if (g_paid[i].player == at<uint16_t>((uint8_t *) player, PLAYER_TAG) || now - g_paid[i].tick > 64) g_paid.erase(g_paid.begin() + i);
            else ++i;
        }
        g_paid.push_back({at<uint16_t>((uint8_t *) player, PLAYER_TAG), now, at<int32_t>(rec, SPELL_MANA_COST)});
    }

    // the level-start event: nothing from the old world may survive
    void resetLevelState() {
        g_bribedParties.clear();
        g_bought.clear();
        g_doneShots.clear();
        g_paid.clear();
    }

    // World units: 1 tile = 0x1000. A dead creature lies where it fell, which is often next to the tile under the cursor
    // (the cursor is a point on the 3D floor), and a body in a Graveyard is stored in its own slot. So the search is:
    //   1. the things on the clicked tile and its 8 neighbours (the tile's thing chain, as the game's Raise Dead walks it),
    //   2. every body of the neutral player (player +0x12 first body, +0x10 next), which does not depend on the tile chain.
    // The closest raisable body (x/y distance to the click) within 1.5 tiles wins.
    constexpr int32_t BODY_REACH = 0x1800;
    constexpr uint32_t NEUTRAL_BODY_FIRST = 0x12, NEUTRAL_BODY_NEXT = 0x10;

    int64_t dist2(const int32_t *a, const int32_t *b) {
        int64_t dx = (int64_t) a[0] - b[0], dy = (int64_t) a[1] - b[1];
        return dx * dx + dy * dy;
    }

    // best = closest raisable body so far; seen/why = counters for the log
    void considerBody(uint8_t *t, const int32_t *pos, uint8_t *&best, int64_t &bestD, int &bodies, const char *&why) {
        if (!t || at<uint32_t>(t, THING_TYPE) != 6) return;
        ++bodies;
        int64_t d = dist2(pos, (const int32_t *) (t + POS));
        if (d > (int64_t) BODY_REACH * BODY_REACH) return;
        if (const char *r = bodyRefusal(t)) { why = r; return; }
        if (!best || d < bestD) { best = t; bestD = d; }
    }

    uint8_t *findBody(int32_t *pos, char *report = nullptr, size_t reportSize = 0) {
        uint8_t *best = nullptr;
        int64_t bestD = 0;
        int bodies = 0;
        const char *why = nullptr;
        void *w = world();
        int32_t width = w ? at<int32_t>((uint8_t *) w, 0x9E6) : 0, height = w ? at<int32_t>((uint8_t *) w, 0x9EA) : 0;
        for (int dy = -1; w && dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                int32_t tx = (pos[0] >> 12) + dx, ty = (pos[1] >> 12) + dy;
                if (tx < 0 || ty < 0 || tx >= width || ty >= height) continue;
                int32_t p[3] = {tx << 12, ty << 12, pos[2]};
                uint8_t *tile = tileAt(p);
                if (!tile) continue;
                uint8_t *t = thingByTag(at<uint16_t>(tile, 0));
                for (int guard = 0; t && guard < 512; ++guard) {
                    considerBody(t, pos, best, bestD, bodies, why);
                    t = thingByTag(at<uint16_t>(t, THING_NEXT));
                }
            }
        int viaTiles = bodies;
        uint8_t *neutral = thingByTag(*(uint16_t *) 0x006F2548);
        uint8_t *b = neutral ? thingByTag(at<uint16_t>(neutral, NEUTRAL_BODY_FIRST)) : nullptr;
        int all = 0;
        for (int guard = 0; b && guard < 4096; ++guard) {
            ++all;
            considerBody(b, pos, best, bestD, bodies, why);
            b = thingByTag(at<uint16_t>(b, NEUTRAL_BODY_NEXT));
        }
        if (report && reportSize)
            snprintf(report, reportSize, "click tile %d,%d: %d bodies in the 3x3 tiles, %d bodies in the world, nearest raisable %s%s%s",
                     (int) (pos[0] >> 12), (int) (pos[1] >> 12), viaTiles, all, best ? "found" : "none",
                     why ? ", last refusal: " : "", why ? why : "");
        return best;
    }

    // -------------------------------------------------------------------------------- hooks
    int __fastcall creatureValidator(void *player, void * /*edx*/, uint32_t spell, uint32_t target, uint32_t flags) {
        uint32_t id = spell & 0xFF;
        if (id == SP_BRIBE || id == SP_TURNCOAT) {
            if (otherOnCooldown(player, id == SP_BRIBE ? SP_TURNCOAT : SP_BRIBE)) {
                if (id == SP_BRIBE) logOnce(id, target, "Turncoat is recharging (shared cooldown)");
                return 0;
            }
        }
        if (id == SP_BRIBE) {
            if (const char *why = bribeRefusal(player, creatureByTag(target))) { logOnce(id, target, why); return 0; }
        }
        return ((validate_creature_fn) 0x004BBA40)(player, spell, target, flags);
    }

    int __fastcall landValidator(void *player, void * /*edx*/, uint32_t spell, int32_t *pos, uint32_t flags) {
        if ((spell & 0xFF) == SP_RESURRECT) {
            if (poolFull()) { logOnce(SP_RESURRECT, 0, "the creature pool is full"); return 0; }
            char report[256];
            if (!pos || !findBody(pos, report, sizeof report)) {
                logOnce(SP_RESURRECT, 0, "no corpse that can be raised on that tile");
                static int32_t lastKey = -1;
                int32_t key = pos ? ((pos[0] >> 12) << 16) ^ (pos[1] >> 12) : -2;
                if (key != lastKey) { lastKey = key; mc::log("Resurrect: %s", pos ? report : "no position"); }
                return 0;
            }
        }
        return ((validate_land_fn) 0x004BB8A0)(player, spell, pos, flags);
    }

    // the validator call inside the cast itself (0x004BBDDE): same check, plus the note of the mana this cast pays
    int __fastcall castLandValidator(void *player, void * /*edx*/, uint32_t spell, int32_t *pos, uint32_t flags) {
        int ok = landValidator(player, nullptr, spell, pos, flags);
        if (ok && (spell & 0xFF) == SP_RESURRECT && !(flags & 1))
            if (uint8_t *rec = spellRecord(SP_RESURRECT)) notePaid(player, rec);
        return ok;
    }

    // MyCreatureCollection::createCreatures (0x004B5A10, thiscall, ret 4): a new world is being built.
    // Flame REPLACES this function and its loader rewrites both call sites to Flame's version before init() runs, so the
    // callee is read from the call site at init (whatever Flame set, or the game's own) and called from the hook.
    uintptr_t g_createCreaturesTarget = 0x004B5A10;
    int __fastcall createCreaturesHook(void *coll, void * /*edx*/, void *worldArg) {
        resetLevelState();
        return ((int (__thiscall *)(void *, void *)) g_createCreaturesTarget)(coll, worldArg);
    }

    void __fastcall setState(void *player, void * /*edx*/, uint32_t spell, uint32_t state) {
        auto orig = (set_state_fn) 0x004BAF40;
        orig(player, spell, state);
        uint32_t id = spell & 0xFF;
        if (id == SP_TURNCOAT) orig(player, SP_BRIBE, state);
        else if (id == SP_HEAL) orig(player, SP_RESURRECT, state);
    }

    int __fastcall shotTurncoat(uint8_t *shot, void * /*edx*/) {
        if (at<uint32_t>(shot, SHOT_DATA2) != BRIBE_MARK) return ((shot_fn) 0x004AE550)(shot);
        uint8_t *c = creatureByTag(at<uint16_t>(shot, SHOT_TARGET));
        uint8_t *payer = thingByTag(at<uint16_t>(shot, SHOT_OWNER));
        shot_fn convert = *(shot_fn *) 0x0069E9E8;                  // type 24, the Mesmerise conversion
        uint16_t owner = at<uint16_t>(shot, SHOT_OWNER);
        if (!c || !payer || at<uint16_t>(payer, PLAYER_TAG) != owner || !convert) {
            mc::log("Bribe: shot with no hero or no keeper (target %u, owner %u): nothing happens",
                    (unsigned) at<uint16_t>(shot, SHOT_TARGET), (unsigned) owner);
            return 0;
        }
        purgeBribedParties();
        if (const char *why = bribeRefusal(payer, c)) { mc::log("Bribe: at the moment of the shot: %s", why); return 0; }
        int32_t cost = bribeCost(payer, c);
        uint8_t party = c[PARTY];
        uint16_t before = at<uint16_t>(c, OWNER);
        uint8_t level = c[LEVEL], type = c[0x36F];
        convert(shot);
        if (at<uint16_t>(c, OWNER) == before) { mc::log("Bribe: creature %u did not change sides", (unsigned) at<uint16_t>(c, TAG)); return 0; }
        int32_t paid = payGold(payer, cost);
        if (paid != cost) mc::log("Bribe: WARNING keeper %u was charged %d gold, not %d", (unsigned) owner, (int) paid, (int) cost);
        ++boughtBy(payer);
        if (party != 0xFF) g_bribedParties.push_back(party);
        uint16_t facing = 0;
        uint32_t handle = 0xFFFFFFFF;
        int32_t over[3] = {at<int32_t>(c, POS), at<int32_t>(c, POS + 4), at<int32_t>(c, POS + 8) + 0xC00};   // at his hands
        ((effect_fn) vtable(world())[0x38C / 4])(world(), EFFECT_BRIBE_COINS, owner, over, &facing, &handle);
        mc::log("Bribe: keeper %u bought creature %u (type %u, level %u) for %d gold (number %d on this level), party %u closed", (unsigned) owner,
                (unsigned) at<uint16_t>(c, TAG), (unsigned) type, (unsigned) level, (int) cost, (int) boughtBy(payer), (unsigned) party);
        return 0;
    }

    // the cast (0x004BBD30) already took the mana (addMana(-cost), CPlayer +0x10F2 += cost) and wrote the cast tick into the
    // spell info (+5, +9). A shot that makes nothing gives all of that back, so a failed Resurrect costs nothing.
    void refundResurrect(uint16_t owner, uint8_t *shot) {
        uint8_t *p = thingByTag(owner);
        if (!p || at<uint16_t>(p, PLAYER_TAG) != owner) return;
        // only what this cast paid: find its record (same keeper, tick within 2 of the shot's birth), take it
        uint32_t birth = gameTick() - at<uint32_t>(shot, SHOT_AGE);
        int32_t cost = 0;
        for (size_t i = 0; i < g_paid.size(); ++i) {
            if (g_paid[i].player != owner || (int32_t) (g_paid[i].tick - birth) > 2 || (int32_t) (birth - g_paid[i].tick) > 2) continue;
            cost = g_paid[i].cost;
            g_paid.erase(g_paid.begin() + i);
            break;
        }
        if (cost <= 0) { mc::log("Resurrect: keeper %u paid no mana for this cast (flag 1 or none recorded): no refund", (unsigned) owner); return; }
        ((add_mana_fn) 0x004C19C0)(p, cost);
        at<int32_t>(p, PLAYER_MANA_SPENT) -= cost;
        if (uint8_t *info = ((spell_info_fn) 0x004BB010)(p, SP_RESURRECT)) { at<uint32_t>(info, INFO_LAST_CAST) = 0; at<uint32_t>(info, 0x09) = 0; }
        mc::log("Resurrect: keeper %u got %d mana back and the spell is ready again", (unsigned) owner, (int) cost);
    }

    int __fastcall shotRaiseDead(uint8_t *shot, void * /*edx*/) {
        if (at<uint32_t>(shot, SHOT_DATA2) != RESURRECT_MARK) return ((shot_fn) 0x004AE880)(shot);
        if (shotAlreadyDone(shot)) return 0;                        // one process per shot (see g_doneShots)
        int32_t pos[3];
        memcpy(pos, shot + SHOT_POS, sizeof pos);
        uint16_t owner = at<uint16_t>(shot, SHOT_OWNER);
        uint8_t *body = findBody(pos);
        if (!body) { mc::log("Resurrect: no corpse on the tile any more (keeper %u)", (unsigned) owner); refundResurrect(owner, shot); return 0; }
        uint8_t type = body[BODY_TYPE], level = body[BODY_LEVEL];
        mc::log("Resurrect: raising body %u (type %u, level %u) at %d,%d for the shot aimed at %d,%d", (unsigned) at<uint16_t>(body, TAG),
                (unsigned) type, (unsigned) level, (int) (at<int32_t>(body, POS) >> 12), (int) (at<int32_t>(body, POS + 4) >> 12),
                (int) (pos[0] >> 12), (int) (pos[1] >> 12));
        int32_t where[3];
        memcpy(where, body + POS, sizeof where);
        uint8_t *c = nullptr;
        void *coll = (uint8_t *) world() + 8;
        if (!((create2_fn) 0x004B78D0)(coll, type, owner, where, (void **) &c) || !c) {
            mc::log("Resurrect: the game would not make a creature of type %u for keeper %u (creature limit?)", (unsigned) type, (unsigned) owner);
            refundResurrect(owner, shot);
            return 0;
        }
        for (uint8_t l = 1; l < level && c[LEVEL] < level; ++l) ((level_up_fn) 0x0048B120)(c);
        ((cur_state_fn) 0x0048AD30)(c, 1);
        uint32_t arg = 0x1000;
        ((c_fun_48fd70_fn) 0x0048FD70)(c, &arg);
        at<uint32_t>(c, 0x3CD) = 1;
        if (void *player = at<void *>(c, 0x2A)) ((set_seen_fn) 0x004C04A0)(player, type);
        uint16_t facing = 0;
        uint32_t handle = 0xFFFFFFFF;
        ((effect_fn) vtable(world())[0x38C / 4])(world(), EFFECT_RESURRECT, owner, where, &facing, &handle);
        ((thing_void_fn) vtable(body)[0x20 / 4])(body);
        mc::log("Resurrect: keeper %u raised a corpse as creature %u (type %u, level %u)", (unsigned) owner,
                (unsigned) at<uint16_t>(c, TAG), (unsigned) type, (unsigned) c[LEVEL]);
        return 0;
    }

    // the shot's first tick (once per shot: CShot::tick sets +0x149 right after this call)
    int __fastcall shotFirstTick(uint8_t *shot, void * /*edx*/, uint32_t event) {
        uint8_t *rec = at<uint8_t *>(shot, SHOT_RECORD);
        if (rec && rec[SHOT_REC_PROCESS] == PROCESS_RAISE_DEAD && at<uint32_t>(shot, SHOT_DATA2) == RESURRECT_MARK) shotRaiseDead(shot, nullptr);
        return ((shot_event_fn) 0x004AD730)(shot, event);   // a later "touched a body" event is ignored (shotAlreadyDone)
    }

    // ------------------------------------------------------------------ patching
    // All-or-nothing: every site is verified first (plan), and only then are all of them written (commit).
    struct Site { uintptr_t at; std::vector<uint8_t> expect, bytes; const char *what; };
    std::vector<Site> g_plan;

    bool check(uintptr_t at, const std::vector<uint8_t> &expect, const std::vector<uint8_t> &bytes, const char *what) {
        if (memcmp((void *) at, expect.data(), expect.size()) != 0) {
            mc::log("NOT patched %s at %08X: the game's bytes differ", what, (unsigned) at);
            return false;
        }
        g_plan.push_back({at, expect, bytes, what});
        return true;
    }

    bool commit() {  // unlock every site first; if any unlock fails, relock and write nothing
        std::vector<DWORD> olds(g_plan.size());
        size_t opened = 0;
        for (; opened < g_plan.size(); opened++) {
            const Site &x = g_plan[opened];
            if (!VirtualProtect((void *) x.at, x.bytes.size(), PAGE_EXECUTE_READWRITE, &olds[opened])) break;
        }
        if (opened == g_plan.size())
            for (const Site &x : g_plan) memcpy((void *) x.at, x.bytes.data(), x.bytes.size());
        for (size_t i = 0; i < opened; i++) {
            const Site &x = g_plan[i];
            DWORD tmp;
            VirtualProtect((void *) x.at, x.bytes.size(), olds[i], &tmp);
            FlushInstructionCache(GetCurrentProcess(), (void *) x.at, x.bytes.size());
        }
        return opened == g_plan.size();
    }

    std::vector<uint8_t> le32(uint32_t v) {
        return {(uint8_t) v, (uint8_t) (v >> 8), (uint8_t) (v >> 16), (uint8_t) (v >> 24)};
    }

    std::vector<uint8_t> callTo(uintptr_t at, void *to) {   // E8 rel32
        std::vector<uint8_t> b = le32((uint32_t) ((uintptr_t) to - (at + 5)));
        b.insert(b.begin(), 0xE8);
        return b;
    }

    bool hookCall(uintptr_t at, uintptr_t was, void *to, const char *what) {
        return check(at, callTo(at, (void *) was), callTo(at, to), what);
    }

    // the level-start call: E8 rel32 to the game's createCreatures or to Flame's replacement. The target is read, not assumed.
    bool hookCreateCreatures(uintptr_t at) {
        if (*(uint8_t *) at != 0xE8) {
            mc::log("NOT patched createCreatures call (level start) at %08X: opcode %02X is not E8", (unsigned) at, (unsigned) *(uint8_t *) at);
            return false;
        }
        uintptr_t target = at + 5 + *(uint32_t *) (at + 1);
        if (target == (uintptr_t) createCreaturesHook) { mc::log("NOT patched %08X: already hooked", (unsigned) at); return false; }
        if (g_plan.size() && at != 0x00509B53 && target != g_createCreaturesTarget) {
            mc::log("NOT patched createCreatures call at %08X: target %08X differs from the other site (%08X)", (unsigned) at, (unsigned) target, (unsigned) g_createCreaturesTarget);
            return false;
        }
        g_createCreaturesTarget = target;
        mc::log("keeper spells: createCreatures call at %08X goes to %08X (%s)", (unsigned) at, (unsigned) target, target == 0x004B5A10 ? "the game's" : "Flame's replacement");
        return check(at, callTo(at, (void *) target), callTo(at, (void *) createCreaturesHook), "createCreatures call (level start)");
    }

    // a function this patch calls: its first bytes must be the game's 1.70 ones
    // `orJmp`: also accept a leading jmp (that opcode, then the game's bytes from offset 5 on); the jump is left untouched
    bool prologue(uintptr_t at, std::initializer_list<uint8_t> expect, const char *what, int orJmp = -1) {
        std::vector<uint8_t> e(expect);
        bool same = memcmp((void *) at, e.data(), e.size()) == 0;
        if (!same && orJmp >= 0 && e.size() > 5 && *(uint8_t *) at == (uint8_t) orJmp && memcmp((uint8_t *) at + 5, e.data() + 5, e.size() - 5) == 0) {
            mc::log("keeper spells: %08X already holds a jmp (molynx_creatures); calls go through it", (unsigned) at);
            same = true;
        }
        if (!same) {
            mc::log("NOT patched (keeper spells): %s at %08X differs from the game's 1.70 bytes", what, (unsigned) at);
            return false;
        }
        return true;
    }

    void patchGame() {
        bool ok = true;
        ok &= prologue(0x004BA420, {0x83, 0xEC, 0x1C, 0x53, 0x55, 0x8B, 0x6C, 0x24}, "CPlayer::moneyRoom_4BA420");
        ok &= prologue(0x0048B120, {0x64, 0xA1, 0x00, 0x00, 0x00, 0x00, 0x6A, 0xFF}, "CCreature level up");
        // molynx_creatures runs first and turns the first 5 bytes into `E9 rel32` (jmp setSeen, same convention and `ret 4`);
        // calling 0x004C04A0 goes through that jump. Accept the game's bytes or that jmp (bytes 5..7 are the game's `FF 00 00`).
        ok &= prologue(0x004C04A0, {0x8B, 0x44, 0x24, 0x04, 0x25, 0xFF, 0x00, 0x00}, "CPlayer::fun_4C04A0 (set seen)", 0xE9);
        ok &= prologue(0x004B78D0, {0x8B, 0x44, 0x24, 0x10, 0x8B, 0x54, 0x24, 0x0C}, "MyCreatureCollection::createCreature2");
        ok &= prologue(0x0048AD30, {0x8B, 0x44, 0x24, 0x04, 0x6A, 0x00, 0x50, 0x81}, "CCreature::setCurrentState_48AD30");
        ok &= prologue(0x0048FD70, {0x6A, 0xFF, 0x68, 0xE8, 0xB3, 0x64, 0x00, 0x64}, "CCreature::fun_48FD70");
        ok &= prologue(0x004BB010, {0x8B, 0x51, 0x6E, 0x53, 0x8B, 0x5C, 0x24, 0x08}, "CPlayer::sub_4BB010");
        ok &= prologue(0x00517490, {0x8B, 0x41, 0x04, 0x8B, 0x40, 0x04, 0xC3}, "CWorld::getGameTick");
        ok &= prologue(0x004AD730, {0x56, 0x8B, 0xF1, 0x8B, 0x4C, 0x24, 0x08, 0x8B}, "CShot::fun_4AD730 (shot event)");
        ok &= prologue(0x004AEE50, {0x66, 0x8B, 0x81, 0x47, 0x01, 0x00, 0x00, 0x53}, "CShot::sub_4AEE50 (process type 24)");
        if (!ok || *(uint32_t *) 0x0069E9E8 != 0x004AEE50) {
            if (ok) mc::log("NOT patched (keeper spells): shot process table type 24 is not 0x004AEE50");
            mc::log("keeper spells: NOT patched at all (Bribe and Resurrect do nothing)");
            return;
        }
        // level-start hook: the Bribe list is only safe when it is reset on every new world
        g_plan.clear();
        g_createCreaturesTarget = 0x004B5A10;
        bool lvlOk = hookCreateCreatures(0x00509B53) && hookCreateCreatures(0x00513A5C);
        if (!lvlOk) { g_plan.clear(); mc::log("keeper spells: NOT patched at all (the level-start hook is missing)"); return; }
        int val = 0, state = 0, shots = 0;
        for (uintptr_t a : {0x004BC056u, 0x0050361Du, 0x0050E57Fu}) val += hookCall(a, 0x004BBA40, (void *) creatureValidator, "creature spell validator call");
        val += hookCall(0x004BBDDE, 0x004BB8A0, (void *) castLandValidator, "land spell validator call (in the cast)");
        for (uintptr_t a : {0x0050365Fu, 0x0050E54Fu}) val += hookCall(a, 0x004BB8A0, (void *) landValidator, "land spell validator call");
        for (uintptr_t a : {0x004E138Au, 0x004E167Au, 0x00505C6Eu, 0x0050C678u, 0x0050CB46u, 0x00519045u, 0x0051CB5Eu})
            state += hookCall(a, 0x004BAF40, (void *) setState, "set spell state call");
        shots += check(0x0069E92D, le32(0x004AE550), le32((uint32_t) (uintptr_t) shotTurncoat), "shot process type 13 (Turncoat)");
        shots += hookCall(0x004AB281, 0x004AD730, (void *) shotFirstTick, "shot first tick call");
        shots += check(0x0069E982, le32(0x004AE880), le32((uint32_t) (uintptr_t) shotRaiseDead), "shot process type 18 (Raise Dead)");
        if (val != 6 || state != 7 || shots != 3) {
            g_plan.clear();
            mc::log("keeper spells: NOT patched at all (spell validators %d/6, spell state %d/7, shot hooks %d/3 verified; see the lines above)", val, state, shots);
            return;
        }
        if (!commit()) {
            mc::log("keeper spells: NOT patched at all (VirtualProtect failed; nothing written)");
            g_plan.clear();
            return;
        }
        mc::log("keeper spells (Bribe, Resurrect): all %d sites patched", (int) g_plan.size());
        g_plan.clear();
    }
}

namespace patch::keeper_spells {
    void init() { patchGame(); }
}
