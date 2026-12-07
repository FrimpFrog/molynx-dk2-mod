//
// Molynx mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
//
// Sejanus (creature type 52, keeper-owned) drags bodies like an Imp (DKII.EXE 1.70, Flame f6e2a3d).
// Nothing is copied from the Imp: the patch calls the Imp's own job code on Sejanus's own CState
// (CCreature +0x24E), so claiming, walking, pick-up, animation, destination and drop are the game's.
// Only Sejanus (type 52) is touched; every other creature and vanilla data behave as before.
//
// What the game does for an Imp (read in the disassembly, see NOTES.md section 4):
//   dead body (CDeadBody, thing type 6, on the keeper's land) -> Graveyard
//       sub_468520(kind 12) -> sub_46D3C0 scans the neutral player's body list, claims a task of kind
//       12 in the player's MyTaskStack and starts state 40 (0x28, sub_4678A0), which picks the body up
//       (CCreature::sub_48B4A0) and starts state 41 (0x29), carrying it to a Graveyard slot.
//   unconscious creature (flag 0x200000, health > 0) on the keeper's land
//       -> enemy: Prison, ally: his Lair. CState::fun_46D810(tileX, tileY, tile) claims a task of kind 13
//       and starts state 42 (0x2A, sub_467D00); sub_46E610 picks him up and starts 43 (Prison) or 45 (Lair).
//   No room, or room full: the game's own functions fail and he leaves the body (as Imps do).
//
// What this patch adds, on Sejanus only (a wrapper around the creature tick, vtable +0x14):
//   1. When he is free or in an interruptible state (idle / doing nothing / wandering, or a room job: Library,
//      Workshop, Guard room, Temple, Training room, Casino, or walking to one; state ids in roomJobName), not
//      possessed, not held, not fighting, not hungry / sleepy / hurt and no awake enemy within 6 tiles, about
//      every 2 s it looks for a body within 8 tiles and asks the game's Imp code to take it (unconscious
//      creature: fun_46D810 on its tile; dead body: sub_468520(12), with bodies farther than 8 tiles hidden from
//      that scan for the duration of the call). Right after a fight (he leaves the fight group, or his target
//      dies / falls) the timer is cleared and he looks every 1 s for 10 s. The start line says which state he was
//      taken from; a rate-limited line (10 s) says why a visible body was skipped.
//   2. Fighting always wins: if he is dragging or carrying and his state group is the fight group (0x16),
//      or he is possessed or held, or any state outside the Imp carry states takes over, the patch drops
//      the body (sub_48B500 / sub_48B3A0, as the game does when an Imp is hit), frees his task slot and
//      restores will-fight / will-be-attacked.
//   3. The Imp's carry states end in state 10 (the Imp's idle, which looks for digging and claiming jobs).
//      Sejanus is moved to the normal idle (state 1) the moment he lands in 10, 11 or 12, so he never digs,
//      claims or reinforces.
//   4. While his body job runs, the per-tick state dispatcher (CState::fun_476FC0) treats him as a worker.
//      The game skips its keeper AI (needs: eat / sleep / pay, low health, mood job re-pick: fun_477C20,
//      fun_4782C0, fun_4784C0) for creatures whose record flag +0x686 bit 0 is set (Imp, Dwarf...), and runs
//      it for every other creature, which could replace the job state at any tick. See NOTES.md section 4.
//   5. Tracing (first test failed): every CState::setCurrentState call on a creature with a running body job is
//      logged (old state, new state, caller address), at most 10 lines per job.
//   Two creatures never share a body: the game's own claim (MyTaskStack task + the claimant check in
//   fun_46D810 / sub_46D3C0, where the closer creature takes over) does that.
//
// Hooks (address: expected -> new)
//   0x0066D538  CCreature vtable +0x14 (tick): 0x00488930, or the hook molynx_abilities already put there
//               -> sejanusTick (calls the previous one first)
// Game functions called (every prologue is byte-checked first; if any differs, nothing is patched):
//   0x0046D810 fun_46D810, 0x00468520 sub_468520, 0x0048B500 stop dragging, 0x0048B3A0 drop carried,
//   0x00508040 task free, 0x00508110 task claimant, 0x00476D30 setCurrentState, 0x00478050 state group,
//   0x00517490 game tick, 0x004BF3D0 isAlly, 0x0048DF10 / 0x0048DFA0 setWillFight / setWillBeAttacked.
//   0x005255C8, 0x0052564B  call 0x00511180 (before _loadSaveFile / loadLevel) -> onWorldLoad (clears job maps)
//   0x00476FE3  83 E3 01 3B C5 (and ebx,1 / cmp eax,ebp in CState::fun_476FC0) -> jmp dispatcherCave: the worker bit
//               is also set while Sejanus has a running body job (helper dispatcherAsWorker)
//   0x00476D30  83 EC 10 53 55 (start of CState::setCurrentState) -> jmp stateTraceCave: logs the call, then runs
//               the five original bytes and continues at 0x00476D35
//   0x0048C234  B3 13 6A 13 88 5C 24 14 (drag anim slot 0x13) -> jmp dragAnimCave: type 52 uses slot 0x12
//

#include <Windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>
#include "patches/sejanus_drag.h"
#include "patches/molynx_creatures.h"

namespace {
    namespace mc = patch::molynx_creatures;

    constexpr uint8_t T_SEJANUS = 52;
    constexpr int32_t TILE = 4096;
    constexpr int32_t SEARCH_RANGE = 8 * TILE, ENEMY_RANGE = 6 * TILE;
    constexpr uint32_t TRY_SECONDS = 2, GRACE_SECONDS = 3;
    constexpr uint32_t TRY_FIGHT_SECONDS = 1, FIGHT_WINDOW_SECONDS = 10;   // after a fight: look every 1 s for 10 s
    constexpr uint32_t SKIP_SCAN_SECONDS = 1, SKIP_LOG_SECONDS = 10;       // "why not" diagnostics
    constexpr bool ALLOW_PATROL = false;   // patrol states 173..175 are shared with scripted patrols: off (NOTES section 4)

    enum : uint32_t {
        TAG = 0x04, NEXT_OWNED = 0x10 /*u16, player's body list*/, THING_TYPE = 0x12, POS = 0x1A, OWNER = 0x28,
        PLAYER = 0x2A, HEALTH = 0x40, CSTATE = 0x24E, STATE_ID = 0x25E, TYPE = 0x36F, CARRYING = 0x3C3 /*u16*/,
        DRAGGING = 0x3C5 /*u16*/, BEING_DRAGGED_MARK = 0x3B9 /*u16 (the Imp code requires 0)*/,
        FLAGS1 = 0x3E6, FLAGS2 = 0x3EA, FROZEN = 0x447, CHICKEN = 0x44B, COUNTDOWN = 0x4B3, FIGHT_TARGET = 0x502,
        BODY_CLAIM = 0x132 /*CDeadBody u16, sub_46D3C0 skips bodies where it is not 0*/,
        PLAYER_BODY_FIRST = 0x12 /*neutral CPlayer: first dead body tag*/, PLAYER_TASKS = 0x1105,
        // CState fields (CState = creature + CSTATE)
        CS_STATE = 0x10 /*current state id*/, CS_MOOD = 0x3C /*MyAnger state: 0 content, 1 unhappy, 2 angry*/,
        CS_HUNGER_NEED = 0x4C, CS_SLEEP_NEEDED = 0x58, CS_PREV_STATE = 0x40, DIFFICULTY_BYTE = 0x403 /*creature u8*/,
        CS_TASK_ID = 0x8A /*u16*/, CS_UTILITY_STATE = 0xDF,
        CS_ROOM_CACHE_LAIR = 0x105, CS_ROOM_CACHE_PRISON = 0x10F /*u32 flags, zeroed by CState::fun_476FC0 every tick*/,
        RECORD = 0x370 /*creature record pointer*/, REC_HUNGER_FILL = 0x66D /*u8*/, REC_FLAGS = 0x686 /*bit 0: idle_1 sends him to state 10*/,
    };
    constexpr uint32_t F1_IN_HAND = 0x1, F1_POSSESSED = 0x80, F1_LEAVING = 0x4000, F1_UNCONSCIOUS = 0x200000,
                       F2_KNOCKED_OUT = 0x400;
    constexpr int GROUP_FIGHTING = 0x16, GROUP_IMPRISONED = 0xE, GROUP_TORTURE = 0xF;
    constexpr uint32_t ST_BODY_FIRST = 0x28, ST_BODY_LAST = 0x31;   // Imp task states 40..49
    constexpr int KIND_BODY = 12;                                    // sub_468520 kind: dead body
    constexpr int MAX_TRACE_LINES = 10;                              // state-change lines logged per job

    typedef int (__thiscall *tick_fn)(void *c);
    typedef uint32_t (__thiscall *game_tick_fn)(void *world);
    typedef int (__thiscall *state_group_fn)(void *cstate);
    typedef int (__thiscall *set_state_fn)(void *cstate, int id, int unused);          // 0x00476D30
    typedef int (__thiscall *rescue_fn)(void *cstate, int tx, int ty, void *tile);      // 0x0046D810, ret 0xC
    typedef int (__thiscall *kind_fn)(void *cstate, int kind, int maxDist);             // 0x00468520, ret 8
    typedef int (__thiscall *drop_fn)(void *c);                                         // 0x0048B500 / 0x0048B3A0
    typedef void (__thiscall *task_free_fn)(void *tasks, uint32_t id);                  // 0x00508040
    typedef uint16_t (__thiscall *claimant_fn)(void *tasks, uint32_t id, uint32_t a, uint32_t b);   // 0x00508110, ret 0xC
    typedef int (__thiscall *low_health_fn)(void *c);                                   // 0x00488840
    typedef void (__thiscall *flag_fn)(void *c, int on);                                // 0x0048DF10 / 0x0048DFA0
    typedef void *(__thiscall *tile_at_fn)(void *world, int32_t *pos);                  // CWorld vtable +0x1D4
    typedef int (__thiscall *thing_bool_fn)(void *thing);                               // thing vtable +0x74

    void **const g_pWorld = (void **) 0x006E5050;
    uint8_t *const g_sceneObjectsPresent = (uint8_t *) 0x006ED540;
    uint8_t **const g_sceneObjects = (uint8_t **) 0x006EE540;
    uint16_t neutralPlayer() { return *(uint16_t *) 0x006F2548; }
    uint16_t goodPlayer() { return *(uint16_t *) 0x006F254C; }
    uint32_t ticksPerSecond() { uint32_t t = *(uint32_t *) 0x006F2590; return t ? t : 4; }

    template<class T> T &at(uint8_t *p, uint32_t off) { return *(T *) (p + off); }
    void **vtable(void *obj) { return *(void ***) obj; }
    void *world() { return *g_pWorld; }
    uint32_t gameTick() { void *w = world(); return w ? ((game_tick_fn) 0x00517490)(w) : 0; }
    uint8_t *thingByTag(uint32_t tag) {
        tag &= 0xFFFF;
        return (tag && tag < 4096 && g_sceneObjectsPresent[tag]) ? g_sceneObjects[tag] : nullptr;
    }
    uint8_t *creatureByTag(uint32_t tag) {
        uint8_t *t = thingByTag(tag);
        return (t && at<uint32_t>(t, THING_TYPE) == 0) ? t : nullptr;
    }
    // MyMapElement* of a position (CWorld vtable +0x1D4); its +8 low 12 bits are the owning player
    uint8_t *tileAt(int32_t *pos) {
        void *w = world();
        return w ? (uint8_t *) ((tile_at_fn) vtable(w)[0x1D4 / 4])(w, pos) : nullptr;
    }
    bool beingDragged(uint8_t *thing) { return ((thing_bool_fn) vtable(thing)[0x74 / 4])(thing) != 0; }

    template<class F> void forEachCreature(F f) {   // as MyCreatureCollection::tick walks its 8 lists
        void *w = world();
        if (!w) return;
        uint8_t *coll = (uint8_t *) w + 8;
        for (int list = 0; list < 8; ++list) {
            uint16_t tag = at<uint16_t>(coll, 2 * list);
            for (int guard = 0; tag != 0 && tag < 4096 && guard < 4096; ++guard) {
                uint8_t *c = g_sceneObjects[tag];
                if (!c) break;
                uint16_t next = at<uint16_t>(c, 0x08);
                if (at<uint32_t>(c, THING_TYPE) == 0) f(c);
                tag = next;
            }
        }
    }

    int stateGroup(uint8_t *c) { return ((state_group_fn) 0x00478050)(c + CSTATE); }
    int64_t dist2(uint8_t *a, uint8_t *b) {
        int64_t dx = (int64_t) at<int32_t>(a, POS) - at<int32_t>(b, POS);
        int64_t dy = (int64_t) at<int32_t>(a, POS + 4) - at<int32_t>(b, POS + 4);
        return dx * dx + dy * dy;
    }
    bool within(uint8_t *a, uint8_t *b, int32_t r) { return dist2(a, b) <= (int64_t) r * r; }

    bool isKeeperOwned(uint8_t *c) {
        uint16_t o = at<uint16_t>(c, OWNER);
        return o != 0 && o != goodPlayer() && o != neutralPlayer();
    }
    bool isEnemyOf(uint8_t *self, uint8_t *o) {
        if (o == self) return false;
        uint16_t own = at<uint16_t>(o, OWNER), mine = at<uint16_t>(self, OWNER);
        if (own == mine || own == neutralPlayer() || own == 0 || own >= 4096 || !g_sceneObjectsPresent[own]) return false;
        void *player = at<void *>(self, PLAYER);
        return !(player && ((int (__thiscall *)(void *, uint32_t)) 0x004BF3D0)(player, own));   // CPlayer::isAlly
    }

    // the state he is heading for: while walking (enRoute 6..9) the target is in CState +0xDF, as in sub_4647D0
    uint32_t effectiveState(uint8_t *c) {
        uint32_t st = at<uint32_t>(c, STATE_ID);
        if (st >= 6 && st <= 9) st = at<uint32_t>(c + CSTATE, CS_UTILITY_STATE);
        return st;
    }
    // ---- Which states he may be taken out of (state ids from g_stateEntries, rebuilt from 0x47BBE0; NOTES section 4) ----
    bool isFreeState(uint32_t st) {   // idle_1, doingNothing_2..5, wandering_86/87, idle_90 (as the Goblin patch)
        return st == 1 || st == 2 || st == 3 || st == 4 || st == 5 || st == 86 || st == 87 || st == 90;
    }
    // ordinary room jobs the game itself lets hunger interrupt (groups 4, 5, 11, 12, 13, 17 allowed by group 8, 0x800A3C3B)
    const char *roomJobName(uint32_t st) {
        if (st >= 53 && st <= 59) return "Library (research)";
        if (st >= 63 && st <= 67) return "Workshop (manufacture)";
        if ((st >= 97 && st <= 100) || (st >= 274 && st <= 277)) return "Guard room";
        if (st >= 101 && st <= 105) return "Temple (praying)";
        if (st >= 108 && st <= 112) return "Training room";
        if (st >= 145 && st <= 151) return "Casino";
        if (ALLOW_PATROL && st >= 173 && st <= 175) return "Patrol";
        return nullptr;
    }
    struct StateSnap { uint32_t st, target; int group; bool ok; const char *what; };
    // Walking (6..9) counts only when the target state is a room job; a walk to idle, to an action point, to pay (187),
    // to eat/sleep or anything else stays untouched (scripted orders and needs are never interrupted).
    StateSnap snapState(uint8_t *c) {
        StateSnap s{};
        s.st = at<uint32_t>(c, STATE_ID);
        s.target = at<uint32_t>(c + CSTATE, CS_UTILITY_STATE);
        s.group = stateGroup(c);
        bool walking = s.st >= 6 && s.st <= 9;
        if (!walking && isFreeState(s.st)) { s.ok = true; s.what = "idle / doing nothing / wandering"; }
        else if (const char *r = roomJobName(walking ? s.target : s.st)) { s.ok = true; s.what = r; }
        else s.what = walking ? "walking somewhere that is not a room job" : "a state that is never interrupted";
        return s;
    }
    bool inCarryState(uint32_t st) { return st >= ST_BODY_FIRST && st <= ST_BODY_LAST; }

    std::unordered_map<uint16_t, uint32_t> g_active;   // by tag: game tick + 1 when the patch started a job
    std::unordered_map<uint16_t, uint32_t> g_lastTry;  // by tag: game tick + 1
    std::unordered_map<uint16_t, int> g_traceLines;    // by tag: state-change lines logged for the running job
    std::unordered_map<uint16_t, uint32_t> g_window;   // by tag: game tick + 1 until which he looks every 1 s (after a fight)
    std::unordered_map<uint16_t, uint16_t> g_fightTarget;   // by tag: the enemy he is fighting (while in the fight group)
    std::unordered_map<uint16_t, uint32_t> g_inFight;  // by tag: present while he was in the fight group last tick
    std::unordered_map<uint16_t, uint32_t> g_skipScan, g_skipLog;   // by tag: game tick + 1 of the last scan / log line
    int g_seenCreatures = 0, g_seenBodies = 0;         // candidates the last look found (for the "no room" line)
    uint32_t g_lastTick = 0;
    tick_fn g_prevTick = nullptr;

    // Give the body up and free his task slot (what the game does piece by piece when an Imp is hit or possessed).
    void abortJob(uint8_t *c, const char *why) {
        uint8_t *cs = c + CSTATE;
        if (at<uint16_t>(c, DRAGGING)) ((drop_fn) 0x0048B500)(c);
        if (at<uint16_t>(c, CARRYING) && g_active.count(at<uint16_t>(c, TAG))) ((drop_fn) 0x0048B3A0)(c);   // never plain gold
        // Free the task slot only while it is still HIS claim: after pick-up CState +0x8A holds the kind
        // constant 0xC/0xD (not an id), and a closer Imp may have taken the claim over. fun_508110 returns
        // the claimant tag of the slot, 0 when it is free or does not match.
        uint16_t task = at<uint16_t>(cs, CS_TASK_ID);
        uint8_t *player = at<uint8_t *>(c, PLAYER);
        void *tasks = player ? at<void *>(player, PLAYER_TASKS) : nullptr;
        if (task && tasks && ((claimant_fn) 0x00508110)(tasks, task, 0, 0) == at<uint16_t>(c, TAG))
            ((task_free_fn) 0x00508040)(tasks, task);
        at<uint16_t>(cs, CS_TASK_ID) = 0;
        ((flag_fn) 0x0048DF10)(c, 1);   // setWillFight(1)
        ((flag_fn) 0x0048DFA0)(c, 1);   // setWillBeAttacked(1)
        uint16_t tag = at<uint16_t>(c, TAG);
        auto job = g_active.find(tag);
        uint32_t since = job != g_active.end() ? gameTick() + 1 - job->second : 0;
        g_active.erase(tag);
        g_traceLines.erase(tag);
        // the state that replaced the job is the evidence: ids, not just words
        mc::log("Sejanus %u gives up his body job: %s [state %u, target state %u, group %d, mood %u, hunger need %u, "
                "sleep need %u, %u ticks after the start]", (unsigned) tag, why, (unsigned) at<uint32_t>(c, STATE_ID),
                (unsigned) at<uint32_t>(cs, CS_UTILITY_STATE), stateGroup(c), (unsigned) at<uint32_t>(cs, CS_MOOD),
                (unsigned) at<uint32_t>(cs, CS_HUNGER_NEED), (unsigned) at<uint32_t>(cs, CS_SLEEP_NEEDED), (unsigned) since);
    }

    bool tileIsOurs(uint8_t *c, uint8_t *thing) {   // the Imp code only works on the keeper's own land
        uint8_t *t = tileAt((int32_t *) (thing + POS));
        return t && (at<uint16_t>(t, 8) & 0xFFF) == at<uint16_t>(c, OWNER);
    }

    bool enemyNear(uint8_t *c) {
        bool isNear = false;
        forEachCreature([&](uint8_t *o) {
            if (isNear || at<int32_t>(o, HEALTH) <= 0 || (at<uint32_t>(o, FLAGS1) & (F1_IN_HAND | F1_UNCONSCIOUS))) return;
            if (isEnemyOf(c, o) && within(c, o, ENEMY_RANGE)) isNear = true;
        });
        return isNear;
    }

    // unconscious creatures on a tile within 8 tiles that the Imp code could take (up to `max`)
    int collectCreatures(uint8_t *c, uint8_t **found, int max) {
        int n = 0;
        forEachCreature([&](uint8_t *o) {
            if (n >= max || o == c) return;
            if (!(at<uint32_t>(o, FLAGS1) & F1_UNCONSCIOUS) || at<int32_t>(o, HEALTH) <= 0) return;
            if (at<uint16_t>(o, BEING_DRAGGED_MARK)) return;
            if (!within(c, o, SEARCH_RANGE) || beingDragged(o) || !tileIsOurs(c, o)) return;
            found[n++] = o;
        });
        return n;
    }
    // dead bodies within 8 tiles on his land, not dragged and not claimed (what sub_46D3C0 would accept)
    int countBodies(uint8_t *c) {
        uint8_t *neutral = thingByTag(neutralPlayer());
        int n = 0;
        uint8_t *b = neutral ? thingByTag(at<uint16_t>(neutral, PLAYER_BODY_FIRST)) : nullptr;
        for (int guard = 0; b && guard < 4096; ++guard) {
            uint8_t *next = thingByTag(at<uint16_t>(b, NEXT_OWNED));
            if (at<uint32_t>(b, THING_TYPE) == 6 && at<uint16_t>(b, BODY_CLAIM) == 0 && within(c, b, SEARCH_RANGE) &&
                tileIsOurs(c, b) && !beingDragged(b)) ++n;
            b = next;
        }
        return n;
    }

    // 1) an unconscious creature on a tile within 8 tiles: the Imp's fun_46D810 does the rest
    //    Up to 4 candidates are tried (one that cannot be taken, e.g. no Prison, must not hide the others).
    bool tryCreature(uint8_t *c) {
        uint8_t *found[4];
        int n = collectCreatures(c, found, 4);
        g_seenCreatures = n;
        for (int i = 0; i < n; ++i) {
            void *tile = tileAt((int32_t *) (found[i] + POS));
            int tx = at<int32_t>(found[i], POS) >> 12, ty = at<int32_t>(found[i], POS + 4) >> 12;
            // fun_46D810 reads "room lookup cached" flags that CState::fun_476FC0 clears at the top of every
            // state dispatch; we call it outside that dispatch, so clear them ourselves (no stale room tag)
            at<uint32_t>(c, CSTATE + CS_ROOM_CACHE_LAIR) = 0;
            at<uint32_t>(c, CSTATE + CS_ROOM_CACHE_PRISON) = 0;
            if (((rescue_fn) 0x0046D810)(c + CSTATE, tx, ty, tile) != 0) return true;
        }
        return false;
    }

    // 2) a dead body within 8 tiles: sub_468520(12) looks at every body of the keeper's land, so bodies
    //    outside the range get CDeadBody +0x132 set for the call (sub_46D3C0 skips those) and it is put back.
    bool tryBody(uint8_t *c) {
        uint8_t *neutral = thingByTag(neutralPlayer());
        if (!neutral) return false;
        struct Saved { uint8_t *b; uint16_t v; };
        std::vector<Saved> hidden;
        int isNear = 0;
        uint8_t *b = thingByTag(at<uint16_t>(neutral, PLAYER_BODY_FIRST));
        for (int guard = 0; b && guard < 4096; ++guard) {
            uint8_t *next = thingByTag(at<uint16_t>(b, NEXT_OWNED));
            if (at<uint32_t>(b, THING_TYPE) == 6 && at<uint16_t>(b, BODY_CLAIM) == 0) {
                if (within(c, b, SEARCH_RANGE) && tileIsOurs(c, b) && !beingDragged(b)) ++isNear;
                else hidden.push_back({b, 0});
            }
            b = next;
        }
        g_seenBodies = isNear;
        if (!isNear) return false;
        for (auto &h : hidden) at<uint16_t>(h.b, BODY_CLAIM) = 0xFFFF;
        int r = ((kind_fn) 0x00468520)(c + CSTATE, KIND_BODY, 0x7fffffff);
        for (auto &h : hidden) at<uint16_t>(h.b, BODY_CLAIM) = h.v;
        return r != 0;
    }

    // ---- Why he is not looking (also the text of the rate-limited "skipped a body" line) ----
    enum Why { W_NONE, W_CONDITION, W_CARRYING, W_FIGHTING, W_IMPRISONED, W_FIGHT_TARGET, W_STATE, W_LOW_HEALTH,
               W_HUNGRY, W_SLEEPY, W_ENEMY };
    const char *whyText(Why w) {
        switch (w) {
            case W_CONDITION: return "dead, possessed, in the hand, unconscious, leaving, frozen or not a keeper's creature";
            case W_CARRYING: return "already carrying or dragging something";
            case W_FIGHTING: return "fighting";
            case W_IMPRISONED: return "imprisoned or tortured";
            case W_FIGHT_TARGET: return "his fight target is still up";
            case W_STATE: return "busy with something that is never interrupted";
            case W_LOW_HEALTH: return "hurt (the game is sending him to heal)";
            case W_HUNGRY: return "hungry (the game is sending him to eat)";
            case W_SLEEPY: return "sleepy (the game is sending him to sleep)";
            case W_ENEMY: return "an awake enemy within 6 tiles";
            default: return "";
        }
    }
    // The game's own triggers (CState::fun_477C20): hunger when CState +0x4C >= record[+0x66D] scaled by the
    // per-difficulty table word [g_pObj6F2550 + 0x171 + 2*creature[+0x403]] / 100 (unscaled when that byte is 1);
    // sleep while CState +0x58 is not 0; low health = CCreature::fun_488840 (health % below the global 0x6F28CE).
    bool hungerDue(uint8_t *c) {
        uint8_t *rec = at<uint8_t *>(c, RECORD);
        if (!rec) return false;
        int32_t fill = at<uint8_t>(rec, REC_HUNGER_FILL), step = fill;
        uint8_t level = at<uint8_t>(c, DIFFICULTY_BYTE);
        if (level != 1) {
            uint8_t *tbl = *(uint8_t **) 0x006E4154;
            if (!tbl) return false;
            step = (int32_t) (at<int16_t>(tbl, 0x171 + 2 * level) * fill) / 100;
        }
        return step > 0 && at<uint32_t>(c + CSTATE, CS_HUNGER_NEED) >= (uint32_t) step;
    }
    bool sleepDue(uint8_t *c) { return at<uint32_t>(c + CSTATE, CS_SLEEP_NEEDED) != 0; }

    Why whyNot(uint8_t *c, const StateSnap &sn) {
        if (at<int32_t>(c, HEALTH) <= 0 || !isKeeperOwned(c)) return W_CONDITION;
        if (at<uint32_t>(c, FLAGS1) & (F1_IN_HAND | F1_POSSESSED | F1_UNCONSCIOUS | F1_LEAVING)) return W_CONDITION;
        if (at<uint32_t>(c, FLAGS2) & F2_KNOCKED_OUT) return W_CONDITION;
        if (at<uint16_t>(c, FROZEN) || at<uint16_t>(c, CHICKEN) || at<uint32_t>(c, COUNTDOWN)) return W_CONDITION;
        if (at<uint16_t>(c, DRAGGING) || at<uint16_t>(c, CARRYING)) return W_CARRYING;
        if (sn.group == GROUP_FIGHTING) return W_FIGHTING;
        if (sn.group == GROUP_IMPRISONED || sn.group == GROUP_TORTURE) return W_IMPRISONED;
        if (at<uint16_t>(c, FIGHT_TARGET)) {
            uint8_t *t = creatureByTag(at<uint16_t>(c, FIGHT_TARGET));
            if (t && at<int32_t>(t, HEALTH) > 0 && isEnemyOf(c, t)) return W_FIGHT_TARGET;
        }
        if (!sn.ok) return W_STATE;
        if (((low_health_fn) 0x00488840)(c)) return W_LOW_HEALTH;
        // Hunger / sleep: from a room job the game is about to send him to eat or sleep, so do not steal that moment.
        // From an idle state a pending need means the game found no food or bed just now, so he may work meanwhile.
        bool freeNow = isFreeState(sn.st);
        if (!freeNow && hungerDue(c)) return W_HUNGRY;
        if (!freeNow && sleepDue(c)) return W_SLEEPY;
        return W_NONE;
    }

    void describe(const StateSnap &sn, char *buf, size_t n) {
        snprintf(buf, n, "state %u, target state %u, group %d: %s", (unsigned) sn.st, (unsigned) sn.target, sn.group, sn.what);
    }

    // At most one scan per second and one line per 10 s: a body is in range but he did not take it, and why.
    void logSkip(uint8_t *c, uint32_t now, const StateSnap &sn, const char *why, bool noRoom, int creatures, int bodies) {
        uint16_t tag = at<uint16_t>(c, TAG);
        auto lg = g_skipLog.find(tag);
        if (lg != g_skipLog.end() && now + 1 - lg->second < SKIP_LOG_SECONDS * ticksPerSecond()) return;
        if (!noRoom) {
            auto sc = g_skipScan.find(tag);
            if (sc != g_skipScan.end() && now + 1 - sc->second < SKIP_SCAN_SECONDS * ticksPerSecond()) return;
            g_skipScan[tag] = now + 1;
            uint8_t *found[4];
            creatures = collectCreatures(c, found, 4);
            bodies = countBodies(c);
        }
        if (creatures + bodies == 0) return;
        g_skipLog[tag] = now + 1;
        char buf[160];
        describe(sn, buf, sizeof buf);
        mc::log("Sejanus %u sees %d unconscious creature(s) and %d dead body(ies) within 8 tiles but %s: %s [%s, mood %u]",
                (unsigned) tag, creatures, bodies, noRoom ? "the game would not take them (no Prison / Lair / Graveyard room, "
                "room full or no path)" : "skips them", noRoom ? "no job started" : why, buf,
                (unsigned) at<uint32_t>(c + CSTATE, CS_MOOD));
    }

    // His fight is over: he leaves the fight group, or the enemy he was fighting is dead / unconscious / gone.
    // Then the retry timer is cleared (he looks at once) and he looks every 1 s for 10 s.
    void trackFight(uint8_t *c, uint32_t now) {
        uint16_t tag = at<uint16_t>(c, TAG);
        bool inFight = stateGroup(c) == GROUP_FIGHTING;
        const char *ended = nullptr;
        if (inFight) {
            g_inFight[tag] = 1;
            // only a live, conscious target is remembered: a fallen one would be re-stored every tick
            uint16_t ftag = at<uint16_t>(c, FIGHT_TARGET);
            uint8_t *ft0 = ftag ? creatureByTag(ftag) : nullptr;
            if (ft0 && at<int32_t>(ft0, HEALTH) > 0 && !(at<uint32_t>(ft0, FLAGS1) & F1_UNCONSCIOUS)
                && !(at<uint32_t>(ft0, FLAGS2) & F2_KNOCKED_OUT))
                g_fightTarget[tag] = ftag;
        } else if (g_inFight.erase(tag)) {
            ended = "he left the fight";
        }
        auto ft = g_fightTarget.find(tag);
        if (ft != g_fightTarget.end()) {
            uint8_t *t = creatureByTag(ft->second);
            if (!t || at<int32_t>(t, HEALTH) <= 0 || (at<uint32_t>(t, FLAGS1) & F1_UNCONSCIOUS) || (at<uint32_t>(t, FLAGS2) & F2_KNOCKED_OUT)) {
                if (!ended) ended = "his fight target fell";
                g_fightTarget.erase(ft);
            } else if (!inFight) {
                g_fightTarget.erase(ft);
            }
        }
        if (ended) {
            g_lastTry.erase(tag);
            g_skipScan.erase(tag);
            g_window[tag] = now + 1 + FIGHT_WINDOW_SECONDS * ticksPerSecond();
            mc::log("Sejanus %u: fight over (%s), looks for bodies now and every %u s for %u s (tick %u)", (unsigned) tag, ended,
                    (unsigned) TRY_FIGHT_SECONDS, (unsigned) FIGHT_WINDOW_SECONDS, (unsigned) now);
        }
    }

    void sejanusTick(uint8_t *c) {
        uint16_t tag = at<uint16_t>(c, TAG);
        // record flag +0x686 bit 0 makes idle_1 send him to state 10 every tick (1 -> 10 -> 1 loop): do nothing
        uint8_t *rec = at<uint8_t *>(c, RECORD);
        if (rec && (at<uint32_t>(rec, REC_FLAGS) & 1)) {
            static bool logged = false;
            if (!logged) { logged = true; mc::log("Sejanus %u: record +0x686 bit 0 is set, body dragging is off for him", (unsigned) tag); }
            return;
        }
        uint32_t now = gameTick();
        uint32_t st = at<uint32_t>(c, STATE_ID);
        bool active = g_active.count(tag) != 0;
        // only DRAGGING counts: CARRYING (+0x3C3) is also ordinary carried gold, which must never be dropped
        bool holding = at<uint16_t>(c, DRAGGING) != 0;
        uint32_t flags1 = at<uint32_t>(c, FLAGS1);
        trackFight(c, now);

        // fighting, possession, being picked up: the job ends at once
        if ((active || holding) && ((flags1 & (F1_POSSESSED | F1_IN_HAND | F1_LEAVING)) || stateGroup(c) == GROUP_FIGHTING
                                    || at<int32_t>(c, HEALTH) <= 0)) {
            abortJob(c, "fight, possession or hand");
            return;
        }
        // the Imp's carry states end in state 10 (the Imp's idle, with digging and claiming): never for him
        if (st == 10 || st == 11 || st == 12) {
            if (active || holding) abortJob(c, "carry ended (state 10/11/12)");
            ((set_state_fn) 0x00476D30)(c + CSTATE, 1, 0);
            return;
        }
        if (active) {
            bool grace = now + 1 - g_active[tag] < GRACE_SECONDS * ticksPerSecond();
            if (!grace && !inCarryState(effectiveState(c))) abortJob(c, "another state took over");
            return;
        }
        if (holding) { abortJob(c, "dragging a body without a job"); return; }
        auto win = g_window.find(tag);
        bool windowOn = win != g_window.end() && now + 1 < win->second;
        if (win != g_window.end() && !windowOn) g_window.erase(win);
        uint32_t interval = (windowOn ? TRY_FIGHT_SECONDS : TRY_SECONDS) * ticksPerSecond();
        auto it = g_lastTry.find(tag);
        if (it != g_lastTry.end() && now + 1 - it->second < interval) return;
        StateSnap from = snapState(c);   // the state he would be taken out of
        Why why = whyNot(c, from);
        bool enemy = false;
        if (why == W_NONE && enemyNear(c)) { why = W_ENEMY; enemy = true; }
        if (why != W_NONE) {
            if (enemy) g_lastTry[tag] = now + 1;   // enemyNear walks every creature: once per interval, not per tick
            logSkip(c, now, from, whyText(why), false, 0, 0);
            return;
        }
        g_lastTry[tag] = now + 1;
        g_seenCreatures = g_seenBodies = 0;
        bool creature = tryCreature(c);
        bool started = creature || tryBody(c);
        if (started) {
            g_active[tag] = now + 1;
            g_traceLines[tag] = 0;
            uint8_t *cs = c + CSTATE;
            char buf[160];
            describe(from, buf, sizeof buf);
            mc::log("Sejanus %u starts dragging a body (tick %u): %s, taken from [%s]%s; now in state %u (target state %u), mood %u, "
                    "hunger need %u, sleep need %u", (unsigned) tag, (unsigned) now, creature ? "unconscious creature" : "dead body",
                    buf, windowOn ? " (after a fight)" : "", (unsigned) at<uint32_t>(c, STATE_ID),
                    (unsigned) at<uint32_t>(cs, CS_UTILITY_STATE), (unsigned) at<uint32_t>(cs, CS_MOOD),
                    (unsigned) at<uint32_t>(cs, CS_HUNGER_NEED), (unsigned) at<uint32_t>(cs, CS_SLEEP_NEEDED));
        } else if (g_seenCreatures + g_seenBodies > 0) {
            logSkip(c, now, from, "", true, g_seenCreatures, g_seenBodies);
        }
    }

    void resetState() {
        g_active.clear(); g_lastTry.clear(); g_traceLines.clear(); g_window.clear(); g_fightTarget.clear(); g_inFight.clear();
        g_skipScan.clear(); g_skipLog.clear(); g_lastTick = 0;
    }

    // replaces `call 0x511180` (CWorld::fun_511180, ret, no stack args) in CGameComponent::mainGuiLoop, which runs
    // right before BOTH CWorld::loadLevel (0x52564B) and CWorld::_loadSaveFile (0x5255C8)
    void __fastcall onWorldLoad(void *world, void *) {
        resetState();
        ((void (__thiscall *)(void *)) 0x00511180)(world);
    }

    // The animation cave. At 0x0048C234 CCreature::sub_48BE50 (dragging branch) has
    //   B3 13 | 6A 13 | 88 5C 24 14     mov bl,0x13 ; push 0x13 ; mov [esp+0x14],bl      (slot 0x13 = Drink)
    // and continues at 0x0048C23C (call 0x494860). esi = creature, ecx = record (kept), eax/edx dead there.
    // Type 52 uses slot 0x12 (Unused18) instead; everyone else keeps 0x13.
    __declspec(naked) void dragAnimCave() {
        __asm {
            mov bl, 0x13
            cmp byte ptr [esi + 0x36F], 52
            jne L
            mov bl, 0x12
        L:
            movzx eax, bl
            push eax
            mov [esp + 0x14], bl
            push 0x0048C23C
            ret
        }
    }

    // ---- While his body job runs, the state dispatcher treats him as a worker ----
    // CState::fun_476FC0 (once per creature tick) starts with   ebx = record[+0x686] & 1   (0x476FE3: 83 E3 01 | 3B C5,
    // "and ebx,1 / cmp eax,ebp"). A creature with that bit (Imp, Dwarf, ...) skips the keeper AI in that function
    // (needs eat / sleep / pay in fun_477C20, mood job re-pick in fun_4782C0 / fun_4784C0, low health sleep); every other
    // creature runs it every tick, and it may replace any state of the job group (group 3 can be left for groups
    // 4,5,6,8..13: allowed-from masks in g_stateGroups). Sejanus has the bit clear (flags 0xA2098C96), the Imp has it
    // set (0xB000089F). The cave ORs 1 into ebx while his body job runs; nothing else reads ebx there but the
    // worker test at 0x477132 and the Imp-time statistics. esi = CState, eax = CState+0x44 and ebp = 0 are kept.
    uint32_t __fastcall dispatcherAsWorker(void *cs) {
        if (!cs || g_active.empty()) return 0;
        uint8_t *c = at<uint8_t *>((uint8_t *) cs, 8);
        if (!c || c[TYPE] != T_SEJANUS || !g_active.count(at<uint16_t>(c, TAG))) return 0;
        if (at<uint32_t>(c, FLAGS1) & (F1_POSSESSED | F1_IN_HAND | F1_LEAVING)) return 0;
        return stateGroup(c) == GROUP_FIGHTING ? 0 : 1;
    }

    // ---- Trace: who changes his state while the job runs ----
    // Start of CState::setCurrentState (0x476D30: 83 EC 10 53 55 | 56 8B F1 ...). ecx = CState, [esp] = caller,
    // [esp+4] = new state id. Logs for a Sejanus with a running job, at most MAX_TRACE_LINES per job.
    void __fastcall onSetState(void *cs, uint32_t caller, uint32_t newId) {
        if (!cs || g_active.empty()) return;
        uint8_t *c = at<uint8_t *>((uint8_t *) cs, 8);
        if (!c || c[TYPE] != T_SEJANUS) return;
        uint16_t tag = at<uint16_t>(c, TAG);
        auto job = g_active.find(tag);
        if (job == g_active.end()) return;
        int &n = g_traceLines[tag];
        if (n >= MAX_TRACE_LINES) return;
        ++n;
        bool ours = caller < 0x00400000 || caller >= 0x00800000;
        mc::log("Sejanus %u job +%u ticks: state %u (target %u) -> %u requested by %s%08X%s", (unsigned) tag,
                (unsigned) (gameTick() + 1 - job->second), (unsigned) at<uint32_t>((uint8_t *) cs, CS_STATE),
                (unsigned) at<uint32_t>((uint8_t *) cs, CS_UTILITY_STATE), (unsigned) newId, ours ? "the patch, " : "game code at ",
                (unsigned) caller, n == MAX_TRACE_LINES ? " (last line for this job)" : "");
    }

    void *g_dispatcherHelper = (void *) &dispatcherAsWorker;
    void *g_traceHelper = (void *) &onSetState;

    __declspec(naked) void dispatcherCave() {      // at 0x00476FE3, continues at 0x00476FE8
        __asm {
            and ebx, 1
            push eax
            push ecx
            push edx
            mov ecx, esi
            call dword ptr [g_dispatcherHelper]
            or ebx, eax
            pop edx
            pop ecx
            pop eax
            cmp eax, ebp
            push 0x00476FE8
            ret
        }
    }

    __declspec(naked) void stateTraceCave() {      // at 0x00476D30, continues at 0x00476D35
        __asm {
            pushfd
            push eax
            push ecx
            push edx
            mov edx, [esp + 16]       // caller (entry [esp] + the 16 bytes pushed above)
            mov eax, [esp + 20]       // new state id (first stack argument)
            push eax
            call dword ptr [g_traceHelper]   // __fastcall(cs, caller, id): pops its stack argument
            pop edx
            pop ecx
            pop eax
            popfd
            sub esp, 0x10             // the five bytes the jmp replaced: 83 EC 10 | 53 | 55
            push ebx
            push ebp
            push 0x00476D35
            ret
        }
    }

    int __fastcall creatureTick(uint8_t *c, void *) {
        int alive = g_prevTick(c);
        if (!alive || c[TYPE] != T_SEJANUS) return alive;
        uint32_t now = gameTick();
        if (now < g_lastTick) resetState();   // safety net (the load hooks do the real work)
        g_lastTick = now;
        sejanusTick(c);
        return alive;
    }

    bool writeBytes(uintptr_t where, const uint8_t *bytes, size_t n) {
        DWORD old;
        if (!VirtualProtect((void *) where, n, PAGE_EXECUTE_READWRITE, &old)) return false;
        memcpy((void *) where, bytes, n);
        VirtualProtect((void *) where, n, old, &old);
        FlushInstructionCache(GetCurrentProcess(), (void *) where, n);
        return true;
    }

    bool prologue(uintptr_t at, std::initializer_list<uint8_t> expect, const char *what) {
        std::vector<uint8_t> e(expect);
        if (memcmp((void *) at, e.data(), e.size()) != 0) {
            mc::log("NOT patched (sejanus drag): %s at %08X differs from the game's 1.70 bytes", what, (unsigned) at);
            return false;
        }
        return true;
    }
}

void patch::sejanus_drag::init() {
    bool ok = true;
    ok &= prologue(0x0046D810, {0x55, 0x8B, 0xEC, 0x83, 0xEC, 0x64, 0x53, 0x56}, "CState::fun_46D810");
    ok &= prologue(0x00468520, {0x8B, 0x44, 0x24, 0x04, 0x83, 0xEC, 0x10, 0x25}, "CState::sub_468520");
    ok &= prologue(0x0048B500, {0x55, 0x8B, 0xE9, 0x56, 0x57, 0x66, 0x8B, 0x85}, "CCreature::sub_48B500");
    ok &= prologue(0x0048B3A0, {0x83, 0xEC, 0x0C, 0x55, 0x8B, 0xE9, 0x56, 0x57}, "CCreature::sub_48B3A0");
    ok &= prologue(0x00508040, {0x8B, 0x54, 0x24, 0x04, 0x53, 0x8B, 0xC2, 0x25}, "MyTaskStack::sub_508040");
    ok &= prologue(0x00476D30, {0x83, 0xEC, 0x10, 0x53, 0x55, 0x56, 0x8B, 0xF1}, "CState::setCurrentState");
    ok &= prologue(0x0048DF10, {0x8B, 0x44, 0x24, 0x04, 0x85, 0xC0, 0x8A, 0x81}, "CCreature::setWillFight");
    ok &= prologue(0x0048DFA0, {0x8B, 0x44, 0x24, 0x04, 0x85, 0xC0, 0x8A, 0x81}, "CCreature::setWillBeAttacked");
    ok &= prologue(0x00508110, {0x8B, 0x54, 0x24, 0x04, 0x8B, 0xC2, 0x25, 0xFF}, "MyTaskStack::fun_508110");
    ok &= prologue(0x00478050, {0x8B, 0x41, 0x10, 0x33, 0xD2, 0x8D, 0x04, 0x80}, "CState::state group");
    ok &= prologue(0x00517490, {0x8B, 0x41, 0x04, 0x8B, 0x40, 0x04, 0xC3, 0x90}, "CWorld::game tick");
    ok &= prologue(0x004BF3D0, {0x8B, 0x44, 0x24, 0x04, 0x66, 0x3B, 0x41, 0x04}, "CPlayer::isAlly");
    ok &= prologue(0x00488840, {0x51, 0x8A, 0x91, 0x03, 0x04, 0x00, 0x00, 0x8B}, "CCreature::fun_488840 (low health)");
    if (!ok) { mc::log("sejanus drag: NOT patched at all"); return; }

    // the tick slot holds the game's 0x00488930, or molynx_abilities' hook (outside the game image)
    uint32_t cur = *(uint32_t *) 0x0066D538;
    bool game = cur == 0x00488930, hooked = cur != 0 && (cur < 0x00400000 || cur >= 0x00800000);
    if (!game && !hooked) { mc::log("NOT patched sejanus drag: CCreature tick slot holds %08X", (unsigned) cur); return; }
    g_prevTick = (tick_fn) (uintptr_t) cur;
    uint32_t hook = (uint32_t) (uintptr_t) creatureTick;
    if (!writeBytes(0x0066D538, (uint8_t *) &hook, 4)) { mc::log("NOT patched sejanus drag: VirtualProtect failed on the tick slot"); return; }

    // new level / loaded save: forget the job maps (the call sites are byte-checked: call 0x511180)
    int loads = 0;
    for (uintptr_t site : {(uintptr_t) 0x005255C8, (uintptr_t) 0x0052564B}) {
        uint8_t expect[5] = {0xE8}, now5[5];
        uint32_t rel = (uint32_t) (0x00511180 - (site + 5));
        memcpy(expect + 1, &rel, 4);
        if (memcmp((void *) site, expect, 5) != 0) { mc::log("NOT patched (sejanus drag): world-load call at %08X differs", (unsigned) site); continue; }
        now5[0] = 0xE8;
        uint32_t rel2 = (uint32_t) ((uintptr_t) onWorldLoad - (site + 5));
        memcpy(now5 + 1, &rel2, 4);
        if (writeBytes(site, now5, 5)) ++loads;
    }

    // dragging animation: Sejanus uses slot 0x12 (Unused18), everyone else stays on 0x13 (Drink)
    int anim = 0;
    {
        const uint8_t expect[8] = {0xB3, 0x13, 0x6A, 0x13, 0x88, 0x5C, 0x24, 0x14};
        if (memcmp((void *) 0x0048C234, expect, 8) != 0) {
            mc::log("NOT patched (sejanus drag): drag animation bytes at 0048C234 differ; he plays his Drink clip");
        } else {
            uint8_t jmp[8] = {0xE9, 0, 0, 0, 0, 0x90, 0x90, 0x90};
            uint32_t rel = (uint32_t) ((uintptr_t) dragAnimCave - (0x0048C234 + 5));
            memcpy(jmp + 1, &rel, 4);
            if (writeBytes(0x0048C234, jmp, 8)) anim = 1;
        }
    }
    // dispatcher: Sejanus counts as a worker while his body job runs (5 bytes: and ebx,1 / cmp eax,ebp)
    int disp = 0;
    {
        const uint8_t expect[9] = {0x83, 0xE3, 0x01, 0x3B, 0xC5, 0x89, 0x5C, 0x24, 0x10};
        if (memcmp((void *) 0x00476FE3, expect, 9) != 0) {
            mc::log("NOT patched (sejanus drag): dispatcher bytes at 00476FE3 differ; the game's keeper AI may interrupt his job");
        } else {
            uint8_t jmp[5] = {0xE9};
            uint32_t rel = (uint32_t) ((uintptr_t) dispatcherCave - (0x00476FE3 + 5));
            memcpy(jmp + 1, &rel, 4);
            if (writeBytes(0x00476FE3, jmp, 5)) disp = 1;
        }
    }
    // trace: every setCurrentState on a Sejanus with a running job is logged
    int trace = 0;
    {
        const uint8_t expect[8] = {0x83, 0xEC, 0x10, 0x53, 0x55, 0x56, 0x8B, 0xF1};
        if (memcmp((void *) 0x00476D30, expect, 8) != 0) {
            mc::log("NOT patched (sejanus drag): setCurrentState bytes at 00476D30 differ; no state trace");
        } else {
            uint8_t jmp[5] = {0xE9};
            uint32_t rel = (uint32_t) ((uintptr_t) stateTraceCave - (0x00476D30 + 5));
            memcpy(jmp + 1, &rel, 4);
            if (writeBytes(0x00476D30, jmp, 5)) trace = 1;
        }
    }
    mc::log("sejanus drag: tick hook 1/1, world-load hooks %d/2, drag animation slot hook %d/1, dispatcher worker hook %d/1, "
            "state trace hook %d/1 patched (chained after %s), 13 game functions byte-checked", loads, anim, disp, trace,
            game ? "the game's tick" : "molynx_abilities");
}
