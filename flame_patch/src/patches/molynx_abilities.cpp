//
// Molynx mod (https://github.com/FrimpFrog/molynx-dk2-mod), GPL-3.0.
//
// Creature abilities the game's data cannot express (DKII.EXE 1.70, run by Flame f6e2a3d).
// Every address was read in the game's disassembly; every write checks the game's own bytes
// first and logs "NOT patched" to flame\molynx.log if they differ, so a different game build
// leaves the game untouched. The effects key on creature spell ids and creature types that only
// the mod's data has, so vanilla creatures behave exactly as before.
//
// 1. Sanctus Bell (creature spell 46, the Tithe Friar's)
//    When the spell fires, every ENEMY creature within 3 tiles of the caster loses Invisible
//    (CCreature +0x44F, set by shot process type 20: Thief / Rogue Invisible) and Conceal
//    (+0x449, process type 14). Clearing the timers is what their natural expiry does: the
//    game's own per-tick code (CCreature::fun_48E160) then shows the creature and makes it
//    attackable again. No damage, stun or buff. The record's heal-1 shot still fires (sound
//    and sparkle only). Cooldown is the record's 30 s.
//    The AI: the vanilla fight AI no longer picks spell 46 by itself; instead this patch rings
//    it when an enemy (visible or not) is within 4 tiles, or when the caster lost health in the
//    last 3 s. Same instance (0x10) and animation as any creature spell.
// 2. White Hart (creature spells 44 Charge, 45 Charge Shove)
//    Charge: the vanilla fight AI no longer picks spell 44 by itself; this patch casts it (Haste
//    on himself) when his fight target is between 2 tiles and the spell's range (5 tiles).
//    Charge Shove: the record's Wind shot as before (its knockback), plus 300 damage to the
//    target when the shove fires (the game's processTakeDamage, credited to his keeper/player).
//    While hasted, he also throws the shove as soon as his target is in reach.
// 3. The Goblin grows up (creature 7 -> creature 56, the Elder Goblin)
//    A keeper's Goblin that reaches level 6 through experience sulks in his Lair (the game's own
//    sulk job, 15) for 60 s, then a new Elder Goblin is made on his spot with his name, level,
//    experience, gold, owner, facing and map-script trigger, and the Goblin is removed the way the
//    game removes a dead creature, with no body, death sound or effects (LeaveNoTrace).
//    Never through the Portal (the Elder's record has no Portal flag).
//
// 4. Time Slow (creature spell 49, the Time Mage's). The slow walk is the game's own (shot
//    process type 4: a third of the speed for 4 s) and the clock on the floor is the shot's hit
//    effect, both plain data. This patch adds what the data cannot say: the slowed creature also
//    acts at half its rate (its recharges and the instances it runs: the game's own per-creature
//    rate, +0x3AF + +0x3B3, whose second half every tick works out afresh); while the mage winds
//    the spell up a clock (effect 417) turns backwards under him; and the clock of the hit (effect
//    416) follows the slowed creature instead of staying where it was hit.
//
// Hooks (address: expected bytes -> new bytes)
//   0x0069E894              shot process type 4 (speed, 0x004AE000) -> shotSpeed
//   0x0043BFF7              E8 84 8E FF FF (call CEffect::fun_434E80, once a picture) -> effectFrame
//   0x0045CCBD, 0x0045CCEB  E8 rel32 (call CCreature::fun_48C800, "spell ready") inside
//                           CCreature::fun_45CB00, the fight AI's spell choice -> aiSpellReady
//   0x006E432E/4B/68        instance table callbacks for instances 14, 15, 16 (the creature-spell
//                           fire functions 0x4982B0, 0x4984D0, 0x498870; filled by the game's
//                           static initialiser before Flame starts) -> fire wrappers
//   0x004579D4              E8 47 37 03 00 (call level-up inside add-experience) -> levelUpFromExperience
//   0x0066D538              CCreature vtable +0x14 (tick) 0x00488930 -> creatureTick
//

#include <Windows.h>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
#include "patches/molynx_abilities.h"
#include "patches/molynx_creatures.h"

namespace {
    namespace mc = patch::molynx_creatures;

    // ------------------------------------------------------------------ ids and tuning
    constexpr uint8_t SP_CHARGE = 44, SP_SHOVE = 45, SP_BELL = 46, SP_TIME_SLOW = 49;    // CreatureSpells ids (mod data)
    constexpr uint8_t T_GOBLIN = 7, T_ELDER_GOBLIN = 56;               // Creatures ids (Flame entities_type.h: Goblin 7)
    constexpr int32_t TILE = 4096;                                      // world units per tile
    constexpr int32_t BELL_TRIGGER = 4 * TILE, BELL_REVEAL = 3 * TILE;
    constexpr uint32_t BELL_HIT_MEMORY_S = 3;
    constexpr int32_t CHARGE_MIN = 2 * TILE, CHARGE_MAX_DEFAULT = 5 * TILE;
    constexpr int32_t SHOVE_REACH_EXTRA = TILE / 2, SHOVE_RANGE_DEFAULT = TILE;
    constexpr int SHOVE_DAMAGE = 300;
    constexpr uint8_t GROW_LEVEL = 6;
    constexpr uint32_t SULK_SECONDS = 60, SULK_RETRY_SECONDS = 5;

    // ------------------------------------------------------------------ CCreature layout
    enum : uint32_t {
        TAG = 0x04, NEXT = 0x08 /*u16, collection list*/, THING_TYPE = 0x12 /*0 = creature*/, POS = 0x1A /*3 x i32*/,
        OWNER = 0x28 /*u16 player tag*/, PLAYER = 0x2A /*CPlayer* */, HEALTH = 0x40 /*i32*/, FACING = 0xF4 /*u16*/,
        CSTATE = 0x24E, STATE_ID = 0x25E, TYPE = 0x36F /*u8*/, DATA = 0x370 /*MyCreatureDataObj* */,
        INST_SLOT = 0x399, INST_TARGET = 0x39D, LAIR = 0x3B7, PRISON_OWNER = 0x3CB, FLAGS1 = 0x3E6, FLAGS2 = 0x3EA,
        GOLD = 0x3FB, EXP = 0x3FF, LEVEL = 0x403 /*u8*/, TRIGGER = 0x419, LAST_FIRED = 0x41B /*u32[3]*/,
        INVULNERABLE = 0x445, FROZEN = 0x447, CONCEALED = 0x449, CHICKEN = 0x44B, INVISIBLE = 0x44F,
        COUNTDOWN = 0x4B3, NAME = 0x4ED, FIGHT_TARGET = 0x502 /*u16*/,
    };
    // MyCreatureDataObj: spell slots (MyCreatureDataObj::sub_4943F0): count u8 at +0x789,
    // slot i at +0x5E1 + 19 * i: spell id u8 +0, level available u8 +1
    enum : uint32_t { DATA_SPELLS = 0x5E1, DATA_SPELL_SIZE = 19, DATA_SPELL_COUNT = 0x789 };
    // runtime creature spell (CWorld vtable +0xE8, filled by sub_4F7860): range i32 at +0x31
    enum : uint32_t { SPELL_RANGE = 0x31 };
    // Flame src/dk2/entities/creature_state.h
    constexpr uint32_t F1_IN_HAND = 0x1, F1_PORTAL_LIMIT = 0x2, F1_DEAD_BODY = 0x20, F1_LEAVE_NO_TRACE = 0x40,
                       F1_POSSESSED = 0x80, F1_LEAVING = 0x4000, F1_PIT_FIGHTER = 0x8000, F1_DYING = 0x200000;
    constexpr uint32_t F2_KNOCKED_OUT = 0x400, F2_HASTED = 0x8000;
    // states (sgmap names) and state groups (CState::fun_478050)
    constexpr uint32_t ST_SULKING = 0x55;   // CState::setJob__sulking_482EF0 -> gotoRoom(lair room, 0x55, ..)
    constexpr int GROUP_IMPRISONED = 0xE, GROUP_FIGHTING = 0x16;
    constexpr int JOB_SULK = 15;            // CState::setJobId jump table entry 15 -> setJob__sulking_482EF0
    constexpr int INST_SPELL = 0x10;        // instance type of a creature spell cast at a target

    // ------------------------------------------------------------------ the game's functions
    typedef uint32_t (__thiscall *game_tick_fn)(void *world);                                   // 0x00517490
    typedef uint32_t (__thiscall *level_up_fn)(void *c);                                        // 0x0048B120
    typedef int (__thiscall *tick_fn)(void *c);                                                 // 0x00488930
    typedef int (__thiscall *create2_fn)(void *coll, uint32_t type, uint32_t owner, int32_t *pos, void **out); // 0x004B78D0
    typedef int (__thiscall *set_job_fn)(void *cstate, int job);                                // 0x00478800
    typedef int (__thiscall *state_group_fn)(void *cstate);                                     // 0x00478050
    typedef void (__thiscall *set_trigger_fn)(void *c, uint32_t id);                            // 0x0049A950
    typedef uint32_t (__thiscall *set_seen_fn)(void *player, uint32_t type);                    // 0x004C04A0
    typedef int (__thiscall *start_instance_fn)(void *c, int type, int repeat, int a, int b, int d); // 0x004969D0
    typedef int (__thiscall *instance_active_fn)(void *c);                                      // 0x00496D00
    typedef int (__thiscall *spell_ready_fn)(void *c, void *data, uint32_t slot);               // 0x0048C800
    typedef int (__thiscall *can_buff_fn)(void *c, uint32_t spellId);                           // 0x0049A7A0
    typedef int (__thiscall *take_damage_fn)(void *thing, int amount, uint32_t playerTag, int unk); // 0x004B2CE0
    typedef int (__thiscall *is_ally_fn)(void *player, uint32_t playerTag);                     // 0x004BF3D0
    typedef void (__thiscall *count_attack_fn)(void *c);                                        // 0x0048F3E0
    typedef int (__thiscall *fire_fn)(void *c);                                                 // 0x004982B0 / 4D0 / 870
    typedef uint8_t *(__thiscall *by_id_fn)(void *world, uint32_t id);                          // CWorld vtable +0xC0 / +0xE8

    void **const g_pWorld = (void **) 0x006E5050;
    uint8_t *const g_sceneObjectsPresent = (uint8_t *) 0x006ED540;   // [4096]
    uint8_t **const g_sceneObjects = (uint8_t **) 0x006EE540;        // [4096]
    uint16_t neutralPlayer() { return *(uint16_t *) 0x006F2548; }
    uint16_t goodPlayer() { return *(uint16_t *) 0x006F254C; }
    uint32_t ticksPerSecond() {                                      // seconds -> game ticks (CShot::sub_4AE380)
        uint32_t t = *(uint32_t *) 0x006F2590;
        return t ? t : 4;
    }

    template<class T> T &at(uint8_t *p, uint32_t off) { return *(T *) (p + off); }
    void **vtable(void *obj) { return *(void ***) obj; }
    void *world() { return *g_pWorld; }
    uint32_t gameTick() { void *w = world(); return w ? ((game_tick_fn) 0x00517490)(w) : 0; }
    uint8_t *creatureData(uint32_t type) { void *w = world(); return w ? ((by_id_fn) vtable(w)[0xC0 / 4])(w, type) : nullptr; }
    uint8_t *spellData(uint32_t id) { void *w = world(); return w ? ((by_id_fn) vtable(w)[0xE8 / 4])(w, id) : nullptr; }

    uint8_t *creatureByTag(uint32_t tag) {
        tag &= 0xFFFF;
        if (tag == 0 || tag >= 4096 || !g_sceneObjectsPresent[tag]) return nullptr;
        uint8_t *t = g_sceneObjects[tag];
        return (t && at<uint32_t>(t, THING_TYPE) == 0) ? t : nullptr;
    }

    // every creature, walked the way MyCreatureCollection::tick (0x4B7830) walks its 8 lists
    template<class F> void forEachCreature(F f) {
        void *w = world();
        if (!w) return;
        uint8_t *coll = (uint8_t *) w + 8;
        for (int list = 0; list < 8; ++list) {
            uint16_t tag = at<uint16_t>(coll, 2 * list);
            for (int guard = 0; tag != 0 && tag < 4096 && guard < 4096; ++guard) {
                uint8_t *c = g_sceneObjects[tag];
                if (!c) break;
                uint16_t next = at<uint16_t>(c, NEXT);
                if (at<uint32_t>(c, THING_TYPE) == 0) f(c);
                tag = next;
            }
        }
    }

    int stateGroup(uint8_t *c) { return ((state_group_fn) 0x00478050)(c + CSTATE); }
    bool instanceActive(uint8_t *c) { return ((instance_active_fn) 0x00496D00)(c) != 0; }

    // the creature's spell slot holding `spell` that his level allows, or -1
    int spellSlot(uint8_t *c, uint8_t spell) {
        uint8_t *data = at<uint8_t *>(c, DATA);
        if (!data) return -1;
        uint32_t n = data[DATA_SPELL_COUNT];
        for (uint32_t s = 0; s < n && s < 3; ++s) {
            uint8_t *e = data + DATA_SPELLS + DATA_SPELL_SIZE * s;
            if (e[0] == spell && e[1] <= c[LEVEL]) return (int) s;
        }
        return -1;
    }

    uint8_t spellInSlot(uint8_t *data, uint32_t slot) {
        if (!data || slot >= 3 || slot >= data[DATA_SPELL_COUNT]) return 0;
        return data[DATA_SPELLS + DATA_SPELL_SIZE * slot];
    }

    bool spellReady(uint8_t *c, int slot) {
        return ((spell_ready_fn) 0x0048C800)(c, at<uint8_t *>(c, DATA), (uint32_t) slot) != 0;
    }

    int32_t spellRange(uint8_t spell, int32_t fallback) {
        uint8_t *s = spellData(spell);
        int32_t r = s ? at<int32_t>(s, SPELL_RANGE) : 0;
        return r > 0 ? r : fallback;
    }

    int64_t dist2(uint8_t *a, uint8_t *b) {
        int64_t dx = (int64_t) at<int32_t>(a, POS) - at<int32_t>(b, POS);
        int64_t dy = (int64_t) at<int32_t>(a, POS + 4) - at<int32_t>(b, POS + 4);
        return dx * dx + dy * dy;
    }
    bool within(uint8_t *a, uint8_t *b, int32_t r) { return dist2(a, b) <= (int64_t) r * r; }

    // alive, on the map, not held, not dying, not anybody's prisoner
    bool onTheField(uint8_t *c) {
        return at<int32_t>(c, HEALTH) > 0 && !(at<uint32_t>(c, FLAGS1) & (F1_IN_HAND | F1_DYING))
               && at<uint16_t>(c, PRISON_OWNER) == 0;
    }

    // `o` belongs to a player who is neither `self`'s owner, an ally of his (CPlayer::isAlly) nor neutral
    bool isEnemyOf(uint8_t *self, uint8_t *o) {
        if (o == self) return false;
        uint16_t own = at<uint16_t>(o, OWNER), mine = at<uint16_t>(self, OWNER);
        if (own == mine || own == neutralPlayer() || own == 0 || own >= 4096 || !g_sceneObjectsPresent[own]) return false;
        void *player = at<void *>(self, PLAYER);
        return !(player && ((is_ally_fn) 0x004BF3D0)(player, own));
    }

    // may the AI start a spell instance for him now
    bool canCast(uint8_t *c) {
        if (at<int32_t>(c, HEALTH) <= 0) return false;
        if (at<uint32_t>(c, FLAGS1) & (F1_IN_HAND | F1_POSSESSED | F1_DYING | F1_LEAVING)) return false;
        if (at<uint32_t>(c, FLAGS2) & F2_KNOCKED_OUT) return false;
        if (at<uint16_t>(c, FROZEN) || at<uint16_t>(c, CHICKEN) || at<uint16_t>(c, PRISON_OWNER)) return false;
        if (at<uint32_t>(c, COUNTDOWN)) return false;
        if (stateGroup(c) == GROUP_IMPRISONED) return false;
        return !instanceActive(c);
    }

    // The patch's own casts start the instance a creature spell uses (as the fight state does,
    // CState::fun_45F030 at 0x45FB96). A state may cancel it before it fires; then the spell is
    // still ready, so wait 2 s before trying again rather than restarting it every tick.
    constexpr uint32_t RETRY_SECONDS = 2;
    std::unordered_map<uint16_t, uint32_t> g_lastStart;  // by creature tag: game tick + 1

    bool startSpell(uint8_t *c, int slot, uint16_t targetTag) {
        uint16_t tag = at<uint16_t>(c, TAG);
        uint32_t now = gameTick();
        auto it = g_lastStart.find(tag);
        if (it != g_lastStart.end() && now + 1 - it->second < RETRY_SECONDS * ticksPerSecond()) return false;
        if (((start_instance_fn) 0x004969D0)(c, INST_SPELL, 1, slot, targetTag, 0) == 0) return false;
        g_lastStart[tag] = now + 1;
        return true;
    }

    // ------------------------------------------------------------------ 1. Sanctus Bell
    struct Watch { int32_t hp; uint8_t type; uint32_t hitTick; };
    std::unordered_map<uint16_t, Watch> g_bellWatch;     // by creature tag; lookups only (deterministic)

    void ringBell(uint8_t *c) {
        int revealed = 0;
        forEachCreature([&](uint8_t *o) {
            if (!isEnemyOf(c, o) || !within(c, o, BELL_REVEAL) || at<int32_t>(o, HEALTH) <= 0) return;
            if (at<uint16_t>(o, INVISIBLE) == 0 && at<uint16_t>(o, CONCEALED) == 0) return;
            at<uint16_t>(o, INVISIBLE) = 0;
            at<uint16_t>(o, CONCEALED) = 0;
            ++revealed;
            mc::log("Sanctus Bell: creature %u (type %u, player %u) is visible again", (unsigned) at<uint16_t>(o, TAG),
                    (unsigned) o[TYPE], (unsigned) at<uint16_t>(o, OWNER));
        });
        mc::log("Sanctus Bell rung by creature %u (type %u) at tick %u: %d revealed", (unsigned) at<uint16_t>(c, TAG),
                (unsigned) c[TYPE], (unsigned) gameTick(), revealed);
    }

    void bellAi(uint8_t *c) {
        int slot = spellSlot(c, SP_BELL);
        if (slot < 0) return;
        uint16_t tag = at<uint16_t>(c, TAG);
        int32_t hp = at<int32_t>(c, HEALTH);
        uint32_t now = gameTick();
        auto it = g_bellWatch.find(tag);
        if (it == g_bellWatch.end() || it->second.type != c[TYPE]) {
            it = g_bellWatch.insert_or_assign(tag, Watch{hp, c[TYPE], 0}).first;
        } else if (hp < it->second.hp) {
            it->second.hitTick = now + 1;                // + 1: 0 means never
        }
        it->second.hp = hp;
        bool hit = it->second.hitTick != 0 && now + 1 - it->second.hitTick <= BELL_HIT_MEMORY_S * ticksPerSecond();
        if (!canCast(c) || !spellReady(c, slot)) return;
        bool enemyNear = false;
        if (!hit) {
            forEachCreature([&](uint8_t *o) {
                if (!enemyNear && onTheField(o) && isEnemyOf(c, o) && within(c, o, BELL_TRIGGER)) enemyNear = true;
            });
        }
        if (!hit && !enemyNear) return;
        if (startSpell(c, slot, tag)) {
            it->second.hitTick = 0;
            mc::log("Sanctus Bell: creature %u starts ringing (%s)", (unsigned) tag, hit ? "he was hit" : "enemy within 4 tiles");
        }
    }

    // ------------------------------------------------------------------ 2. Charge and Charge Shove
    void shoveHit(uint8_t *c) {
        uint8_t *t = creatureByTag(at<uint32_t>(c, INST_TARGET));
        if (!t || !onTheField(t) || !isEnemyOf(c, t)) return;
        if (!within(c, t, spellRange(SP_SHOVE, SHOVE_RANGE_DEFAULT) + 2 * TILE)) return;
        if (at<uint16_t>(t, INVULNERABLE)) return;               // as melee (CCreature::processDealDamage)
        ((take_damage_fn) 0x004B2CE0)(t, -SHOVE_DAMAGE, at<uint16_t>(c, OWNER), 0);
        mc::log("Charge Shove: creature %u hits creature %u for %d", (unsigned) at<uint16_t>(c, TAG),
                (unsigned) at<uint16_t>(t, TAG), SHOVE_DAMAGE);
    }

    uint8_t *fightTarget(uint8_t *c) {
        uint8_t *t = creatureByTag(at<uint16_t>(c, FIGHT_TARGET));
        return (t && onTheField(t) && isEnemyOf(c, t)) ? t : nullptr;
    }

    void chargeAi(uint8_t *c) {
        int charge = spellSlot(c, SP_CHARGE), shove = spellSlot(c, SP_SHOVE);
        if (charge < 0 && shove < 0) return;
        if (stateGroup(c) != GROUP_FIGHTING || !canCast(c)) return;
        uint8_t *t = fightTarget(c);
        if (!t) return;
        uint16_t tag = at<uint16_t>(c, TAG);
        if (charge >= 0 && !within(c, t, CHARGE_MIN - 1) && within(c, t, spellRange(SP_CHARGE, CHARGE_MAX_DEFAULT))
            && spellReady(c, charge) && ((can_buff_fn) 0x0049A7A0)(c, SP_CHARGE)) {
            if (startSpell(c, charge, tag))
                mc::log("Charge: creature %u charges creature %u", (unsigned) tag, (unsigned) at<uint16_t>(t, TAG));
            return;
        }
        if (shove >= 0 && (at<uint32_t>(c, FLAGS2) & F2_HASTED)
            && within(c, t, spellRange(SP_SHOVE, SHOVE_RANGE_DEFAULT) + SHOVE_REACH_EXTRA) && spellReady(c, shove)) {
            if (startSpell(c, shove, at<uint16_t>(t, TAG))) {
                ((count_attack_fn) 0x0048F3E0)(c);               // as the fight state does for an attack spell
                mc::log("Charge Shove: creature %u shoves creature %u", (unsigned) tag, (unsigned) at<uint16_t>(t, TAG));
            }
        }
    }

    // The fight AI's two "is this spell ready" calls (CCreature::fun_45CB00): spells 44 and 46 are
    // never ready for it, so only the patch's own rules above cast them. Everything else: the game's answer.
    int __fastcall aiSpellReady(uint8_t *c, void *, uint8_t *data, uint32_t slot) {
        uint8_t id = spellInSlot(data, slot);
        if (id == SP_CHARGE || id == SP_BELL) return 0;
        return ((spell_ready_fn) 0x0048C800)(c, data, slot);
    }

    // After a creature-spell instance has fired (the callback returned 0: done).
    void afterFire(uint8_t *c, bool targeted) {
        uint32_t slot = at<uint32_t>(c, INST_SLOT);
        uint8_t id = spellInSlot(at<uint8_t *>(c, DATA), slot);
        if (id != SP_BELL && id != SP_CHARGE && id != SP_SHOVE) return;
        at<uint32_t>(c, LAST_FIRED + 4 * slot) = gameTick();     // the cooldown runs from the moment it fired
        if (id == SP_BELL) ringBell(c);
        else if (id == SP_SHOVE && targeted) shoveHit(c);
    }

    int __fastcall fire14(uint8_t *c, void *) {   // CCreature::sub_4982B0
        int r = ((fire_fn) 0x004982B0)(c);
        if (r == 0) afterFire(c, false);
        return r;
    }
    int __fastcall fire15(uint8_t *c, void *) {   // CCreature::sub_4984D0 (possessed, no target)
        int r = ((fire_fn) 0x004984D0)(c);
        if (r == 0) afterFire(c, false);
        return r;
    }
    int __fastcall fire16(uint8_t *c, void *) {   // CCreature::sub_498870 (at a target: AI and possessed)
        int r = ((fire_fn) 0x00498870)(c);
        if (r == 0) afterFire(c, true);
        return r;
    }

    // ------------------------------------------------------------------ 3. the Goblin grows up
    struct Pending { uint16_t owner; uint32_t sulked; uint32_t lastTry; uint32_t freeTicks; };
    std::unordered_map<uint16_t, Pending> g_pending;     // by creature tag; lookups only (deterministic)

    bool elderExists() { return creatureData(T_ELDER_GOBLIN) != nullptr; }

    bool isKeeperGoblin(uint8_t *c) {
        uint16_t o = at<uint16_t>(c, OWNER);
        return c[TYPE] == T_GOBLIN && o != goodPlayer() && o != neutralPlayer();
    }

    // replaces `call 0x48B120` at 0x004579D4 (CCreature::fun_457880, the only level-up experience causes)
    uint32_t __fastcall levelUpFromExperience(uint8_t *c, void *) {
        uint32_t r = ((level_up_fn) 0x0048B120)(c);
        uint8_t level = (uint8_t) r;
        if (isKeeperGoblin(c) && level >= GROW_LEVEL && elderExists()) {
            uint16_t tag = at<uint16_t>(c, TAG);
            if (g_pending.find(tag) == g_pending.end()) {
                g_pending[tag] = Pending{at<uint16_t>(c, OWNER), 0, 0, 0};
                mc::log("Goblin %u reached level %u: he will sulk, then grow up", (unsigned) tag, (unsigned) level);
            }
        }
        return r;
    }

    bool busy(uint8_t *c) {
        if (at<int32_t>(c, HEALTH) <= 0) return true;
        if (at<uint32_t>(c, FLAGS1) & (F1_IN_HAND | F1_POSSESSED | F1_PIT_FIGHTER | F1_DYING | F1_LEAVING)) return true;
        if (at<uint16_t>(c, PRISON_OWNER) || at<uint32_t>(c, COUNTDOWN)) return true;
        int g = stateGroup(c);
        return g == GROUP_IMPRISONED || g == GROUP_FIGHTING;
    }

    bool isFree(uint32_t st) {   // idle_1, doingNothing_2..5, wandering_86/87, idle_90
        return st == 1 || st == 2 || st == 3 || st == 4 || st == 5 || st == 86 || st == 87 || st == 90;
    }

    bool growUp(uint8_t *gob) {
        int32_t pos[3];
        memcpy(pos, gob + POS, sizeof pos);
        uint8_t *elder = nullptr;
        void *coll = (uint8_t *) world() + 8;
        if (!((create2_fn) 0x004B78D0)(coll, T_ELDER_GOBLIN, at<uint16_t>(gob, OWNER), pos, (void **) &elder) || !elder) {
            return false;                                    // creature cap or no record: he stays a Goblin, try later
        }
        for (uint8_t l = 1; l < gob[LEVEL] && elder[LEVEL] < gob[LEVEL]; ++l) ((level_up_fn) 0x0048B120)(elder);
        at<uint32_t>(elder, EXP) = at<uint32_t>(gob, EXP);
        at<uint32_t>(elder, GOLD) = at<uint32_t>(gob, GOLD);
        at<uint32_t>(gob, GOLD) = 0;
        at<uint16_t>(elder, NAME) = at<uint16_t>(gob, NAME);
        at<uint16_t>(elder, FACING) = at<uint16_t>(gob, FACING);
        ((set_trigger_fn) 0x0049A950)(elder, at<uint16_t>(gob, TRIGGER));
        at<uint32_t>(elder, FLAGS1) |= at<uint32_t>(gob, FLAGS1) & F1_PORTAL_LIMIT;
        if (void *player = at<void *>(elder, PLAYER)) ((set_seen_fn) 0x004C04A0)(player, T_ELDER_GOBLIN);
        uint32_t &f = at<uint32_t>(gob, FLAGS1);
        f = (f & ~F1_DEAD_BODY) | F1_LEAVE_NO_TRACE;     // CCreature::_reset: no body, sound or effects
        mc::log("Goblin %u grew up: Elder Goblin %u, level %u, player %u", (unsigned) at<uint16_t>(gob, TAG),
                (unsigned) at<uint16_t>(elder, TAG), (unsigned) elder[LEVEL], (unsigned) at<uint16_t>(elder, OWNER));
        return true;
    }

    // returns false when the Goblin must be removed (he has grown up)
    bool goblinTick(uint8_t *c) {
        uint16_t tag = at<uint16_t>(c, TAG);
        uint32_t st = at<uint32_t>(c, STATE_ID);
        auto it = g_pending.find(tag);
        if (it == g_pending.end()) {                         // a save made mid-sulk: adopt him again
            if (st != ST_SULKING || c[LEVEL] < GROW_LEVEL || !isKeeperGoblin(c) || !elderExists()) return true;
            it = g_pending.insert_or_assign(tag, Pending{at<uint16_t>(c, OWNER), 0, 0, 0}).first;
        }
        Pending &p = it->second;
        if (!isKeeperGoblin(c) || c[LEVEL] < GROW_LEVEL || p.owner != at<uint16_t>(c, OWNER)) {
            g_pending.erase(it);                             // tag reused, converted, or not a Goblin any more
            return true;
        }
        if (busy(c)) return true;
        uint32_t tps = ticksPerSecond();
        if (isFree(st) && p.freeTicks < ~0u) ++p.freeTicks;
        // no Lair, or 3 minutes free without ever getting to sulk in it (no way there): he sulks where he stands
        bool noLair = at<uint16_t>(c, LAIR) == 0 || p.freeTicks >= 3 * SULK_SECONDS * tps;
        if (st == ST_SULKING || (noLair && isFree(st))) {
            if (++p.sulked >= SULK_SECONDS * tps) {
                if (growUp(c)) { g_pending.erase(tag); return false; }
                p.sulked = SULK_SECONDS * tps - SULK_RETRY_SECONDS * tps;   // try again in 5 s
            }
        } else if (!noLair && isFree(st)) {
            uint32_t now = gameTick();
            if (p.lastTry == 0 || now - p.lastTry >= SULK_RETRY_SECONDS * tps) {
                p.lastTry = now ? now : 1;
                ((set_job_fn) 0x00478800)(c + CSTATE, JOB_SULK);   // walks to his Lair, then state 0x55
            }
        }
        return true;
    }

    // ------------------------------------------------------------------ the creature tick
    // replaces CCreature vtable +0x14 (0x0066D538 -> 0x00488930); MyCreatureCollection::tick calls
    // vtable +0x20 (setHealth0) when it returns 0, and removes the creature in its second pass
    // the game tick starts again at each level: forget every creature the maps remember
    uint32_t g_lastTick = 0;
    void forgetOnNewLevel() {
        uint32_t now = gameTick();
        if (now < g_lastTick) {
            g_bellWatch.clear();
            g_lastStart.clear();
            g_pending.clear();
        }
        g_lastTick = now;
    }

    // ------------------------------------------------------------------ 4. Time Slow
    constexpr uint16_t FX_CLOCK = 416, FX_WINDING = 417;               // Effects ids (mod data)
    enum : uint32_t { FX_ID = 0x105 /*u16*/, FX_POS = 0xD6 /*3 x i32*/, SPEED_TIMER = 0x459 /*u16*/,
                      FX_WIDTH = 0x2A, FX_HEIGHT = 0x2E /*i32 scales, 4096 = 1*/, FX_LEFT = 0x10B, FX_AGE = 0x10F /*u32, 20 a second*/ };
    constexpr int32_t FX_SMALL = 1229;                                 // the size a clock opens from and closes to
    constexpr uint32_t F2_SLOWED = 0x10000;                            // CCreature +0x3EA, set by shot process type 4
    typedef int (__thiscall *effect_fn)(void *world, uint32_t effect, uint32_t owner, int32_t *pos, uint16_t *facing, uint32_t *out); // CWorld vtable +0x38C
    typedef int (__thiscall *effect_frame_fn)(void *effect, uint32_t a, uint32_t steps);        // 0x00434E80
    typedef void (__thiscall *effect_move_fn)(void *effect, int32_t *pos);                      // 0x00446C70
    std::unordered_map<uint16_t, uint32_t> g_windings;                 // caster's tag -> tick of the cast already shown
    struct Follow { uint16_t tag; DWORD born, last; };
    std::unordered_map<uint8_t *, Follow> g_clocks;                    // clock effect -> the creature it follows

    enum : uint32_t { SHOT_DATA1 = 0x13D /*i32*/, SHOT_DATA2 = 0x141 /*u32*/, SHOT_TARGET = 0x147 /*u16*/,
                      RATE = 0x3AF /*i32, 4096 = 1*/, RATE_BONUS = 0x3B3 /*i32*/ };
    constexpr int32_t TIME_SLOW_DATA1 = 33, TIME_SLOW_DATA2 = 4;       // the spell's record: percent of the speed, seconds
    std::unordered_map<uint16_t, uint32_t> g_timeSlowed;               // creature's tag -> tick it ends; lookups only (deterministic)

    int __fastcall shotSpeed(uint8_t *shot, void *) {
        uint8_t *c = creatureByTag(at<uint16_t>(shot, SHOT_TARGET));
        uint16_t before = c ? at<uint16_t>(c, SPEED_TIMER) : 0;
        int r = ((fire_fn) 0x004AE000)(shot);
        if (c && !before && at<uint16_t>(c, SPEED_TIMER) && at<int32_t>(shot, SHOT_DATA1) == TIME_SLOW_DATA1
            && (at<uint32_t>(shot, SHOT_DATA2) & 0xFFFF) == TIME_SLOW_DATA2) {
            g_timeSlowed[at<uint16_t>(c, TAG)] = gameTick() + at<uint16_t>(c, SPEED_TIMER);
            mc::log("Time Slow: creature %u (type %u) is slowed for %u ticks", (unsigned) at<uint16_t>(c, TAG), (unsigned) c[TYPE],
                    (unsigned) at<uint16_t>(c, SPEED_TIMER));
        }
        return r;
    }

    // after the game's tick, which has just worked the bonus out again
    void timeSlowTick(uint8_t *c) {
        if (g_timeSlowed.empty()) return;
        auto it = g_timeSlowed.find(at<uint16_t>(c, TAG));
        if (it == g_timeSlowed.end()) return;
        uint32_t left = it->second - gameTick();
        if (!at<uint16_t>(c, SPEED_TIMER) || !(at<uint32_t>(c, FLAGS2) & F2_SLOWED) || left == 0 || left > 0x7FFF) { g_timeSlowed.erase(it); return; }
        int32_t rate = at<int32_t>(c, RATE), whole = rate + at<int32_t>(c, RATE_BONUS);
        if (whole > 0) at<int32_t>(c, RATE_BONUS) = whole / 2 - rate;
    }

    void windingTick(uint8_t *c) {
        int slot = spellSlot(c, SP_TIME_SLOW);
        if (slot < 0) return;
        uint32_t cast = at<uint32_t>(c, LAST_FIRED + 4 * slot);
        uint32_t &shown = g_windings[at<uint16_t>(c, TAG)];
        if (cast == shown) return;
        shown = cast;
        if (!cast || gameTick() - cast > 1 || !instanceActive(c) || at<uint32_t>(c, INST_SLOT) != (uint32_t) slot) return;
        uint32_t handle = 0;
        uint16_t facing = 0;
        int32_t pos[3] = {at<int32_t>(c, POS), at<int32_t>(c, POS + 4), at<int32_t>(c, POS + 8)};
        ((effect_fn) vtable(world())[0x38C / 4])(world(), FX_WINDING, at<uint16_t>(c, OWNER), pos, &facing, &handle);
        uint8_t *fx = (uint8_t *) handle;                              // the game gives the CEffect itself; 0 without a picture
        if (fx && at<uint16_t>(fx, FX_ID) == FX_WINDING) at<int32_t>(fx, FX_WIDTH) = at<int32_t>(fx, FX_HEIGHT) = FX_SMALL;
        mc::log("Time Slow: creature %u winds it up", (unsigned) at<uint16_t>(c, TAG));
    }

    int __fastcall effectFrame(uint8_t *fx, void *, uint32_t a, uint32_t steps) {
        int r = ((effect_frame_fn) 0x00434E80)(fx, a, steps);
        uint16_t id = at<uint16_t>(fx, FX_ID);
        if (id != FX_CLOCK && id != FX_WINDING) return r;
        if (r) {                                                       // it opens and closes instead of popping in and out
            uint32_t age = at<uint32_t>(fx, FX_AGE), left = at<uint32_t>(fx, FX_LEFT), near_ = age < left ? age : left;
            int32_t size = near_ >= 5 ? 4096 : FX_SMALL + 573 * (int32_t) near_;
            at<int32_t>(fx, FX_WIDTH) = at<int32_t>(fx, FX_HEIGHT) = size;
        }
        if (id == FX_WINDING) return r;
        if (!r) { g_clocks.erase(fx); return r; }                      // its time is up: the caller removes it
        DWORD now = GetTickCount();
        auto it = g_clocks.find(fx);
        if (it == g_clocks.end() || now - it->second.last > 1000) it = g_clocks.insert_or_assign(fx, Follow{0, now, now}).first;
        Follow &f = it->second;
        int32_t *pos = &at<int32_t>(fx, FX_POS);
        if (!f.tag && now - f.born < 700) {                            // new: the slowed creature it was made on
            int64_t best = (int64_t) TILE * TILE;
            forEachCreature([&](uint8_t *o) {
                if (!at<uint16_t>(o, SPEED_TIMER) || !(at<uint32_t>(o, FLAGS2) & F2_SLOWED)) return;
                int64_t dx = at<int32_t>(o, POS) - pos[0], dy = at<int32_t>(o, POS + 4) - pos[1], d = dx * dx + dy * dy;
                if (d < best) { best = d; f.tag = at<uint16_t>(o, TAG); }
            });
        }
        uint8_t *c = f.tag ? creatureByTag(f.tag) : nullptr;
        if (c && at<uint16_t>(c, SPEED_TIMER) && at<int32_t>(c, HEALTH) > 0 && !(at<uint32_t>(c, FLAGS1) & F1_IN_HAND)) {
            float k = (float) (now - f.last) * 0.008f;                 // glides after him: the world moves in 4 steps a second
            if (k > 1) k = 1;
            int32_t to[3] = {pos[0] + (int32_t) ((float) (at<int32_t>(c, POS) - pos[0]) * k),
                             pos[1] + (int32_t) ((float) (at<int32_t>(c, POS + 4) - pos[1]) * k), pos[2]};
            if (k > 0 && (to[0] != pos[0] || to[1] != pos[1])) ((effect_move_fn) 0x00446C70)(fx, to);
        }
        f.last = now;
        return r;
    }

    int __fastcall creatureTick(uint8_t *c, void *) {
        forgetOnNewLevel();
        int alive = ((tick_fn) 0x00488930)(c);
        if (!alive) return alive;
        if (c[TYPE] == T_GOBLIN && !goblinTick(c)) return 0;
        bellAi(c);
        chargeAi(c);
        timeSlowTick(c);
        windingTick(c);
        return alive;
    }

    // ------------------------------------------------------------------ patching
    bool write(uintptr_t at, const std::vector<uint8_t> &expect, const std::vector<uint8_t> &bytes, const char *what) {
        if (memcmp((void *) at, expect.data(), expect.size()) != 0) {
            mc::log("NOT patched %s at %08X: the game's bytes differ", what, (unsigned) at);
            return false;
        }
        DWORD old;
        VirtualProtect((void *) at, bytes.size(), PAGE_EXECUTE_READWRITE, &old);
        memcpy((void *) at, bytes.data(), bytes.size());
        VirtualProtect((void *) at, bytes.size(), old, &old);
        FlushInstructionCache(GetCurrentProcess(), (void *) at, bytes.size());
        return true;
    }

    std::vector<uint8_t> le32(uint32_t v) {
        return {(uint8_t) v, (uint8_t) (v >> 8), (uint8_t) (v >> 16), (uint8_t) (v >> 24)};
    }

    std::vector<uint8_t> callTo(uintptr_t at, void *to) {   // E8 rel32
        std::vector<uint8_t> b = le32((uint32_t) ((uintptr_t) to - (at + 5)));
        b.insert(b.begin(), 0xE8);
        return b;
    }

    std::vector<uint8_t> callFrom(uintptr_t at, uintptr_t to) { return callTo(at, (void *) to); }

    void patchGame() {
        // the creature tick first: the other hooks only make sense with it
        if (!write(0x0066D538, le32(0x00488930), le32((uint32_t) (uintptr_t) creatureTick), "CCreature vtable tick")) {
            mc::log("abilities: NOT patched at all (Sanctus Bell, Charge, Goblin grows up stay as in the data)");
            return;
        }
        // growing up: the level-up that experience causes
        int grow = write(0x004579D4, {0xE8, 0x47, 0x37, 0x03, 0x00}, callTo(0x004579D4, (void *) levelUpFromExperience),
                         "add-experience level-up call");
        // the creature-spell fire callbacks in the instance table g_Obj6E4198_arr (29 bytes per instance)
        int fire = 0;
        fire += write(0x006E4198 + 14 * 29, le32(0x004982B0), le32((uint32_t) (uintptr_t) fire14), "instance 14 fire callback");
        fire += write(0x006E4198 + 15 * 29, le32(0x004984D0), le32((uint32_t) (uintptr_t) fire15), "instance 15 fire callback");
        fire += write(0x006E4198 + 16 * 29, le32(0x00498870), le32((uint32_t) (uintptr_t) fire16), "instance 16 fire callback");
        // the fight AI's spell-ready checks (CCreature::fun_45CB00)
        int ai = 0;
        ai += write(0x0045CCBD, callFrom(0x0045CCBD, 0x0048C800), callTo(0x0045CCBD, (void *) aiSpellReady), "fight AI spell check 1");
        ai += write(0x0045CCEB, callFrom(0x0045CCEB, 0x0048C800), callTo(0x0045CCEB, (void *) aiSpellReady), "fight AI spell check 2");
        if (!write(0x0069E894, le32(0x004AE000), le32((uint32_t) (uintptr_t) shotSpeed), "shot process type 4 (speed)"))
            mc::log("abilities: Time Slow only slows the walk");
        if (!write(0x0043BFF7, callFrom(0x0043BFF7, 0x00434E80), callTo(0x0043BFF7, (void *) effectFrame), "effect update call"))
            mc::log("abilities: the Time Mage's clock stays where it was made");
        mc::log("abilities (Sanctus Bell, Charge, Goblin grows up): tick 1/1, level-up %d/1, spell fire %d/3, fight AI %d/2 patched",
                grow, fire, ai);
        if (grow != 1 || fire != 3 || ai != 2) {
            mc::log("abilities: some hooks are missing (see the lines above); what they carry does not happen");
        }
    }
}

void patch::molynx_abilities::init() {
    patchGame();
}
