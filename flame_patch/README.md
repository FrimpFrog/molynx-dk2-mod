# Molynx patches for Flame

Files laid over Flame (f6e2a3d) by apply.py in the flame-build workflow.

| Patch | What it does |
|---|---|
| `src/patches/molynx_creatures.cpp` | Creature types beyond 46 (portal slots, "seen" flags); hang watchdog and stack dumps. Opens `flame\molynx.log`. |
| `src/patches/molynx_abilities.cpp` | Sanctus Bell (spell 46): rings near enemies or when hit, and clears Invisible/Conceal from enemies within 3 tiles. Charge (spell 44): Haste on himself when his target is 2-5 tiles away. Charge Shove (spell 45): Wind's knockback plus 300 damage. Goblin (type 7) at level 6 sulks 60 s in his Lair, then becomes an Elder Goblin (type 56) with his name, level, experience and gold. |

`apply.py` copies `src/**` into Flame's `src`, adds both .cpp files to `src/CMakeLists.txt` and calls
`patch::molynx_creatures::init()` then `patch::molynx_abilities::init()` at the end of `patch::flameInit`.
Running it twice changes nothing.

Every hook compares the game's bytes before writing and logs `NOT patched ...` to `flame\molynx.log`
when they differ. `molynx_abilities` writes one summary line, for example
`abilities (Sanctus Bell, Charge, Goblin grows up): tick 1/1, level-up 1/1, spell fire 3/3, fight AI 2/2 patched`.

With the game's own data (no creature spells 44-46, no creature 56) the abilities patch changes nothing.
With the mod's data, every player in a multiplayer game needs this same build, as with `molynx_creatures`.
