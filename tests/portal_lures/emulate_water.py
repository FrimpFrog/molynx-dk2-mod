"""The Tentacle's water rule against the game's own map code (DKII.EXE 1.70 in the x86 emulator):
random maps are laid out in emulated memory the way the game keeps them (CWorld +0x9E6 width, +0x9EA height,
+0x9EE the 16-byte MyMapElement array, +0x9BAE the Water terrain id; Lair rooms as CRoom with their tile chain
+0x2D -> MyMapElement +4). The exe's own CWorld::getMapElem (0x00508FC0), bounds test (0x00509090) and
getWaterTerrainTypeId (0x00509560) are called through the world's vtable slots +0x1D8, +0x1FC, +0x2BC, exactly
the slots portal_lures.cpp calls, to read every tile and walk every Lair's chain; what they return goes to
portal_lures_text.h's lairNextToWater (./water_cases). The answer must equal the map as it was drawn.
Usage: python emulate_water.py DKII.EXE ./water_cases"""
import random, subprocess, sys
from pathlib import Path
from unicorn.x86_const import *
EXE, BIN = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], EXE, 'none']
exec(open(Path(__file__).with_name('emulate_check.py')).read().split('\ndef main():')[0])

WATER, LAVA, PATH, LAIR_T, ROCK, BRIDGE = 4, 5, 8, 11, 2, 17
def thiscall(fn, this, *args):
    return E.run(fn, {UC_X86_REG_ECX: this}, list(args)) & 0xFFFFFFFF

def one_map(rng):
    E.reset()
    W, H = rng.randint(3, 40), rng.randint(3, 40)
    terrain = [[rng.choice([ROCK, ROCK, PATH, PATH, WATER, LAVA, BRIDGE]) if rng.random() < .5 else ROCK for x in range(W)] for y in range(H)]
    owner = [[0] * W for _ in range(H)]; rtype = [[0] * W for _ in range(H)]
    ME, ENEMY = 0x101, 0x102
    rooms = []   # (tag, type, owner, tiles)
    for r in range(rng.randint(0, 5)):
        who = rng.choice([ME, ME, ENEMY]); typ = rng.choice([2, 2, 2, 13])
        x0, y0 = rng.randrange(W), rng.randrange(H); tiles = []
        for _ in range(rng.randint(1, 12)):
            x, y = min(W - 1, max(0, x0 + rng.randint(-2, 2))), min(H - 1, max(0, y0 + rng.randint(-2, 2)))
            if (x, y) in tiles or owner[y][x] or (x, y) == (0, 0): continue   # (0,0) ends a chain in the game too
            tiles.append((x, y)); owner[y][x] = who; rtype[y][x] = typ; terrain[y][x] = LAIR_T if typ == 2 else 22
        if tiles: rooms.append((0x20 + r, typ, who, tiles))
    # the world: real exe functions in the vtable slots portal_lures.cpp calls
    w = E.alloc(0xA000); vt = E.alloc(0x400); elems = E.alloc(16 * W * H)
    E.w(w, 'I', vt); E.w(vt + 0x1D8, 'I', 0x00508FC0); E.w(vt + 0x1FC, 'I', 0x00509090); E.w(vt + 0x2BC, 'I', 0x00509560)
    E.w(w + 0x9E6, 'I', W); E.w(w + 0x9EA, 'I', H); E.w(w + 0x9EE, 'I', elems); E.w(w + 0x9BAE, 'B', WATER)
    for tag, typ, who, tiles in rooms:
        R = E.alloc(0x200); E.w(SCENE + 4 * tag, 'I', R); E.w(R + 0x18, 'B', typ); E.w(R + 0x1D, 'H', who)
        E.w(R + 0x2D, 'BB', *tiles[0])
        for i, (x, y) in enumerate(tiles):
            e = elems + 16 * (y * W + x); E.w(e + 2, 'H', tag)
            nx, ny = tiles[i + 1] if i + 1 < len(tiles) else (0, 0); E.w(e + 4, 'BB', nx, ny)
    for y in range(H):
        for x in range(W): E.w(elems + 16 * (y * W + x) + 0xA, 'B', terrain[y][x])
    # read back through the game's code
    def vcall(slot, *a): return thiscall(E.r(vt + slot, 'I'), w, *a)
    water = vcall(0x2BC) & 0xFF
    assert vcall(0x1FC, 0xFFFFFFFF, 0) == 0 and vcall(0x1FC, W, 0) == 0 and vcall(0x1FC, 0, H) == 0 and vcall(0x1FC, W - 1, H - 1) == 1
    cells = []
    for y in range(H):
        for x in range(W):
            e = vcall(0x1D8, x, y); tag = E.r(e + 2, 'H') & 0xFFF
            R = E.r(SCENE + 4 * tag, 'I') if tag else 0
            cells.append((E.r(e + 0xA, 'B'), E.r(R + 0x18, 'B') if R else 0, E.r(R + 0x1D, 'H') if R else 0))
    cand = []
    for tag, typ, who, tiles in rooms:     # the chain walk of lairNextToWaterNow
        R = E.r(SCENE + 4 * tag, 'I')
        if E.r(R + 0x18, 'B') != 2: continue          # every Lair, the enemy's too: the owner test must drop those
        x, y = E.r(R + 0x2D, 'B'), E.r(R + 0x2E, 'B'); n = 0
        while (x or y) and n < 4096:
            cand.append((x, y)); e = vcall(0x1D8, x, y); x, y = E.r(e + 4, 'B'), E.r(e + 5, 'B'); n += 1
    want = any(rtype[y][x] == 2 and owner[y][x] == ME and any(0 <= x + dx < W and 0 <= y + dy < H and terrain[y + dy][x + dx] == WATER
               for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))) for y in range(H) for x in range(W))
    line = f'{W} {H} {water} {ME} ' + ' '.join(f'{a} {b} {c}' for a, b, c in cells) + f' {len(cand)} ' + ' '.join(f'{x} {y}' for x, y in cand)
    diag = any(rtype[y][x] == 2 and owner[y][x] == ME and any(0 <= x + dx < W and 0 <= y + dy < H and terrain[y + dy][x + dx] == WATER
               for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1))) for y in range(H) for x in range(W))
    enemy = any(rtype[y][x] == 2 and owner[y][x] == ENEMY and any(0 <= x + dx < W and 0 <= y + dy < H and terrain[y + dy][x + dx] == WATER
               for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))) for y in range(H) for x in range(W))
    edge = any(rtype[y][x] == 2 and owner[y][x] == ME and (x in (0, W - 1) or y in (0, H - 1)) for y in range(H) for x in range(W))
    return line, want, (diag and not want, enemy and not want, edge)

rng = random.Random(55)
lines, wants, kinds = [], [], [0, 0, 0]
for i in range(1500):
    line, want, k = one_map(rng); lines.append(line); wants.append(want)
    for j in range(3): kinds[j] += k[j]
out = subprocess.run([BIN], input='\n'.join(lines) + '\n', capture_output=True, text=True, check=True).stdout.split()
bad = sum(int(g) != w for g, w in zip(out, wants))
print(f'{len(lines)} maps read through the game\'s getMapElem / bounds / water id: {len(lines) - bad} agree, {bad} differ '
      f'({sum(wants)} with my Lair beside Water; {kinds[0]} with Water only diagonal to my Lair, {kinds[1]} with only an enemy Lair beside Water, '
      f'{kinds[2]} with my Lair on the map edge)')
sys.exit(1 if bad or len(out) != len(lines) else 0)
