"""Portal Lures proof: the mod's rules (portal_lures_text.h, built natively as ./cases) against the GAME'S OWN
CODE, run instruction by instruction in an x86 emulator (unicorn) on DKII.EXE 1.70:
  * loadCreatureType 0x0049355E..0x004935CC  turns a record's Attraction list into the runtime entries
  * CPlayer::sub_4DC810                      the attraction check (every entry)
  * sub_4DCE70                               a room's lure weight
  * Entrance_cpp_4DBF90 0x004DC11C..0x004DC223 the Portal's weight for the type (first room, minus owned)
for every creature record of the mod's Creatures.kwd and of map Globals files, plus random records, each
in many keeper states (rooms, sizes, capacities, Temple Hand, gold, mana, creatures owned).
Usage: python emulate_check.py DKII.EXE cases_binary file.kwd|file.kld ...
"""
import random, struct, subprocess, sys
from pathlib import Path
import pefile
from unicorn import Uc, UC_ARCH_X86, UC_MODE_32, UcError
from unicorn.x86_const import *
sys.path.insert(0, str(Path(__file__).resolve().parents[2]) if (Path(__file__).resolve().parents[2] / 'scripts').exists() else '/home/claude/molynx-dk2-mod')
from scripts.dk2kwd_blocks import read_blocks
from scripts.dk2kwd_creatures import read_creatures

EXE, CASES, FILES = sys.argv[1], sys.argv[2], sys.argv[3:]
SCENE = 0x6EE540; G_PCWORLD = 0x6E5054; G_CWORLD = 0x6ED484; INIT_FLAG = 0x6E418C
HEAP, HEAP_SIZE = 0x10000000, 0x400000
STACK, STACK_SIZE = 0x20000000, 0x100000
STOP = 0x30000000

class Emu:
    def __init__(self):
        pe = pefile.PE(EXE, fast_load=True)
        img = pe.get_memory_mapped_image(); base = pe.OPTIONAL_HEADER.ImageBase
        size = (pe.OPTIONAL_HEADER.SizeOfImage + 0xFFF) & ~0xFFF
        self.uc = uc = Uc(UC_ARCH_X86, UC_MODE_32)
        uc.mem_map(base, size); uc.mem_write(base, img + b'\0' * (size - len(img)))
        self.pristine_scene = bytes(uc.mem_read(SCENE, 4 * 0x1000))
        uc.mem_map(HEAP, HEAP_SIZE); uc.mem_map(STACK, STACK_SIZE); uc.mem_map(STOP, 0x1000)
        uc.mem_write(STOP, b'\xF4' * 0x1000)
        f = uc.mem_read(INIT_FLAG, 1)[0] | 1; uc.mem_write(INIT_FLAG, bytes([f]))   # sub_494380's static zero entry: built
    def reset(self):
        self.uc.mem_write(HEAP, b'\0' * 0x100000); self.top = HEAP + 0x1000
        self.uc.mem_write(SCENE, self.pristine_scene)
    def alloc(self, n):
        a = self.top; self.top += (n + 15) & ~15; return a
    def w(self, a, fmt, *v): self.uc.mem_write(a, struct.pack('<' + fmt, *v))
    def r(self, a, fmt): return struct.unpack('<' + fmt, self.uc.mem_read(a, struct.calcsize('<' + fmt)))[0]
    def run(self, start, regs, stack_args=(), until=STOP):
        uc = self.uc; sp = STACK + STACK_SIZE - 0x1000
        for v in reversed(stack_args): sp -= 4; self.w(sp, 'I', v)
        sp -= 4; self.w(sp, 'I', STOP)
        uc.reg_write(UC_X86_REG_ESP, sp)
        for k, v in regs.items(): uc.reg_write(k, v)
        uc.emu_start(start, until, count=2_000_000)
        return uc.reg_read(UC_X86_REG_EAX)

E = Emu()

def stub_world(table):
    """a CWorld whose vtable +0xC0 (data by type) returns table[type]"""
    code = E.alloc(32); tab = E.alloc(4 * 256); vt = E.alloc(0x400); w = E.alloc(16)
    E.uc.mem_write(code, b'\x8B\x44\x24\x04\x0F\xB6\xC0\x8B\x04\x85' + struct.pack('<I', tab) + b'\xC2\x04\x00')
    for t, d in table.items(): E.w(tab + 4 * t, 'I', d)
    E.w(vt + 0xC0, 'I', code); E.w(w, 'I', vt)
    E.w(G_PCWORLD, 'I', w); E.w(G_CWORLD, 'I', w)

def runtime_entries(atts, present_all):
    """loadCreatureType's own code: Attraction {u32 kind, u16 room, u16 size} x2 -> data +0x788 count, +0x5DA entries"""
    E.reset(); src = E.alloc(0x2000); data = E.alloc(0x1000)
    for i, (kind, room, size) in enumerate(atts):
        E.w(src + 0x264 + 4 * i, 'I', 1 if (present_all or kind) else 0)
        E.w(src + 0x119C + 8 * i, 'I', kind); E.w(src + 0x11A0 + 8 * i, 'HH', room, size)
    sp = STACK + STACK_SIZE - 0x2000
    E.uc.reg_write(UC_X86_REG_ESP, sp); E.uc.reg_write(UC_X86_REG_EBX, data); E.uc.reg_write(UC_X86_REG_EBP, src)
    E.uc.emu_start(0x0049355E, 0x004935CC)
    n = E.r(data + 0x788, 'B')
    return [(E.r(data + 0x5DA + 3 * i, 'H'), E.r(data + 0x5DA + 3 * i + 2, 'B')) for i in range(n)]

def case(type_, entries, st):
    """build the keeper in emulated memory and ask the game; returns (holds, weight, keeper summary for ./cases)"""
    E.reset()
    data = E.alloc(0x1000)
    E.w(data + 0x788, 'B', len(entries))
    for i, (v, k) in enumerate(entries): E.w(data + 0x5DA + 3 * i, 'HB', v, k)
    E.w(data + 0x771, 'B', st['b771'])
    stub_world({type_: data})
    P, PT = E.alloc(0x2000), 0x300
    E.w(P + 0x7E, 'i', st['gold']); E.w(P + 0x82, 'i', st['mana']); E.w(SCENE + 4 * PT, 'I', P)
    tags, prev = [], None
    for j, (rt, tiles, cap, hand) in enumerate(st['rooms']):
        R, RT = E.alloc(0x200), 0x10 + j
        E.w(R + 0x04, 'H', RT); E.w(R + 0x18, 'B', rt); E.w(R + 0xA7, 'H', tiles); E.w(R + 0x67, 'H', cap); E.w(R + 0x1D, 'H', PT)
        if rt == 13 and hand is not None:      # a Temple's object list: the Temple Hand is object type 0x42
            O = E.alloc(0x200); OT = 0x600 + j; E.w(SCENE + 4 * OT, 'I', O); E.w(O + 0x12C, 'B', hand); E.w(R + 0x0E, 'H', OT)
        E.w(SCENE + 4 * RT, 'I', R)
        if prev is None: E.w(P + 0x36, 'H', RT)
        else: E.w(prev + 8, 'H', RT)
        prev = R; tags.append(R)
    prevc = None
    for j, ct in enumerate(st['owned']):
        C, CT = E.alloc(0x400), 0x400 + j
        E.w(C + 0x36F, 'B', ct); E.w(SCENE + 4 * CT, 'I', C)
        if prevc is None: E.w(P + 0x06, 'H', CT)
        else: E.w(prevc + 0x10, 'H', CT)
        prevc = C
    lures = [E.run(0x004DCE70, {}, [R]) & 0xFFFFFFFF for R in tags]                       # sub_4DCE70(room), cdecl
    holds = E.run(0x004DC810, {UC_X86_REG_ECX: P}, [type_]) != 0                         # CPlayer::sub_4DC810(type)
    # Entrance_cpp_4DBF90's weight: a Portal of this keeper, one slot, from 0x004DC11C to 0x004DC223
    Ent = E.alloc(0x100); E.w(Ent + 0x1D, 'H', PT)
    frame = STACK + STACK_SIZE - 0x8000
    E.w(frame - 0x1C, 'I', 0); E.w(frame - 0x28, 'I', type_); E.w(frame - 0x14, 'I', Ent)
    E.uc.reg_write(UC_X86_REG_ESP, frame - 0x100); E.uc.reg_write(UC_X86_REG_EBP, frame)
    E.uc.reg_write(UC_X86_REG_EDI, type_)
    E.uc.emu_start(0x004DC11C, 0x004DC223, count=2_000_000)
    esi = E.uc.reg_read(UC_X86_REG_ESI); weight = E.r(esi + 1, 'i')
    tiles, lure, owned = {}, {}, {}
    for (rt, t, cap, hand), l in zip(st['rooms'], lures):
        tiles[rt] = tiles.get(rt, 0) + t; lure[rt] = lure.get(rt, 0) + l
    for ct in st['owned']: owned[ct] = owned.get(ct, 0) + 1
    line = [type_, len(entries)] + [x for e in entries for x in e] + [st['gold'], st['mana']]
    for d in (tiles, lure, owned): line += [len(d)] + [x for kv in d.items() for x in kv]
    line += [1 if st.get('water') else 0]
    return holds, weight, ' '.join(map(str, line))

def states(entries, rng, k=40):
    rooms_of = sorted({v & 0xFF for v, kind in entries} | {2, 13, 6})
    for _ in range(k):
        rooms = []
        for rt in rooms_of:
            need = max([v >> 8 for v, kind in entries if (v & 0xFF) == rt] + [1])
            total = rng.choice([0, 0, max(0, need - 1), need, need + rng.randint(1, 9), rng.randint(0, 120)])
            parts = rng.randint(1, 3)
            for p in range(parts):
                t = total // parts + (total % parts if p == 0 else 0)
                if t or rng.random() < .2:
                    rooms.append((rt, t, rng.choice([0, 0, 1, 2, 5, 9, 30]), rng.choice([None, 0x42, 0x41])))
        for _ in range(rng.randint(0, 3)):
            rooms.append((rng.randint(1, 16), rng.randint(0, 40), rng.randint(0, 9), None))
        rng.shuffle(rooms)
        yield dict(rooms=rooms, gold=rng.choice([0, 100, 5000, 70000, -5]), mana=rng.choice([0, 300, 20000, -100]),
                   owned=[rng.choice([0, 1, 2, 3]) for _ in range(rng.randint(0, 6))], b771=rng.choice([0, 0x16]))

def records(path):
    for b in read_blocks(Path(path).read_bytes()):
        if b.signature == 0xAA:
            for c in read_creatures(b):
                yield (Path(path).name, c.get('creatureId'), c.get('name'),
                       [(c.get(f'attractions[{i}].present'), c.get(f'attractions[{i}].roomId'), c.get(f'attractions[{i}].roomSize')) for i in range(2)])

def main():
    rng = random.Random(1219)
    rng_w = random.Random(2012)    # the water flag: its own stream, so the states drawn above are the same as before
    recs = [r for f in FILES for r in records(f)]
    for i in range(150):     # random records: every kind 0..5, odd sizes (over 255 too), odd rooms
        atts = [(rng.choice([0, 1, 1, 1, 2, 3, 4, 5]), rng.randint(0, 20), rng.choice([0, 1, 9, 25, 100, 255, 256, 300, rng.randint(0, 65535)])) for _ in range(2)]
        recs.append(('random', 1 + i % 60, f'random{i}', atts))
    lines, want, who, ent_ok = [], [], [], 0
    for src, cid, name, atts in recs:
        for present_all in (True, False):
            entries = runtime_entries(atts, present_all)
            exp = [((room | ((size & 0xFF) << 8)) & 0xFFFF, kind & 0xFF) for kind, room, size in atts if present_all or kind]
            ent_ok += entries == exp
            if not present_all: continue
            for st in states(entries, rng):
                st['water'] = rng_w.random() < 0.5
                holds, weight, line = case(cid, entries, st)
                attracted = holds and (cid != 55 or st['water'])     # the patched call: the game's answer + the Tentacle's water rule
                lines.append(line); want.append((holds, attracted, attracted and weight > 0)); who.append((src, cid, name, st))
    out = subprocess.run([CASES], input='\n'.join(lines) + '\n', capture_output=True, text=True, check=True).stdout.split('\n')
    bad = 0
    for (holds, attracted, lured), got, (src, cid, name, st) in zip(want, out, who):
        g = got.split()
        if (int(g[0]) == holds) and (int(g[1]) == attracted) and (int(g[2]) == lured): continue
        bad += 1
        if bad <= 10: print('MISMATCH', src, cid, name, 'game', holds, attracted, lured, 'mod', g, st)
    print(f'loader: {ent_ok}/{2 * len(recs)} attraction lists turned into runtime entries exactly as the mod reads them')
    print(f'{len(recs)} records ({sum(1 for r in recs if r[0] != "random")} from data files), {len(lines)} keeper states: '
          f'{len(lines) - bad} agree with the game, {bad} differ')
    import collections
    print('  game verdicts covered (holds, lured):', dict(collections.Counter(want)))
    for src, cid, name, atts in recs:
        if cid in (54, 55) and src != 'random': print(f'  {src}: {cid} {name} attractions {atts}')
    sys.exit(1 if bad or ent_ok != 2 * len(recs) else 0)

main()
