"""The game's own world-tooltip builder (CDefaultPlayerInterface::sub_42D4A0), run in the emulator over a
hovered Portal tile laid out with the offsets portal_lures.cpp reads. Shows that for a Portal it takes the
room branch, asks for the Portal's tooltip text (Text.str 2433 via room data +0x443), and leaves the room's
tag in +0x10BE: exactly what tooltipText() tests before it adds the lures. Also a non-Portal room and an
unexplored tile, which tooltipText() must leave alone."""
import struct, sys
from unicorn import UC_HOOK_CODE
from unicorn.x86_const import *
sys.argv = [sys.argv[0], sys.argv[1], 'none']
from pathlib import Path
exec(open(Path(__file__).with_name('emulate_check.py')).read().split('\ndef main():')[0])

calls = []
def hook(uc, addr, size, _):
    if addr in (0x553A60, 0x553B90):
        esp = uc.reg_read(UC_X86_REG_ESP)
        a1 = struct.unpack('<I', uc.mem_read(esp + 4, 4))[0]
        if addr == 0x553A60: calls.append(('getMbString', a1)); uc.reg_write(UC_X86_REG_EAX, 0x10300000)
        else: calls.append(('MBToUni', a1)); uc.reg_write(UC_X86_REG_EAX, 1)
        ret = struct.unpack('<I', uc.mem_read(esp, 4))[0]
        uc.reg_write(UC_X86_REG_ESP, esp + 4); uc.reg_write(UC_X86_REG_EIP, ret)
E.uc.hook_add(UC_HOOK_CODE, hook, begin=0x553A60, end=0x553B90)

def tooltip(room_type, explored=True):
    calls.clear(); E.reset()
    ret_imm = lambda v: b'\xB8' + struct.pack('<I', v) + b'\xC2\x08\x00'     # mov eax, v; ret 8
    T = E.alloc(0x40); R = E.alloc(0x200); RD = E.alloc(0x600); W = E.alloc(16); VT = E.alloc(0x400)
    s1 = E.alloc(16); s2 = E.alloc(16)
    E.uc.mem_write(s1, ret_imm(1)); E.uc.mem_write(s2, ret_imm(T))
    E.w(VT + 0x1FC, 'I', s1); E.w(VT + 0x1D8, 'I', s2); E.w(W, 'I', VT)
    RT = 0x123
    E.w(T + 2, 'H', RT); E.w(T + 9, 'B', 0x20 if explored else 0)
    E.w(R + 4, 'H', RT); E.w(R + 0x18, 'B', room_type); E.w(R + 0x19, 'I', RD); E.w(RD + 0x443, 'H', 2433 if room_type == 3 else 2435)
    E.w(SCENE + 4 * RT, 'I', R)
    D = E.alloc(0x5000)
    E.w(D + 0x53, 'I', W); E.w(D + 0x1070, 'i', 17); E.w(D + 0x1074, 'i', 23); E.w(D + 0x1084, 'i', 1)
    made = E.run(0x0042D4A0, {UC_X86_REG_ECX: D})
    key = E.r(D + 0x10BE, 'H')
    # tooltipText()'s own tests, same offsets as portal_lures.cpp
    room = E.r(T + 2, 'H') & 0xFFF
    takes = made != 0 and E.r(D + 0x1084, 'i') != 0 and room and E.r(R + 0x18, 'B') == 3 and key == E.r(R + 4, 'H')
    return made, key, list(calls), takes

ok = True
m, k, c, t = tooltip(3)
print(f'Portal tile:     made={m} key=0x{k:X} (room tag 0x123) calls={c} -> lures added: {bool(t)}'); ok &= m == 1 and k == 0x123 and c[0] == ('getMbString', 2433) and bool(t)
m, k, c, t = tooltip(2)
print(f'Lair tile:       made={m} key=0x{k:X} calls={c} -> lures added: {bool(t)}'); ok &= m == 1 and not t
m, k, c, t = tooltip(3, explored=False)
print(f'unexplored tile: made={m} key=0x{k:X} calls={c} -> lures added: {bool(t)}'); ok &= not t
print('TOOLTIP PATH OK' if ok else 'TOOLTIP PATH FAILED'); sys.exit(0 if ok else 1)
