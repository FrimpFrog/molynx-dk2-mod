"""Check every address portal_lures.cpp writes or calls against an exe's bytes (his installed DKII-DX.exe
and Flame's reference DKII.EXE 1.70). Expected bytes are parsed from the .cpp itself, so the file and the
check cannot drift apart."""
import re, sys, pefile
CPP = sys.argv[1]; EXES = sys.argv[2:]
src = open(CPP).read()
consts = {m.group(1): int(m.group(2), 16) for m in re.finditer(r'(\w+_FN|TOOLTIP_CALL) = 0x([0-9A-Fa-f]+)', src)}
checks = []
for m in re.finditer(r'same\((\w+), \{([^}]*)\}, "([^"]+)"\)', src):
    checks.append((consts[m.group(1)], bytes(int(b, 16) for b in m.group(2).split(',')), m.group(3)))
call_at, call_to = consts['TOOLTIP_CALL'], consts['TOOLTIP_TEXT_FN']
rel = (call_to - (call_at + 5)) & 0xFFFFFFFF
checks.append((call_at, b'\xE8' + rel.to_bytes(4, 'little'), 'tooltip call E8 -> sub_42D4A0'))
am = re.search(r'ATTRACT_CALLS\[2\] = \{0x([0-9A-F]+), 0x([0-9A-F]+)\}', src)
for site in (int(am.group(1), 16), int(am.group(2), 16)):
    r2 = (consts['ATTRACT_OK_FN'] - (site + 5)) & 0xFFFFFFFF
    checks.append((site, b'\xE8' + r2.to_bytes(4, 'little'), 'attraction call E8 -> sub_4DC810'))
hm = re.search(r'VIEW_HEIGHT_MAKE = 0x([0-9A-F]+), VIEW_HEIGHT_LAYOUT = 0x([0-9A-F]+)', src)
game_h = int(re.search(r'VIEW_HEIGHT_GAME = (\d+)', src).group(1))
for addr, disp, what in ((int(hm.group(1), 16), 0x30, 'tooltip view height (made)'), (int(hm.group(2), 16), 0x40, 'tooltip height (layout)')):
    checks.append((addr, bytes([0xC7, 0x44, 0x24, disp]) + game_h.to_bytes(4, 'little'), what))
bad = 0
for exe in EXES:
    pe = pefile.PE(exe, fast_load=True); img = pe.get_memory_mapped_image(); base = pe.OPTIONAL_HEADER.ImageBase
    print(f'== {exe}  (image base {base:08X})')
    for va, exp, what in checks:
        got = img[va - base: va - base + len(exp)]
        ok = got == exp; bad += not ok
        print(f'  {"OK " if ok else "BAD"} {va:08X} {what:40s} {got.hex(" ")}')
    # the other patches' writes must not overlap ours
print('ALL SITES MATCH' if bad == 0 else f'{bad} MISMATCHES'); sys.exit(1 if bad else 0)
