"""ROOM_NAME_IDS in portal_lures.cpp == Rooms.kwd's nameStringId per room type id, and those texts are the room names."""
import re, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]) if (Path(__file__).resolve().parents[2] / 'scripts').exists() else '/home/claude/molynx-dk2-mod')
from scripts.dk2kwd_blocks import read_blocks
from scripts.dk2str import StrFile
cpp, rooms_kwd, text_str, codepage = map(Path, sys.argv[1:5])
ids = [int(x) for x in re.search(r'ROOM_NAME_IDS\[\] = \{([^}]*)\}', cpp.read_text()).group(1).replace('\n', ' ').split(',')]
S = StrFile.read(text_str, codepage)
b = [b for b in read_blocks(rooms_kwd.read_bytes()) if b.item_count > 10][0]
n = b.item_count; size = len(b.content) // n; recs = [b.content[i * size:(i + 1) * size] for i in range(n)]
# the room type id byte: the one offset where record i holds a distinct id for every record
cands = [o for o in range(size) if len({r[o] for r in recs}) == n and all(1 <= r[o] <= 40 for r in recs)]
off = cands[0]
NAME_AT = 32 + 84 * 10 + 4 + 2 + 2 + 4 + 2       # after the tooltip id: nameStringId
bad = 0
for r in recs:
    rid = r[off]; name_id = struct.unpack_from('<H', r, NAME_AT)[0]; name = r[:32].split(b'\0')[0].decode()
    if rid < len(ids):
        ok = ids[rid] == name_id; bad += not ok
        print(f'{"OK " if ok else "BAD"} room type {rid:2} {name:16} id {name_id} -> "{S.text(name_id)}"')
print(f'room id byte at +{off}; ' + ('ALL ROOM NAMES MATCH' if not bad else f'{bad} MISMATCHES')); sys.exit(1 if bad else 0)
