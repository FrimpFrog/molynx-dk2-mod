"""Preview of the Portal Lures tooltip at 1080p: the game's text_box window art and FONT_INGAME24 lettering
(the game's own files), the exact text portal_lures_text.h builds for a sample keeper, wrapped to the
tooltip view's width (600 of 2560 = 450 px at 1920 wide), over a Portal scene from Trailer 3."""
import sys
sys.path.insert(0, '/mnt/user-data/outputs/trailer3_work/src/feat'); sys.path.insert(0, '/mnt/user-data/outputs/trailer3_work/src/story')
from pathlib import Path
from PIL import Image, ImageDraw
import guiart as G
G.FONTS = Path('/mnt/user-data/outputs/trailer3_work/src/game/Data/Text/Default')
from ui import nine, text, tight, paste, draw_hand
FONT = 'FONT_INGAME24'; CREAM = (236, 226, 198)
base = 'Portal.  Health: 100%.  Creatures attracted: 6 / 15.  Portals owned: 1.'
full = base + open('/tmp/suffix.txt').read().rstrip('\n')
MAXW = 450 - 24
space = text(FONT, 'a a', CREAM, shadow=0).width - 2 * text(FONT, 'a', CREAM, shadow=0).width
def width(s): return tight(text(FONT, s, CREAM, shadow=0)).width
lines, cur = [], ''
for w in full.replace('  ', ' \u00a0').split(' '):
    w = w.replace('\u00a0', ' ')
    trial = (cur + ' ' + w) if cur else w
    if width(trial.strip()) <= MAXW: cur = trial
    else: lines.append(cur); cur = w.strip()
lines.append(cur)
line_imgs = [tight(text(FONT, l.strip(), CREAM, shadow=1)) for l in lines]
LH = max(i.height for i in line_imgs) + 4
bw = max(i.width for i in line_imgs) + 24; bh = LH * len(lines) + 20
bg = Image.open('/tmp/portal_f130.png').convert('RGBA').crop((704, 0, 1680, 1080))
cursor = (1390 - 704, 600)
box = nine(bw, bh, 1)
bx, by = cursor[0] - bw + 40, cursor[1] - bh - 10
paste(bg, box, bx, by)
for i, im in enumerate(line_imgs): paste(bg, im, bx + 12, by + 10 + i * LH)
print('lines', len(lines), 'box', bw, bh, 'chars', len(full))
cap = Image.new('RGBA', (bg.width, 70), (12, 10, 8, 255)); d = ImageDraw.Draw(cap)
c = tight(text('FONT_INGAME24', 'Preview: hover your own Portal. Text, box art and font are the game\'s; text built by the mod\'s code.', (200, 190, 160), shadow=0))
paste(cap, c, 12, 22)
out = Image.new('RGBA', (bg.width, bg.height + 70)); out.paste(bg, (0, 0)); out.paste(cap, (0, bg.height))
out.convert('RGB').save(sys.argv[1]); print('saved', sys.argv[1])
