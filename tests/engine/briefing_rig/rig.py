# Runs the game's own Map Select code (DKII.EXE) with the compiled patch, and paints what it asks for with the game's art and fonts.
import pefile,struct,sys,io,subprocess
import numpy as np
from PIL import Image
from unicorn import *; from unicorn.x86_const import *
sys.path[:0]=['/home/claude/ho/ws/trailer3_work/src/repo/scripts','/home/claude/ho/ws/trailer3_work/src/story']
from dk2wad import read_wad; import dk2bf4
D='/home/claude/work/dat/'; wad=read_wad(D+'FrontEnd.WAD'); E={e.name.split('\\')[-1]:e for e in wad.entries}
def art(n): return np.asarray(Image.open(io.BytesIO(wad.extract(E[n+'.png']))).convert('RGBA'))[...,[2,1,0,3]].copy()
FONT={0x7413C0:'FRONTEND12',0x740BD0:'FRONTEND14',0x741460:'INGAME16',0x741500:'INGAME18',0x740B80:'FRONTEND20',0x7414B0:None,0x741410:'FRONTEND28',0x740E20:'FRONTEND36'}
G={}
for a,n in FONT.items():
    if n: p=D+f'Text/Default/FONT_{n}.bf4'; G[a]=(dk2bf4.read_bf4(p),open(p,'rb').read()[5])
SYM={}
for l in subprocess.check_output(['i686-w64-mingw32-nm','/home/claude/rig3/patch.exe'],text=True).splitlines():
    p=l.split()
    if p[0]!='U': SYM[p[-1]]=int(p[0],16)
def sym(k): return next(v for n,v in SYM.items() if k in n and '.cold' not in n and 'GLOBAL' not in n)
STR={1544:'Map Name',194:'Players',1545:'Size',0x5d4:'Max Players : %s'}
MAPS=['%02dcoop'%i for i in range(1,36)]+['36coopNoMoney','37coop','38coop','39coopVampMania','40coopStepByStep','41coop','42coop','43coop','44coopPatrol','46coop','47coop','48coop','49coop','50.1coop','50coop']+['Map%02d'%i for i in range(1,11)]
FR=0x30000000; HEAP=0x31000000; STK=0x38000000; STUB=0x39000000
class Rig:
    def __init__(s,W,H,patched=True,page='skirmish',maps=MAPS,sel=0):
        s.W,s.H,s.patched=W,H,patched; s.log=[]; s.top=HEAP; s.canvas=None
        pe=pefile.PE('/home/claude/pc/DKII.EXE',fast_load=True); u=s.u=Uc(UC_ARCH_X86,UC_MODE_32)
        u.mem_map(0x400000,0x500000)
        for x in pe.sections: u.mem_write(0x400000+x.VirtualAddress,x.get_data()[:0x500000-x.VirtualAddress])
        pp=pefile.PE('/home/claude/rig3/patch.exe'); u.mem_map(0x20000000,0x2000000)
        for x in pp.sections: u.mem_write(0x20000000+x.VirtualAddress,x.get_data())
        u.mem_map(FR,0x40000); u.mem_map(HEAP,0x4000000); u.mem_map(STK,0x100000); u.mem_map(STUB,0x1000); u.mem_map(0,0x1000)
        s.w(0,0)
        s.lock=0; s.dds={}
        u.hook_add(UC_HOOK_CODE,s.hook,begin=0x400000,end=0x8FFFFF); u.hook_add(UC_HOOK_CODE,s.hook,begin=STUB,end=STUB+0xfff)
        s.call(sym('_ctors'))
        # art
        for i,n in ((16,'BG-Map-00'),(17,'BG-Map-01'),(6,'BG-Multiplayer-01')):
            s.surf(0x73FF70+i*40,art(n)); s.w(0x73FF10+4*i,1)
        s.tile={0x73FF70+16*40:'table',0x73FF70+17*40:'bar',0x73FF70+6*40:'card'}
        s.surf(FR+0x2DD65,np.zeros((H,W,4),np.uint8)); s.canvasptr=s.r(FR+0x2DD65+0x18)
        s.dd(FR+0x3B2,art('0-V-Scroll_Bar')); s.w(FR+0x30340,HEAP+0x3FFF000)
        th=np.asarray(Image.open('/home/claude/v3/thumb.png').convert('RGB'))[...,::-1]; th=np.dstack([th,np.full(th.shape[:2],0,np.uint8)]).copy()
        s.dd(FR+0x30D40,th); s.w(FR+0x30D90,1); u.mem_write(FR+0x30C1E,b'\1')
        s.up,s.bg,s.down=[np.pad(art(n),((6,6),(6,6),(0,0))) for n in ('1-V-Up_Arrow','2-V-Scroll_Bar_BG','1-V-Down_Arrow')]
        s.w(FR+0x30F44+4,W); s.w(FR+0x30F44+8,H)
        for f in FONT: s.w(f+4,1 if G.get(f) else 0); s.w(f+8,2); u.mem_write(f+0x44,b'\xbf\xbf\xbf\xff\0')
        for o,c in ((0x5FF4,b'\xff\xff\xff\xff\0'),(0x3032d,b'\xbf\xbf\xbf\xff\0'),(0x30328,b'\x7f\xe0\xff\xff\0')): u.mem_write(FR+o,c)
        for f in FONT: u.mem_write(f+0x44,b'\xff\xff\xff\xff\0')
        # map list
        t=''.join(f'{m}\0{4}\0{"64 x 96"}\0{i}\0' for i,m in enumerate(maps)); p=s.alloc(len(t)*2+4); u.mem_write(p,t.encode('utf-16le')+b'\xff\xff\xff\xff')
        s.w(0x740354 if page=='skirmish' else 0x740350,p); s.w(0x6B442C,0xffffffff); s.w(0x6B4428,0xffffffff); s.w(0x740348,sel); s.w(0x740344,sel)
        s.w(FR+0x6604,len(maps)); a=s.alloc(0x890*len(maps)); s.w(FR+0x657C,a); 
        for i in range(len(maps)): u.mem_write(a+i*0x890+0x88e,b'\3')
        for a,n in ((0x5004,s.up),(0x53ec,s.bg),(0x50cc,s.down)): s.surf(FR+a,n)
        import cv2
        def glow(px,k):
            a=cv2.GaussianBlur(px[...,3],(0,0),2.2).astype(float)*k; g=np.zeros_like(px); g[...,:3]=(0,0xa8,0xff); g[...,3]=np.clip(a*1.6,0,255); return g
        for base,n in ((0x4f64,s.up),(0x534c,s.bg),(0x502c,s.down)):
            for i in range(4): s.surf(FR+base+i*40,glow(n,(i+1)*.25))
        # window + buttons
        s.win=s.alloc(0x100); s.w(s.win+0x4e,FR+0x30F44); u.mem_write(s.win+0x14,struct.pack('<4i',0,0,2560,1920)); u.mem_write(s.win+4,struct.pack('<4i',0,0,2560,1920))
        sk=page=='skirmish'; k='skirmish' if sk else 'multi'; P=patched; s.sk=sk
        fn=lambda a,n: sym(n) if P else a
        s.render={'table':fn(0x541940,'5tableE'),'rows':fn(0x5410C0 if sk else 0x540BC0,'rows_'+k),'card':fn(0x540600 if sk else 0x540220,'card_'+k),'pic':fn(0x537C30,'7pictureE'),'head':fn(0x5322F0,'6headerE')}
        s.pick=fn(0x530440,'4pickE')
        s.B={}
        s.B['table']=s.btn(80,616,1240,640); s.B['pic']=s.btn(0,0,4,4); s.B['card']=s.btn(1480,272,960,140)
        for n,x,wd,t,c,a in (('h1',80,640,1544,2,0x10001),('h2',672,320,194,3,0x10000),('h3',960,380,1545,4,0x10000)):
            s.B[n]=b=s.btn(x,464,wd,96); s.w(b+0x30,t); s.w(b+0x38,a)
        cfg=bytearray(0x50); cfg[0]=5; struct.pack_into('<8h',cfg,0x20,80,552,1240,608,0,0,1240,608)
        struct.pack_into('<IIII',cfg,0x3c,0x551490,75,0x740348 if sk else 0x740344,0x40); struct.pack_into('<II',cfg,0x16,0x540B20 if sk else 0x540AD0,0x540A30 if sk else 0x5409E0); struct.pack_into('<I',cfg,6,STUB+0x40)
        c=s.alloc(0x50); u.mem_write(c,bytes(cfg)); L=s.alloc(0x90); s.w(L,0x66ED54); s.this(0x528300,L,s.win,c,0); s.this(0x52B390,L,c); s.w(L+0x8c,19); s.B['list']=L; s.B['slider']=z=s.r(L+0x7c)
        for o in (4,0x14): u.mem_write(z+o+8,struct.pack('<2i',48,680))   # sub_552420(34, 477, 0, 0, 12, 170) when the menu loads
        s.this(0x529160,z)
        s.w(0x740348,sel)
        if P:
            s.call(sym('4initEv')); s.msg=bytes(u.mem_read(SYM['_lastlog'],200)).split(b'\0')[0].decode()
    # memory helpers
    def w(s,a,v): s.u.mem_write(a,struct.pack('<I',v&0xffffffff))
    def r(s,a): return struct.unpack('<I',s.u.mem_read(a,4))[0]
    def ri(s,a): return struct.unpack('<i',s.u.mem_read(a,4))[0]
    def alloc(s,n): a=s.top; s.top=(s.top+n+31)&~15; return a
    def surf(s,at,px):
        h,w_=px.shape[:2]; p=s.alloc(h*w_*4); s.u.mem_write(p,px.astype(np.uint8).tobytes()); s.u.mem_write(at,struct.pack('<10I',0xff0000,0xff00,0xff,0xff000000,32,0,p,w_,h,w_*4))
    def dd(s,at,px): s.surf(at+0x28,px); s.dds[at]=px
    def btn(s,x,y,w_,h):
        b=s.alloc(0xB0); s.u.mem_write(b+0x14,struct.pack('<4i',x,y,w_,h)); s.u.mem_write(b+4,struct.pack('<4i',0,0,w_,h)); s.w(b+0x55,s.win); s.w(b+0x61,1); return b
    def run(s,a,args,ecx=0):
        esp=STK+0x80000
        for v in reversed(args): esp-=4; s.w(esp,v)
        esp-=4; s.w(esp,STUB); s.u.reg_write(UC_X86_REG_ESP,esp); s.u.reg_write(UC_X86_REG_ECX,ecx)
        s.u.emu_start(a,STUB,count=4_000_000_000); assert s.u.reg_read(UC_X86_REG_EIP)==STUB,hex(s.u.reg_read(UC_X86_REG_EIP)); return s.u.reg_read(UC_X86_REG_EAX)
    def call(s,a,*x): return s.run(a,x)
    def this(s,a,ecx,*x): return s.run(a,x,ecx)
    def rect(s,a): return struct.unpack('<4i',s.u.mem_read(a,16))
    def screen(s,b): p=s.alloc(32); s.this(0x528570,b,p); s.this(0x52C630,FR+0x30F44,p+16,p); return s.rect(p+16)
    def mouse(s,x,y,press=False,click=False):
        g=FR+0x30F44
        for o,v in ((0xac,x),(0xb0,y),(0xb4,x),(0xb8,y),(0xc0,1 if press else 0)): s.w(g+o,v)
    # the emulated edges of the game
    def hook(s,u,a,size,_):
        esp=u.reg_read(UC_X86_REG_ESP); A=lambda i:s.r(esp+4*i)
        def out(n,v=0): ret=s.r(esp); u.reg_write(UC_X86_REG_ESP,esp+4+n); u.reg_write(UC_X86_REG_EAX,v&0xffffffff); u.reg_write(UC_X86_REG_EIP,ret)
        if a==0x52CF90:
            src=A(5); d=struct.unpack('<10I',u.mem_read(src,40)); p,w_,h,pt=d[6:]; assert pt==w_*4 and A(2)==FR+0x2DD65
            x,y=struct.unpack('<2i',u.mem_read(esp+12,8)); px=None
            if p: px=np.frombuffer(bytes(u.mem_read(p,h*pt)),np.uint8).reshape(h,w_,4)
            s.log.append(('copy',x,y,w_,h,px,src)); s.w(A(1),0); out(28,A(1))
        elif a==0x62CAE0:
            t=u.reg_read(UC_X86_REG_ECX); txt=bytes(u.mem_read(A(3),200)).split(b'\0')[0].decode('latin1')
            s.log.append(('text',s.rect(A(2)),txt,A(4),{0x7a5624:'L',0x7a5620:'R',0x7a5634:'C'}.get(s.r(t+0x5c),'L'),bytes(u.mem_read(A(4)+0x44,4)))); s.w(A(1),0); out(20,A(1))
        elif a==0x5B57F0: s.log.append(('blt',A(3),A(4),s.rect(A(6)),s.lock)); s.w(A(1),0); out(0,A(1))
        elif a==0x5B5BE0: s.lock+=1; s.log.append(('lock',A(2))); s.w(A(1),0); out(0,A(1))
        elif a==0x5B5C90: s.lock-=1; s.log.append(('unlock',A(1))); out(0)
        elif a==0x5B8150: out(0,u.reg_read(UC_X86_REG_ECX)+0x28)
        elif a in (0x5B35B0,0x5B36F0,0x5B3490,0x5B3130): out(0)
        elif a in (0x558770,0x5586E0,0x5587C0): out(0,HEAP+0x3FFF000)
        elif a==0x553A60: u.mem_write(0x7A0000,STR[A(1)].encode()+b'\0'); out(0,0x7A0000)
        elif a==0x553B20:
            q=A(1); t=b''
            while True:
                c=bytes(u.mem_read(q,2)); q+=2
                if c==b'\0\0': break
                t+=c
            u.mem_write(A(2),t.decode('utf-16le').encode('latin1')+b'\0'); out(0,1)
        elif a==0x553B90:                                    # mb -> wide
            t=bytes(u.mem_read(A(1),200)).split(b'\0')[0]; u.mem_write(A(2),t.decode().encode('utf-16le')+b'\0\0'); out(0,1)
        elif a==0x634E90:                                    # swprintf(out, fmt, a, b): "Max Players : n"
            t=bytes(u.mem_read(A(3),200)).decode('utf-16le','replace').split('\0')[0]; b=bytes(u.mem_read(A(4),20)).decode('utf-16le','replace').split('\0')[0]; u.mem_write(A(1),t.replace('%s',b).encode('utf-16le')+b'\0\0'); out(0,1)
        elif a==0x634E80: out(0,s.alloc(A(1)))
        elif a in (0x62C8F0,0x62C9B0,0x634840): out(0,u.reg_read(UC_X86_REG_ECX))
        elif a==0x5B7E20: out(0,32)
        elif a==STUB+0x40: s.clicked=A(1); out(0)
        elif STUB<=a<STUB+0x1000 and a!=STUB: raise Exception('stub')
    # one frame, as the menu loop does it
    def frame(s,only=None):
        s.log=[]; L=s.B['list']; s.call(s.pick,L,FR)
        o=lambda n,k: s.log.append(('--',n)) or s.call(s.render[k],s.B[n],FR)
        o('table','table'); o('pic','pic'); o('card','card')
        for h in ('h1','h2','h3'): o(h,'head')
        s.log.append(('--','rows')); s.call(s.render['rows'],L,FR)
        s.log.append(('--','slider')); s.call(0x551490,s.B['slider'],FR); return s.log
    def handmade(s): return np.frombuffer(bytes(s.u.mem_read(s.canvasptr,s.W*s.H*4)),np.uint8).reshape(s.H,s.W,4)
def blend(c,px,x,y):
    H,W=c.shape[:2]; h,w=px.shape[:2]; x0,y0,x1,y1=max(x,0),max(y,0),min(x+w,W),min(y+h,H)
    if x1<=x0 or y1<=y0: return
    p=px[y0-y:y1-y,x0-x:x1-x].astype(float); a=p[...,3:4]/255; c[y0:y1,x0:x1]=c[y0:y1,x0:x1]*(1-a)+p[...,:3]*a
def text(c,r,t,font,al,col):
    g,lh=G[font]; gl=[g.get(ord(x)) for x in t]; w=sum(x['adv'] if x else 6 for x in gl); x0,y0,x1,y1=r
    x=x0 if al=='L' else x1-w if al=='R' else x0+(x1-x0-w)//2; y=y0+(y1-y0-lh)//2
    for q in gl:
        if q is None: x+=6; continue
        a=np.asarray(dk2bf4.glyph_img(q)); p=np.zeros(a.shape+(4,),np.uint8); p[...,:3]=list(col[:3]); p[...,3]=a; blend(c,p,x+(q['xo'] if q['xo']<128 else q['xo']-256),y+q['yo']); x+=q['adv']

def compose(r,bg):
    """bg: the 4:3 picture behind the page, BGR"""
    c=bg.astype(float); hand=r.handmade()
    for l in r.log:
        if l[0]=='copy' and l[5] is not None: blend(c,l[5],l[1],l[2])
        elif l[0]=='text': text(c,l[1],l[2],l[3],l[4],l[5])
        elif l[0]=='blt' and l[3]==(0,0,0,0): blend(c,np.dstack([r.dds[FR+0x30D40][...,:3],np.full(r.dds[FR+0x30D40].shape[:2],255,np.uint8)]),l[1],l[2])
    m=hand[...,3]>0; c[m]=hand[...,:3][m]     # painted straight into the picture by the patch
    return c.clip(0,255).astype(np.uint8)
