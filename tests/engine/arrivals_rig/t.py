# The game's own Portal arrival code (sub_4DC9A0) with the compiled patch: who gets announced, in which mode.
import pefile,struct,subprocess,sys
from unicorn import *; from unicorn.x86_const import *
SYM={}
for l in subprocess.check_output(['i686-w64-mingw32-nm','arr.exe'],text=True).splitlines():
    p=l.split()
    if p[0]!='U': SYM[p[-1]]=int(p[0],16)
sym=lambda k: next(v for n,v in SYM.items() if k in n)
recs=open('/home/claude/snd/FurnaceGlobals.kld','rb').read(); base=None
import re
REC=[m.start()-3926 for m in re.finditer(rb'CREATURE_[A-Z_]+',recs)]; LINES={recs[o+3915]:struct.unpack_from('<3H',recs,o+3333) for o in REC}; NM={recs[o+3915]:recs[o:o+32].split(b'\0')[0].decode() for o in REC}
class G:
    def __init__(s,patched):
        pe=pefile.PE('/home/claude/pc/DKII.EXE',fast_load=True); u=s.u=Uc(UC_ARCH_X86,UC_MODE_32); u.mem_map(0,0x1000); u.mem_map(0x400000,0x500000)
        for x in pe.sections: u.mem_write(0x400000+x.VirtualAddress,x.get_data()[:0x500000-x.VirtualAddress])
        pp=pefile.PE('arr.exe'); u.mem_map(0x20000000,0x2000000)
        for x in pp.sections: u.mem_write(0x20000000+x.VirtualAddress,x.get_data())
        u.mem_map(0x30000000,0x400000); u.mem_map(0x38000000,0x100000); u.mem_map(0x39000000,0x2000)
        s.top=0x30000000; s.ev=[]; s.seen={}; s.tag=10
        s.W=s.al(0xA000); s.VT=s.al(0x400)
        for i in range(0x100): s.w(s.VT+4*i,0x39001000+i*4)
        s.w(s.W,s.VT); s.gt=s.al(16); s.w(s.W+4,s.gt); s.w(0x6ED484,s.W); s.o=s.al(16); s.w(s.o,s.VT); s.w(0x75B468,s.o)
        s.P=s.al(0x2000); u.mem_write(s.P+4,struct.pack('<H',3)); s.w(s.P+0x76,1<<10); s.w(0x6EE540+4*3,s.P); s.room=s.al(0x100); u.mem_write(s.room+0x1d,struct.pack('<H',3))
        s.D={}
        for t,l in LINES.items(): s.D[t]=s.al(0xB00); u.mem_write(s.D[t]+0x6CD,struct.pack('<3H',*l))
        u.hook_add(UC_HOOK_CODE,s.hook)
        s.p=patched
        if patched: s.call(sym('_ctors')); s.call(sym('arrivals4initEv')); print(bytes(u.mem_read(SYM['_lastlog'],100)).split(b'\0')[0].decode())
    def al(s,n): a=s.top; s.top+=(n+31)&~15; return a
    def w(s,a,v): s.u.mem_write(a,struct.pack('<I',v&0xffffffff))
    def r(s,a): return struct.unpack('<I',s.u.mem_read(a,4))[0]
    def h(s,a): return struct.unpack('<H',s.u.mem_read(a,2))[0]
    def call(s,a,*x,ecx=0):
        e=0x38080000
        for v in reversed(x): e-=4; s.w(e,v)
        e-=4; s.w(e,0x39000000); s.u.reg_write(UC_X86_REG_ESP,e); s.u.reg_write(UC_X86_REG_ECX,ecx); s.u.emu_start(a,0x39000000,count=5_000_000); assert s.u.reg_read(UC_X86_REG_EIP)==0x39000000
    def creature(s,t,start=False):
        c=s.al(0x600); s.tag+=1; s.u.mem_write(c+4,struct.pack('<H',s.tag)); s.u.mem_write(c+0x36F,bytes([t])); s.w(c+0x370,s.D[t]); s.u.mem_write(c+0x10,struct.pack('<H',s.h(s.P+6))); s.u.mem_write(s.P+6,struct.pack('<H',s.tag)); s.w(0x6EE540+4*s.tag,c); return c
    def hook(s,u,a,z,_):
        e=u.reg_read(UC_X86_REG_ESP); A=lambda i:s.r(e+4*i)
        def out(n,v=0): u.reg_write(UC_X86_REG_EIP,s.r(e)); u.reg_write(UC_X86_REG_ESP,e+4+n); u.reg_write(UC_X86_REG_EAX,v)
        if 0x39001000<=a<0x39001400:
            o=a-0x39001000; n={0x1d8:8,0x318:4,0x31c:4,0x344:4,0x38c:20,0x60:0,0xB8:4,0xC0:4,0xC4:0}[o]
            T=sorted(s.D); out(n,{0xC4:len(T),0xB8:T[A(1)] if o==0xB8 else 0,0xC0:s.D[A(1)&255] if o==0xC0 else 0}.get(o,0))
        elif a==0x4E52F0: out(0,s.P)
        elif a==0x4559B0: out(0)
        elif a==0x4B78D0: s.w(A(4),s.creature(A(1)&255)); out(16,1)
        elif a==0x5064B0: out(8)
        elif a==0x4C0480 and A(1)&255>=47: pass
        elif a==0x4C04A0: s.seen[A(1)&255]=1; (out(4) if A(1)&255>=47 else None)
        elif a==0x4C4600: s.ev.append((A(1),A(2),A(3))); out(20)
        elif a==0x496980: out(20)
        elif a in (0x48AD30,0x4BA7D0): out(4)
    def portal(s,t,mode,tick):
        s.w(0x75AD4B,mode); s.w(s.gt+4,tick); s.ev=[]; p=s.al(16); s.call(0x4DC9A0,t,p,p,ecx=s.room); c=s.r(p); return ['ANNOUNCED' if x[0]==0xD else hex(x[0]) for x in s.ev if x[0]!=0x59 and (x[1]&0xffff)==3 and ((x[2]&0xffff)==s.h(c+4))]
bad=0
def ck(got,want,what):
    global bad
    ok=(got==(['ANNOUNCED'] if want else [])); bad+=not ok; print(('ok   ' if ok else 'WRONG'),what,got)
g=G(True)
for mode,n in ((1,'campaign'),(3,'multiplayer/skirmish'),(4,'My Pet Dungeon')):
    g.call(sym('portal_pass'),0,ecx=0) if 0 else None
    # new level: the tick starts again
    g.w(g.gt+4,0); g.call(sym('arrivals11portal_pass'),g.W)
    g.u.mem_write(g.P+0xB58,b'\0'*900)
    for t in (48,49,51,52,53,54,55): ck(g.portal(t,mode,900+t),True,f'{n}: first {NM[t]}'); 
    ck(g.portal(51,mode,2000),False,f'{n}: second Dragon')
    g.u.mem_write(g.P+0xB58,b'\0'*900); ck(g.portal(7,mode,2100),mode!=4,f'{n}: first Goblin (the game\'s own rule)')
    ck(g.portal(7,mode,2200) if mode!=4 else [],False,f'{n}: second Goblin')
# a Dragon already standing by the Heart
g.w(g.gt+4,0); g.call(sym('arrivals11portal_pass'),g.W); g.creature(51); ck(g.portal(51,1,5000),True,'Dragon beside the Heart from the start, then one through the Portal')
print('lines after:'); 
import pickle; T=pickle.load(open('/home/claude/snd/speech.pkl','rb'))
for t in sorted(g.D):
    v=struct.unpack('<3H',g.u.mem_read(g.D[t]+0x6CD,6))
    if t<47: assert v==LINES[t],t
    else: print('  ',NM[t],'|',T[LINES[t][0]][:34],'->',T[v[0]][:62],'|',v)
print('problems',bad)
