import sys; sys.path[:0]=['/home/claude/rig3','/home/claude/bs']
from rig import *; import rig as R0
from brief_text import T; import dk2bf4
OBJ='/home/claude/bs/out/Obj_Shots/'
def wrap(font,t,w):
    g,_=G[font]; adv=lambda s:sum((g.get(ord(c)) or {'adv':6})['adv'] for c in s); L=[]; cur=''
    for word in t.split(' '):
        n=(cur+' '+word) if cur else word
        if adv(n)<=w or not cur: cur=n
        else: L.append(cur); cur=word
    return L+[cur]
class Brief(Rig):
    def __init__(s,W,H,level,mode=0):
        super().__init__(W,H,True); s.lines=T[level]; u=s.u
        G[0x7414B0]=(dk2bf4.read_bf4(D+'Text/Default/FONT_FRONTEND24.bf4') if os.path.exists(D+'Text/Default/FONT_FRONTEND24.bf4') else G[0x741410][0],G[0x741410][1])
        for i in(0,1):
            im=np.asarray(Image.open(f'{OBJ}Level{level}-{i}.png').convert('RGB'))[...,::-1]; im=np.dstack([im,np.full(im.shape[:2],0,np.uint8)]).copy(); s.dd(FR+0x30E68+i*0x50,im); s.w(FR+0x30F08+i*4,1)
        s.strp=[]
        for t in s.lines: p=s.alloc(len(t)+4); u.mem_write(p,t.encode()+b'\0'); s.strp.append(p)
        s.w(FR+0x311B6,mode); s.w(FR+0x6001,14)
        for o,c in ((0x3031e,b'\xff\xff\xff\xff\0'),): u.mem_write(FR+o,c)
        s.bb={}
        for n,x,y,w,h,arg,txt,id_ in (('name',0,248,2560,180,1,0,162),('main',764,576,1720,296,2,0,165),('sub',764,1104,1720,480,3,0,168),('h1',892,436,1592,128,0x20001,1408,164),('h2',892,1040,1592,128,0x20001,1409,167)):
            b=s.btn(x,y,w,h); s.w(b+0x38,arg); s.w(b+0x30,txt); s.w(b+0x74,id_); s.bb[n]=b
        STR[1408]='Main Objective'; STR[1409]='Sub Objective'; s.over=[]
    def level(s,l):
        s.lines=T[l]; s.over=[]
        for i,t in enumerate(s.lines): p=s.alloc(len(t)+4); s.u.mem_write(p,t.encode()+b'\0'); s.strp[i]=p
        return s
    def hook(s,u,a,size,_):
        esp=u.reg_read(UC_X86_REG_ESP); A=lambda i:s.r(esp+4*i)
        def out(n,v=0): ret=s.r(esp); u.reg_write(UC_X86_REG_ESP,esp+4+n); u.reg_write(UC_X86_REG_EAX,v&0xffffffff); u.reg_write(UC_X86_REG_EIP,ret)
        if a==0x553AC0: return out(0,s.strp[A(1)])
        if a==0x634E90 and s.lines:
            t=lambda p:bytes(u.mem_read(p,400)).decode('utf-16le','replace').split('\0')[0]; f=t(A(2)); v=[t(A(3))]+([t(A(4))] if f.count('%s')>1 else [])
            for q in v: f=f.replace('%s',q,1)
            u.mem_write(A(1),f.encode('utf-16le')+b'\0\0'); return out(0,1)
        if a==0x553B90:
            t=bytes(u.mem_read(A(1),400)).split(b'\0')[0]; u.mem_write(A(2),t.decode('latin1').encode('utf-16le')+b'\0\0'); return out(0,1)
        if a in(0x62CAE0,0x62CD80) and u.reg_read(UC_X86_REG_ECX) and not s.r(u.reg_read(UC_X86_REG_ECX)+0x5c) in (0x7a5624,0x7a5620,0x7a5634) and s.cur in('main','sub'):
            r=s.rect(A(2)); font=A(4); t=bytes(u.mem_read(A(3),400)).split(b'\0')[0].decode(); L=wrap(font,t,r[2]-r[0]); lh=G[font][1]
            if a==0x62CAE0:
             for i,l in enumerate(L): s.log.append(('text',(r[0],r[1]+i*lh,r[2],r[1]+(i+1)*lh),l,font,'L',bytes(u.mem_read(A(4)+0x44,4))))
            if A(5): u.mem_write(A(5),struct.pack('<4i',r[0],r[1],r[2],r[1]+len(L)*lh))
            s.bottom=r[1]+len(L)*lh; s.limit=r[3]
            if a==0x62CAE0 and s.bottom>s.limit: s.over.append((t[:30],s.bottom-s.limit))
            s.w(A(1),0); return out(20,A(1))
        return super().hook(u,a,size,_)
    def page(s,bg):
        """bg 32-bit picture of the room; returns the finished page"""
        s.u.mem_write(s.canvasptr,np.dstack([bg,np.zeros(bg.shape[:2],np.uint8)]).tobytes()); s.log=[]
        for n,k in (('name',None),('main','briefing_main'),('sub','briefing_sub'),('h1','briefing_heading'),('h2','briefing_heading')):
            s.cur=n; s.call(sym(k) if k else 0x53A280,s.bb[n],FR)
        c=s.handmade()[...,:3].astype(float).copy()
        for l in s.log:
            if l[0]=='text' and l[3]==0x7414B0: continue
            if l[0]=='copy' and l[5] is not None: blend(c,l[5],l[1],l[2])
            elif l[0]=='text': text(c,l[1],l[2],l[3],l[4],l[5])
        return c.clip(0,255).astype(np.uint8)
import os
if __name__=='__main__':
    W,H=int(sys.argv[2]),int(sys.argv[3]); r=Brief(W,H,int(sys.argv[1])); print(r.msg)
    bg=np.asarray(Image.open('/home/claude/v5/b1.png').convert('RGB').resize((W,H)))[...,::-1].copy(); bg[:]=bg//2
    p=r.page(bg); Image.fromarray(p[...,::-1]).save(f'/tmp/p{W}.png'); print(r.lock,r.over,[(l[1],l[2],hex(l[3])) for l in r.log if l[0]=='text'])
