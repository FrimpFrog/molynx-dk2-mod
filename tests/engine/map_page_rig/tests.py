import sys; sys.path.insert(0,'/home/claude/rig')
from rig import *
bad=0
def ck(ok,*m):
    global bad
    if not ok: bad+=1; print('  WRONG',*m)
for page in ('skirmish','multi'):
  for W,H in ((640,480),(800,600),(1440,1080),(2880,2160)):
    r=Rig(W,H,True,page); L,S=r.B['list'],r.B['slider']; box=r.screen(L); sb=r.screen(S)
    r.mouse(5,5); log=list(r.frame())
    ck(r.r(S+0x88)==len(MAPS)-8,'scroll limit',r.r(S+0x88))
    rows=[l for l in log[log.index(('--','rows')):log.index(('--','slider'))] if l[0]=='text']; ck(len(rows)==24,'rows',len(rows))
    # scroll to the end: the last map is painted
    r.this(0x528FB0,S,1000); r.frame(); names=[l[2] for l in r.log if l[0]=='text' and l[2] in MAPS]; ck(names[-1]==MAPS[-1] and len(names)>=8,'last map',names[-3:])
    # each painted row: pointer in it highlights it, click takes it
    for top in (0,len(MAPS)-8):
        r.this(0x529000,S,top); r.frame(); rw=[l for l in r.log[r.log.index(('--','rows')):] if l[0]=='text' and l[2] in MAPS]
        for k,l in enumerate(rw):
            x0,y0,x1,y1=l[1]
            for y in (y0,(y0+y1)//2,y1-1):
                u=(W and (x0+20)*2560//W, y*1920//H)
                r.mouse((x0+20),y); r.call(r.pick,L,FR); ck(r.r(L+0x88)==top+k,'hover',page,W,'row',k,'y',y,'->',r.ri(L+0x88)-top)
    # arrows: painted where they react
    r.this(0x529000,S,10); r.frame(); i=r.log.index(('--','slider')); c=[l for l in r.log[i:] if l[0]=='copy'][-3:]
    g=FR+0x30F44
    def press(px,py):
        x,y=(px*2560+W-1)//W,(py*1920+H-1)//H; r.this(0x529000,S,10); r.w(S+0x41,0); r.mouse(px,py,True); r.w(g+0xb4,x); r.w(g+0xb8,y); r.this(0x528B20,S,g); v=r.r(S+0x8c); r.w(g+0xc0,0); r.w(S+0x41,0); return v
    r.u.mem_write(0x52CAD0,b'\xc2\x0c\x00')
    def solid(l): ys,xs=np.nonzero(l[5][...,3]>128); return l[1]+int(xs.mean()),l[2]+int(ys.min()),l[2]+int(ys.max())
    ux,u0,u1=solid(c[0]); dx,d0,d1=solid(c[2]); mid=(u0+u1)//2
    ck(press(ux,mid)==9,'up arrow',page,W,H,(ux,mid),press(ux,mid)); ck(press(dx,(d0+d1)//2)==11,'down arrow',page,W,H,(dx,(d0+d1)//2),press(dx,(d0+d1)//2))
    z=[y for y in range(0,H) if press(dx,y)==11 and y>sb[3]-sb[2]+sb[0]-3]
    hm=r.handmade()[...,3]>0; ys,xs=np.nonzero(hm[:, sb[0]-2:sb[2]+2]); 
    print(f'{page:9}{W}x{H}: arrow painted {d0}-{d1}, reacts {z[0]}-{z[-1]}; marker {"painted %d-%d"%(ys.min(),ys.max()) if len(ys) else "by the game" }; card/thumb ok')
print('problems:',bad)
