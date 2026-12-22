from brief import *
import cv2
for W,H in (*[tuple(map(int,x.split('x'))) for x in sys.argv[1:]],):
    r=None; res=[]; f=[]
    for l in range(1,13):
        r=Brief(W,H,l) if r is None else r.level(l); r.page(np.zeros((H,W,3),np.uint8)); f.append({hex(q[3])[-3:] for q in r.log if q[0]=='text' and q[4]=='L' and 'jective' not in q[2]}); n=len([1 for q in r.log if q[0]=='text']); 
        if r.over: res.append((l,r.over))
    print(W,H,f,'OVER' if res else 'all fit',res)
