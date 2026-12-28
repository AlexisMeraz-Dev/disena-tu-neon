import numpy as np,scipy.ndimage as nd
from skimage.morphology import skeletonize
from PIL import Image,ImageDraw
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
def mask(s,font,H=420):
    import matplotlib.ft2font
    ps=[np.array(p) for p in TextPath((0,0),s,size=1,prop=FontProperties(fname=f'src/{font}')).to_polygons() if len(p)>2]
    P=np.vstack(ps);mn,mx=P.min(0),P.max(0);W,Hh=((mx-mn)*H).astype(int)+40;m=np.zeros((Hh,W),int)
    for p in ps: # regla nonzero
        im=Image.new('1',(W,Hh));ImageDraw.Draw(im).polygon([tuple(q) for q in (p-mn)*H+20],fill=1);a=np.sum(p[:,0]*np.roll(p[:,1],-1)-np.roll(p[:,0],-1)*p[:,1]);m+=np.array(im).astype(int)*(1 if a>0 else -1)
    return m!=0
def trace(m,sm=7,spur=None):
    """esqueleto -> trazos largos: en cada cruce se sigue derecho, como la mano"""
    m=nd.gaussian_filter(m.astype(float),1.5)>.5;sk=skeletonize(m);dt=nd.distance_transform_edt(m);wd=np.median(dt[sk]);spur=spur or wd*1.8
    N8=[(a,b) for a in(-1,0,1) for b in(-1,0,1) if a or b]
    def build(sk):
        nb=nd.convolve(sk.astype(int),np.ones((3,3),int),mode='constant')-1;jm=sk&(nb>=3);lab,n=nd.label(jm,np.ones((3,3)));cen=nd.center_of_mass(jm,lab,range(1,n+1)) if n else []
        rest=sk&~jm;l2,k=nd.label(rest,np.ones((3,3)));E=[]
        for i,sl in enumerate(nd.find_objects(l2),1):
            pts=set(map(tuple,np.argwhere(l2[sl]==i)+[sl[0].start,sl[1].start]));deg=lambda p:sum((p[0]+a,p[1]+b) in pts for a,b in N8)
            st=[p for p in pts if deg(p)<=1];loop=not st;p=st[0] if st else next(iter(pts));path=[p];pts.discard(p)
            while True:
                c=[(abs(a)+abs(b),(p[0]+a,p[1]+b)) for a,b in N8 if (p[0]+a,p[1]+b) in pts]
                if not c:break
                p=min(c)[1];path.append(p);pts.discard(p)
            def J(p):
                y,x=p;w=lab[max(0,y-1):y+2,max(0,x-1):x+2];w=w[w>0];return int(w[0]) if len(w) else 0
            a,b=J(path[0]),J(path[-1])
            if len(path)<=2 and a and not b:
                w=set(np.unique(lab[max(0,path[0][0]-1):path[-1][0]+2,max(0,path[0][1]-1):path[-1][1]+2]))-{0};b=(list(w-{a})+[0])[0]
            E.append([np.array(path,float),a,b])
        return E,cen
    E,cen=build(sk)
    for _ in range(3):
        kill=[e for e in E if (e[1]==0)!=(e[2]==0) and len(e[0])<spur]
        if not kill:break
        for e in kill:
            for y,x in e[0].astype(int):sk[y,x]=False
        sk=skeletonize(sk);E,cen=build(sk)
    # fusiona cruces cercanos (aristas cortas entre dos nudos)
    par=list(range(len(cen)+1))
    def f(a):
        while par[a]!=a:a=par[a]
        return a
    keep=[]
    for e in E:
        if e[1] and e[2] and e[1]!=e[2] and len(e[0])<wd*1.5:par[f(e[1])]=f(e[2])
        else:keep.append(e)
    E=[[p,f(a) if a else 0,f(b) if b else 0] for p,a,b in keep]
    ends={}
    for i,(p,a,b) in enumerate(E):
        for s,j in((0,a),(1,b)):
            if j:
                q=p if s==0 else p[::-1];k0=min(len(q)-1,int(wd*.8));k1=min(len(q)-1,int(wd*3.2));d=q[k1]-q[k0] if k1>k0 else q[-1]-q[0];ends.setdefault(j,[]).append((i,s,d/(np.hypot(*d)+1e-9)))
    link={}
    for j,L in ends.items():
        c=sorted((float(L[a][2]@L[b][2]),a,b) for a in range(len(L)) for b in range(a+1,len(L)));us=set()
        for v,a,b in c:
            if v<-.35 and a not in us and b not in us:us|={a,b};link[L[a][:2]]=L[b][:2];link[L[b][:2]]=L[a][:2]
    cp={}
    for a in range(1,len(cen)+1):cp.setdefault(f(a),[]).append(cen[a-1])
    cp={k:np.mean(v,0) for k,v in cp.items()};used=set();out=[]
    def walk(i,s):
        P=[];first=i;st=(i,s);cl=False;k=int(wd*.7)
        while True:
            used.add(i);p,a,b=E[i];q=p if s==0 else p[::-1];x0,x1=((i,s),(i,1-s));lo=k if (a if s==0 else b) and len(q)>3*k else 0;hi=len(q)-(k if (b if s==0 else a) and len(q)>3*k else 0);j0=a if s==0 else b;j1=b if s==0 else a
            if not P and j0 and x0 not in link:P.append(cp[j0][None])
            P.append(q[lo:hi])
            if x1 not in link:
                if j1:P.append(cp[j1][None])
                break
            n=link[x1]
            if n[0] in used:cl=n==st;break
            i,s=n
        return np.vstack(P),cl
    order=[(i,s) for i in range(len(E)) for s in(0,1) if (i,s) not in link]+[(i,0) for i in range(len(E))]
    for i,s in order:
        if i in used:continue
        p,cl=walk(i,s)
        if E[i][1]==0 and E[i][2]==0 and len(p)>12 and np.hypot(*(p[0]-p[-1]))<3:cl=True
        q=np.vstack([p,p[:1]]) if cl else p;d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]
        if d[-1]<2:
            out.append((p[:,::-1],False,'punto'));continue
        t=np.linspace(0,d[-1],max(8,int(d[-1])));q=np.c_[np.interp(t,d,q[:,1]),np.interp(t,d,q[:,0])];md='wrap' if cl else 'nearest'
        if cl:q=q[:-1];s_=nd.gaussian_filter1d(q,sm,axis=0,mode='wrap')
        else:
            e0,e1=2*q[0]-q[1:4*sm+1][::-1],2*q[-1]-q[-4*sm-1:-1][::-1];s_=nd.gaussian_filter1d(np.vstack([e0,q,e1]),sm,axis=0)[len(e0):len(e0)+len(q)]
        out.append((s_,cl,'trazo'))
    return out,wd
if __name__=='__main__':
    W=['Navaja','Café Nube','Medianoche','Coral','El Comal','Pavo Real'];F=['Borel-Regular.ttf','Sacramento-Regular.ttf','PlaywriteMX%5Bwght%5D.ttf']
    im=Image.new('RGB',(1700,1150),'#14100f');d=ImageDraw.Draw(im)
    for c,f in enumerate(F):
        for r,w in enumerate(W):
            try:T,wd=trace(mask(w,f))
            except Exception as e:print(f,w,repr(e));continue
            P=np.vstack([p for p,*_ in T]);mn,mx=P.min(0),P.max(0);k=min(500/(mx-mn)[0],165/(mx-mn)[1])
            for i,(p,cl,_) in enumerate(T):
                q=(p-mn)*k;q[:,1]=(mx-mn)[1]*k-q[:,1];q+=[30+c*560,12+r*190];q=[tuple(v) for v in q];q+=q[:1] if cl else [];d.line(q,fill=['#ff6070','#ffd060','#60d0ff','#70ff90','#ff90ff','#fff'][i%6],width=6,joint='curve')
            print(f[:9],w,len(T),end=' | ')
    im.save('neon2/linea.png')
