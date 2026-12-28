import json,sys,numpy as np,time
from multiprocessing import Pool
from fontTools.ttLib import TTFont
from linea import *
F=[('Corrida','PlaywriteMX%5Bwght%5D.ttf'),('Fiesta','OoohBaby-Regular.ttf'),('Elegante','Sacramento-Regular.ttf'),('A mano','Caveat%5Bwght%5D.ttf'),('Redonda','Handlee-Regular.ttf'),('Firma','NothingYouCouldDo.ttf')]
CH="ABCDEFGHIJKLMNÑOPQRSTUVWXYZabcdefghijklmnñopqrstuvwxyz0123456789áéíóúüÁÉÍÓÚÜ¡!¿?&.,'-+"
def rdp(p,e):
    if len(p)<3:return p
    a,b=p[0],p[-1];d=b-a;l=np.hypot(*d);h=np.abs(d[0]*(p[:,1]-a[1])-d[1]*(p[:,0]-a[0]))/l if l>1e-9 else np.hypot(*(p-a).T);i=int(h.argmax())
    return np.vstack([rdp(p[:i+1],e)[:-1],rdp(p[i:],e)]) if h[i]>e else np.vstack([a,b])
def g(x):
    n,f,c=x;H=420
    try:
        P=np.vstack([np.array(p) for p in TextPath((0,0),c,size=1,prop=FontProperties(fname=f'src/{f}')).to_polygons() if len(p)>2]);mn=P.min(0);T,wd=trace(mask(c,f,H),6);o=[]
        for p,cl,ty in T:
            L=np.hypot(*np.diff(p,axis=0).T).sum()
            if ty=='punto' or L<wd*2.2:
                m=p.mean(0)
                if len(T)>1 and c not in "ijÑñáéíóúüÁÉÍÓÚÜ.,'!¡¿?" :continue
                p=np.array([m+[-2,-9],m+[2,9]]);cl=False
            elif not cl:
                k=min(6,len(p)-1)
                for e,s in((0,p[0]-p[k]),(1,p[-1]-p[-1-k])):
                    s=s/(np.hypot(*s)+1e-9)*wd*.8;p=np.vstack([p[0]+s,p]) if e==0 else np.vstack([p,p[-1]+s])
            q=rdp(p,.7) if not cl else np.vstack([rdp(p[:len(p)//2+1],.7)[:-1],rdp(p[len(p)//2:],.7)])
            o.append([int(cl)]+((( q-20)/H+mn)*1000).round().astype(int).ravel().tolist())
        return n,c,o
    except Exception as e:return n,c,None
if __name__=='__main__':
    R=[]
    with Pool(3) as p:res=p.map(g,[(n,f,c) for n,f in F for c in CH],8)
    out=[]
    for n,f in F:
        t=TTFont(f'src/{f}');cm=t.getBestCmap();u=t['head'].unitsPerEm;w=lambda c:round(t['hmtx'][cm[ord(c)]][0]/u*1000) if ord(c) in cm else None
        G={c:[w(c),o] for nn,c,o in res if nn==n and o and w(c)};print(n,len(G),'faltan',[c for c in CH if c not in G]);out.append(dict(n=n,sp=w(' '),g=G))
    # Letras que salieron mal al trazar y se corrigieron a mano
    for n,G in json.load(open('letras-corregidas.json')).items():next(f for f in out if f['n']==n)['g'].update(G)
    json.dump(out,open('../letras.json','w'),ensure_ascii=False,separators=(',',':'))
    im=Image.new('RGB',(1500,960),'#111');d=ImageDraw.Draw(im)
    for r,f in enumerate(out):
        x=20
        for c in 'Mi Peña ¡Feliz Año! Café Luz & Sol 2027':
            if c==' ':x+=f['sp']*.09;continue
            if c not in f['g']:continue
            a,o=f['g'][c]
            for q in o:
                p=np.array(q[1:]).reshape(-1,2)*.09;l=[(x+u,110+r*155-v) for u,v in p];d.line(l+(l[:1] if q[0] else []),fill='#fff',width=4,joint='curve')
            x+=a*.09
    im.save('muestra.png')
