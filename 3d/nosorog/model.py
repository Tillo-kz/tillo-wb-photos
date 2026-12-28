from lib import *
g=G(-9.5,9.5,-18.5,11,15);X,Y,Z,A=g.X,g.Y,g.Z,g.AX;p=(X,Y,Z);q=(A,Y,Z)
body=ell(p,(0,3.0,3.6),(6.3,6.0,7.0));sh=ell(p,(0,-1.6,4.0),(5.9,4.3,7.5));d=smin(body,sh,.9)
fold=lambda y0,w,dep:dep*np.exp(-((Y-y0)/w)**2)
gr=(fold(.95+.012*(Z-4)**2,.36,.6)+fold(-4.3+.10*(Z-4),.34,.45))*np.clip((Z-.6)*1.2,0,1);d=d+gr      # складки кожи
d=smin(d,ell(q,(5.0,4.4,1.6),(2.4,3.7,4.4)),.6);d=smin(d,ell(q,(5.9,1.6,.6),(1.7,2.5,2.0)),.45)
d=smin(d,ell(q,(5.2,-3.4,1.2),(2.0,3.4,3.2)),.55);d=smin(d,ell(q,(5.5,-6.1,.6),(1.75,1.9,2.0)),.4)
# голова: опущена, подбородок на столе
hd=ell(p,(0,-6.5,5.1),(4.6,4.1,4.9));hd=smin(hd,ell(q,(2.7,-7.2,4.0),(2.0,2.6,2.8)),.8)            # череп и скулы
mzl=cap((X*.80,Y,Z),(0,-8.4,4.3),(0,-11.4,3.6),3.35,2.7);hd=smin(hd,mzl,1.3)                       # вытянутая морда
hd=smin(hd,ell(p,(0,-12.2,2.5),(3.2,1.9,2.75)),.9)                                                  # широкая губа
hd=smin(hd,ell(p,(0,-11.4,5.1),(2.2,1.9,1.5)),.9)                                                    # бугор под рогом
d=smin(d,hd,.45);d=smin(d,ell(p,(0,-6.9,1.0),(4.1,6.7,2.9)),.6)                                       # шея и подбородок сплошные до стола
mz=2.15+.10*np.clip(-Y-11,-2,4)*0+.13*A;mg=np.exp(-((Z-mz)/.27)**2)*np.clip((-9.7-Y)/.8,0,1);d=d+.25*mg*(np.abs(d)<1.2)
d=mx(d,-ell(q,(1.45,-13.85,3.9),(.5,.75,.45)))                                                       # ноздри
def horn(P,pts,rs):return mn(*[cap(P,a,b,u,v) for a,b,u,v in zip(pts[:-1],pts[1:],rs[:-1],rs[1:])])
def bez(P0,n=8):
    P0=np.array(P0,float);t=np.linspace(0,1,n)[:,None];return [tuple(v) for v in (1-t)**2*P0[0]+2*(1-t)*t*P0[1]+t*t*P0[2]]
H1=bez([(0,-11.6,5.7),(0,-13.4,8.5),(0,-12.0,12.4)],16);R1=np.linspace(1.9,.55,16)
H2=bez([(0,-8.8,7.3),(0,-9.5,9.2),(0,-8.7,11.1)],10);R2=np.linspace(1.35,.55,10)
hf=lambda P:mn(horn(P,H1,R1),horn(P,H2,R2));d=smin(d,hf(p),.22)
# ушки листиком
def ear(P):
    x,y,z=P;s_=(x-3.0)*.32+(z-8.3)*.947;w_=(x-3.0)*.947-(z-8.3)*.32;t=np.clip(s_/4.3,0,.999);w=(.75+1.9*t*(1-t)*1.6+.0)*(1-t**6);th=.85-.25*t
    return mx((np.sqrt((w_/(w+.15))**2+((y+4.7)/th)**2)-1)*.62,-s_-1.0,s_-4.2)
er=ear(q);er=mx(er,-ell((A-.33*(Z-10.6),Y,Z),(3.8,-5.55,10.6),(.8,.55,1.4)));d=smin(d,er,.4)
d=smin(d,cap(p,(0,8.3,6.2),(0,8.9,2.2),.75,.6),.4);d=smin(d,ell(p,(0,8.9,1.0),(.95,.85,1.7)),.3)     # хвостик
# копытца
nail=lambda P:mn(*[ell(P,(cx,cy,.55),(.72,.62,.95)) for cx,cy in((4.4,-7.35),(5.6,-7.85),(6.75,-7.3))]);d=smin(d,nail(q),.12)
V,F=mesh(d,g);x,y,z=V.T;ax=np.abs(x);v=(ax,y,z)
light=mx(.16-hf((x,y,z)),.14-nail(v))
def dot(c,a,b):         # овал на боку головы
    W=np.stack([ax,y,z],1);k=W[np.argmin(np.linalg.norm(W-np.array(c),axis=1))];nb=W[np.linalg.norm(W-k,axis=1)<.8];n=np.linalg.svd(nb-nb.mean(0))[2][2]
    u=np.cross([0,0,1.],n);u/=np.linalg.norm(u);w=np.cross(n,u);return mn(1-np.hypot((W-k)@u/a,(W-k)@w/b),1.6-np.abs((W-k)@n))
eye=dot((3.5,-8.6,6.2),.92,1.1)
save(V,F,[light,eye],'nos')
