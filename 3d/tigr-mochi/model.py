import sys,pickle,numpy as np
sys.path.insert(0,'/home/claude/tillo-wb-photos/tools')
from paintsmooth import iso_cut
from sdfgrid import largest_shell,check_closed
from skimage.measure import marching_cubes
h=0.13; lo=np.array([-9.1,-9.1,-0.13]); n=[141,141,118]
X,Y,Z=np.meshgrid(*[lo[i]+h*np.arange(n[i]) for i in range(3)],indexing='ij',sparse=False)
X,Y,Z=[a.astype(np.float32) for a in (X,Y,Z)]
def ell(c,r,x=None,y=None,z=None):
    x=X if x is None else x;y=Y if y is None else y;z=Z if z is None else z
    q=[(a-b)/s for a,b,s in zip((x,y,z),c,r)]
    k0=np.sqrt(sum(a*a for a in q)); k1=np.sqrt(sum((a/s)**2 for a,s in zip(q,r)))
    return k0*(k0-1)/(k1+1e-6)
def cap(a,b,r1,r2,x=None,y=None,z=None):
    x=X if x is None else x;y=Y if y is None else y;z=Z if z is None else z
    a=np.array(a,float);d=np.array(b,float)-a
    t=np.clip(((x-a[0])*d[0]+(y-a[1])*d[1]+(z-a[2])*d[2])/(d@d),0,1)
    return np.sqrt((x-a[0]-t*d[0])**2+(y-a[1]-t*d[1])**2+(z-a[2]-t*d[2])**2)-(r1+(r2-r1)*t)
def smin(a,b,k):
    H=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-H)+a*H-k*H*(1-H)
AX=np.abs(X)
d=ell((0,0,3.9),(7.3,6.7,8.7))                                   # тело-капля: голова и тело одно целое
d=smin(d,ell((4.6,-1.6,5.4),(2.9,3.9,2.9),x=AX),1.6)             # щёчки
ear=ell((4.35,.5,12.0),(2.05,1.35,2.2),x=AX); ear=np.maximum(ear,-ell((4.45,-1.15,12.3),(1.15,.8,1.25),x=AX)); d=smin(d,ear,.7)
d=smin(d,ell((1.25,-6.2,5.0),(1.75,1.45,1.4),x=AX),.35)          # мордочка
nose=ell((0,-6.85,6.0),(1.05,.62,.72)); d=smin(d,nose,.12)
d=smin(d,ell((2.5,-5.9,.4),(1.75,2.1,2.0),x=AX),.45)             # лапки
d=smin(d,ell((5.5,-1.8,.3),(2.1,3.0,2.2),x=AX),.9)               # бёдра
T=[(0,5.6,.6),(1.6,6.5,1.0),(3.4,6.3,2.0),(4.9,5.3,3.6),(5.7,4.2,5.4),(5.7,3.5,7.0)]
from scipy.interpolate import CubicSpline
T0=np.array([(-.6,4.6,.5),(1.3,6.0,.75),(3.2,6.1,1.9),(4.7,5.2,3.6),(5.5,4.2,5.4),(5.5,3.5,7.0)]);T=CubicSpline(np.arange(6),T0)(np.linspace(0,5,26))
tail=np.minimum.reduce([cap(T[i],T[i+1],1.4,1.3) if False else cap(T[i],T[i+1],1.42-.004*i,1.42-.004*(i+1)) for i in range(25)]); d=smin(d,tail,.6)
d[:,:,0]=1e4                                  # срез ровно по столу
v,f,_,_=marching_cubes(d.astype(np.float32),0,spacing=(h,)*3); v=v+lo
t=v[f]
if np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()<0: f=f[:,[0,2,1]]
V,F=largest_shell(v,f.astype(np.int64))
x,y,z=V.T; ax=np.abs(x); mx=np.maximum.reduce; mn=lambda *a:np.minimum.reduce(np.broadcast_arrays(*a))
fr=np.clip(-y*2-1,-3,9); th=np.degrees(np.arctan2(x,y)); at=np.abs(th)
def st(p,q,w1,w2,x_,y_):
    p=np.array(p,float);D=np.array(q,float)-p;t=np.clip(((x_-p[0])*D[0]+(y_-p[1])*D[1])/(D@D),0,1)
    return (w1+(w2-w1)*t)-np.hypot(x_-p[0]-t*D[0],y_-p[1]-t*D[1])
def band(z0,w,tm,dr): return w*np.sqrt(np.clip(1-(at/tm)**2,0,1))-np.abs(z-z0-dr*at/60)-(at>tm)*1.
def cheek(z0,w,t0,t1):
    t=(at-t0)/(t1-t0);return np.where((t>0)&(t<1),w*np.sqrt(np.clip(t*6,0,1))*np.clip(1-t,0,1)**.5-np.abs(z-z0),-1)
noear=np.clip(3.2-ax+.0*z,-3,9)
# глаза: краска вровень с поверхностью, овал в касательной плоскости
W=np.stack([ax,y,z],1);c=W[np.argmin((ax-2.95)**2+(z-7.3)**2+1e3*(y>0))]
nb=W[np.linalg.norm(W-c,axis=1)<.9];nn=np.linalg.svd(nb-nb.mean(0))[2][2];u=np.cross([0,0,1.],nn);u/=np.linalg.norm(u);w=np.cross(nn,u)
eye=mn(1-np.hypot((W-c)@u/.95,(W-c)@w/1.12),2-np.abs((W-c)@nn))
black=mx([eye,-ell((0,-6.95,6.02),(1.12,.95,.8),x,y,z),
 mn(st((0,-3.9),(0,2.7),.45,.6,x,y),z-9.8,noear),mn(st((1.7,-3.5),(1.75,1.9),.42,.5,ax,y),z-9.8,noear),
 cheek(7.9,.62,62,124),cheek(5.7,.62,62,126)])
bk=mx([band(7.9,.62,44,0),band(5.7,.62,44,0)])
P=np.array(T,float);best=np.full(len(V),9.);s=np.zeros(len(V));acc=0
for i in range(len(P)-1):
    a=P[i];D=P[i+1]-a;ln=np.linalg.norm(D);t=np.clip(((V-a)@D)/ln**2,0,1);q=np.linalg.norm(V-a-t[:,None]*D,axis=1)
    m=q<best;best[m]=q[m];s[m]=acc+t[m]*ln;acc+=ln
black=mx([black,bk]); tip=s-(acc-1.7)
black=np.where((best<1.95)&(y>2),np.where(best<1.62,tip,-1),black)
white=mx([-ell((1.25,-6.5,4.95),(1.95,2.0,1.6),ax,y,z)])
white=mn(white,1)
S=np.stack([np.zeros(len(V)),np.clip(white,-1,1),np.clip(black*2,-2,2)],1)
S[black>0,1]=-1
V[np.abs(V[:,2])<.01,2]=0
V2,F2,L2,_=iso_cut(V,F,S)
print(len(F),len(F2),np.bincount(L2),'откр.рёбра',check_closed(F2),np.ptp(V2,0).round(2))
pickle.dump((V2,F2,L2),open('m.pkl','wb'))
