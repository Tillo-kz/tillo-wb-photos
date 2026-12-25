import sys,pickle,numpy as np
sys.path.insert(0,'/home/claude/tillo-wb-photos/tools')
from paintsmooth import iso_cut
from sdfgrid import largest_shell,check_closed
from supportfree import check,report
from skimage.measure import marching_cubes
h=.23
class G:
    def __init__(s,x0,x1,y0,y1,z1):
        s.lo=np.array([x0,y0,-h]);n=[int((b-a)/h)+2 for a,b in((x0,x1),(y0,y1),(-h,z1))]
        s.X,s.Y,s.Z=[a.astype(np.float32) for a in np.meshgrid(*[s.lo[i]+h*np.arange(n[i]) for i in range(3)],indexing='ij')];s.AX=np.abs(s.X)
def rot(x,y,c,deg):   # поворот вокруг вертикали в точке c
    a=np.radians(deg);u=x-c[0];v=y-c[1];return c[0]+u*np.cos(a)+v*np.sin(a),c[1]-u*np.sin(a)+v*np.cos(a)
def ell(p,c,r):
    q=[(a-b)/s for a,b,s in zip(p,c,r)];k0=np.sqrt(sum(a*a for a in q));k1=np.sqrt(sum((a/s)**2 for a,s in zip(q,r)));return k0*(k0-1)/(k1+1e-6)
def cap(p,a,b,r1,r2):
    a=np.array(a,float);d=np.array(b,float)-a;t=np.clip(sum((p[i]-a[i])*d[i] for i in range(3))/(d@d),0,1)
    return np.sqrt(sum((p[i]-a[i]-t*d[i])**2 for i in range(3)))-(r1+(r2-r1)*t)
def smin(a,b,k):
    H=np.clip(.5+.5*(b-a)/k,0,1);return b*(1-H)+a*H-k*H*(1-H)
mn=lambda *a:np.minimum.reduce(np.broadcast_arrays(*a)); mx=lambda *a:np.maximum.reduce(np.broadcast_arrays(*a))
def mesh(d,g):
    d=d.astype(np.float32);d[:,:,0]=1e4;v,f,_,_=marching_cubes(d,0,spacing=(h,)*3);v=v+g.lo;t=v[f]
    if np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()<0:f=f[:,[0,2,1]]
    V,F=largest_shell(v,f.astype(np.int64));V[np.abs(V[:,2])<.01,2]=0;return V,F
def oval(V,x0,z0,rx,rz):     # плоский овал краской на поверхности, симметрично
    W=np.stack([np.abs(V[:,0]),V[:,1],V[:,2]],1);c=W[np.argmin((W[:,0]-x0)**2+(W[:,2]-z0)**2+1e3*(W[:,1]>0))]
    nb=W[np.linalg.norm(W-c,axis=1)<.9];n=np.linalg.svd(nb-nb.mean(0))[2][2];u=np.cross([0,0,1.],n);u/=np.linalg.norm(u);w=np.cross(n,u)
    return mn(1-np.hypot((W-c)@u/rx,(W-c)@w/rz),2-np.abs((W-c)@n))
def save(V,F,scores,name):    # scores: функции цветов 2..K (последний важнее)
    S=np.zeros((len(V),len(scores)+1))
    for i,s in enumerate(scores):
        S[:,i+1]=np.clip(s*(i+1),-2,2)
        S[s>0,1:i+1]=-1
    S[:,0]=-np.clip(np.max(scores,0),0,2)*1.5
    V2,F2,L2,_=iso_cut(V,F,S);t=V2[F2];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;nz=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])[:,2]/(2*a+1e-12)
    lay=(t[:,:,2].mean(1)/.24).astype(int);M=np.zeros((lay.max()+1,S.shape[1]));np.add.at(M,(lay,L2),a)
    print(name,len(F2),'рёбра',check_closed(F2),np.ptp(V2,0).round(1),'площадь',a.sum().round(),'смен',int(((M>.03).sum(1)-1).clip(0).sum()),'круче45:',a[(nz<-.707)&(t[:,:,2].mean(1)>.05)].sum().round(1),report(check(V2,F2,floor_z=0,floor_r=50),''))
    pickle.dump((V2,F2,L2),open(name+'.pkl','wb'))
