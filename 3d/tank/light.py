from lib import *
g=G(-9,9,-11,11,14);X,Y,Z,A=g.X,g.Y,g.Z,g.AX;P=(X,Y,Z)
smax=lambda a,b,k:-smin(-a,-b,k)
def rbox(p,c,b,r):
    q=[np.abs(p[i]-c[i])-b[i]+r for i in range(3)];return np.sqrt(sum(np.maximum(t,0)**2 for t in q))+np.minimum(np.maximum.reduce(q),0)-r
def prof(y,z,g=0):      # профиль гусеницы: низ плоский, спереди и сзади скос
    a=np.abs(y);d=mx(a-8.6+g,z-5.3+g,(a*.78+(-z)*.62)-5.55+g*1.1);return smax(d,(a*.62+z*.78)-8.0+g,.8)
def track(p):
    x,y,z=np.abs(p[0]),p[1],p[2];o=prof(y,z);d=smax(o,np.abs(x-5.55)-1.85,.5)
    s=np.where(np.abs(y)>7.0,z*1.0,y);d=d+0*s      # звенья
    return mx(d,-mx(prof(y,z,1.0),6.85-x,1.0-z))                                                                   # ниша с колёсами
WH=[(-4.9,1.6,1.0),(-1.65,1.5,1.0),(1.65,1.5,1.0),(4.9,1.6,1.0)]
def wheels(p):
    x,y,z=np.abs(p[0]),p[1],p[2]
    return mn(*[mx(smax(np.hypot(y-a,z-b)-r,x-7.3,.3),6.0-x) for a,b,r in WH])
def body(p):
    x,y,z=np.abs(p[0]),p[1],p[2]
    d=rbox(p,(0,.2,2.4),(4.6,8.3,4.5),1.0);d=mx(d,(-y*.70+z*.72)-9.6)
    d=smin(d,mx(rbox(p,(0,.2,6.0),(7.0,7.6,.95),.75),(-y*.70+z*.72)-9.3),.35)                                   # крылья над гусеницами
    t=ell((p[0],p[1],np.maximum(z-7.2,0)),(0,1.9,0),(5.3,5.3,3.6));d=smin(d,mx(t,5.0-z),.35)                   # башня
    d=smin(d,smax(np.hypot(p[0],y-2.6)-2.75,mx(z-11.2,7-z),.4),.3)                                                     # люк
    d=smin(d,mx(cap(p,(0,-1,7.95),(0,-7.2,7.7),1.5,1.4),-7.9-y),.4);d=smin(d,smax(np.hypot(p[0],z-7.75)-1.95,np.abs(y+7.0)-.95,.6),.15)   # дуло-носик, лежит на корпусе
    return d
_b,_t=body,track;ZB=4.2;Q=ZB/7.0
sq=lambda p:(p[0],p[1],np.where(p[2]<ZB,p[2]/Q,p[2]+7.0-ZB))       # нижняя часть приземистее
body=lambda p:_b(sq(p));track=lambda p:_t(sq(p))
bod0=body;T0=(0,1.9)
def star(p,R=2.25,cy=2.6):
    a=np.arctan2(p[0],p[1]-cy);rr=np.hypot(p[0],p[1]-cy);w=np.pi/5;a=np.abs((a+w)%(2*w)-w)   # пятиконечная
    x0,y0=rr*np.cos(a),rr*np.sin(a);ri=R*.47;bx,by=ri*np.cos(w),ri*np.sin(w);ex,ey=bx-R,by;n=np.hypot(ex,ey);return ((x0-R)*ey-(y0)*ex)/n*1.0-.05
D=-.8
def details(p):
    x,y,z=p;z=z-D;p=(x,y,z);a=np.abs(x);q=(a,y,z);L=[]
    L.append(rbox(q,(5.45,6.1,5.1),(1.3,1.75,.9),.35))
    L.append(mx(np.hypot(a-4.75,np.maximum(z-5.35,0))-.95,np.abs(y+6.0)-.75,-z+4.4))
    L.append(mx(star(p),z-9.75,7-z))
    return mn(*L)
def body(p):
    x,y,z=p;d=bod0(p);R=np.hypot(x,y-1.9)
    d=d+.28*np.exp(-((y+2.95+.0*x)/.2)**2)*0
    d=smin(d,details(p),.1)
    return d
d=mn(body(P),track(P),wheels(P));V,F=mesh(d,g);x,y,z=V.T;ax=np.abs(x);v=(x,y,z)
W=np.stack([ax,y,z],1)
def dot(c,a,b):
    k=W[np.argmin(np.linalg.norm(W-np.array(c),axis=1))];nb=W[np.linalg.norm(W-k,axis=1)<.8];n=np.linalg.svd(nb-nb.mean(0))[2][2]
    u=np.cross([0,0,1.],n);u/=np.linalg.norm(u);w=np.cross(n,u);return mn(1-np.hypot((W-k)@u/a,(W-k)@w/b),1.4-np.abs((W-k)@n))
tr=mn(mn(body(v),wheels(v))-track(v),ax-3.9)
zz=z-D
bx=mn(.14-rbox((ax,y,zz),(5.45,6.1,5.1),(1.3,1.75,.9),.35),zz-4.72)
mz=mn(-6.0-y,2.3-ax,zz-5.03,.6-np.hypot(x,zz-5.8)+1.95)
st=mn(.12-star((x,y,zz)),zz-9.3)
save(V,F,[mx(bx,mz),tr,st],'li')
