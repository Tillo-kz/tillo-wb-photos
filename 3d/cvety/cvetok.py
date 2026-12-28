from lib import *
g=G(-11,11,-11,11,9);X,Y,Z=g.X,g.Y,g.Z
def polar(P,n,off):          # сворачиваем в один лепесток
    x,y,z=P;a=np.arctan2(y,x)-off;s=2*np.pi/n;a=a-np.round(a/s)*s;r=np.hypot(x,y);return r*np.cos(a),r*np.sin(a),z
def petal(P,c,R,T,H,z0,notch=.5,cup=.5,rib=.3):   # пухлый лепесток-сердечко; книзу стенка отвесная, нависаний нет
    u,v,z=P;t=(u-c)/R
    w=T*(1+.22*t)                                  # к краю шире
    uu=u+notch*np.exp(-(v/(.42*T))**2)*np.clip(t+.3,0,1)      # выемка на кончике
    top=H-cup*np.exp(-(v/(.55*T))**2)*np.clip(1-abs(t)*.6,0,1)
    return ell((uu,v,np.maximum(z-z0,0)),(c,0,0),(R,w,np.maximum(top,.5)))+rib*np.exp(-(v/.32)**2)*np.clip((u-c+R*.7)/1.5,0,1)*np.clip((c+R*.55-u)/1.2,0,1)
off1=np.pi/2;off2=np.pi/2+np.pi/5
low=lambda P:petal(polar(P,5,off1),5.1,4.0,3.35,3.1,.75,.8,.55,.22)
upp=lambda P:petal(polar(P,5,off2),3.0,3.0,2.3,2.7,2.7,.55,.45,.18)
cen=lambda P:ell((P[0],P[1],np.maximum(P[2]-4.6,0)),(0,0,0),(2.35,2.35,2.1))
def leaf(P):
    q=polar(P,5,off2);u,v,z=q;t=np.clip((u-4.6)/5.0,0,.999);w=2.55*(1-t**1.7)**.8+.1
    d=(np.sqrt((v/w)**2+(np.maximum(z,0)/(1.75-.5*t))**2)-1)*.8;d=d+.22*np.exp(-(v/.28)**2)*(z>.5);return mx(d,u-9.5,4.0-u)
P=(X,Y,Z);d=smin(low(P),upp(P),.12)
dots=np.zeros_like(X)
def full(P):
    C=cen(P)
    for k in range(19):          # зёрнышки по спирали
        r=2.0*np.sqrt((k+.2)/19);a=k*2.39996;zz=4.6+2.1*np.sqrt(max(0,1-(r/2.35)**2));C=smin(C,ell(P,(r*np.cos(a),r*np.sin(a),zz-.05),(.42,.42,.42)),.08)
    return C
C=full(P);d=smin(d,C,.08);d=mn(d,leaf(P))
V,F=mesh(d,g);v=tuple(V.T)
lw,up,ce,le=low(v),upp(v),mn(cen(v)-.32),leaf(v)
upS=np.where(v[2]>2.0,lw-up,-1.0)
ceS=mn(mn(lw,up)-full(v),(v[2]-4.0)*2)
leS=mn(mn(lw,up)-le,1.95-v[2])
save(V,F,[upS,ceS,leS],'cv')
