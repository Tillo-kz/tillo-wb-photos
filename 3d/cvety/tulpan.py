from lib import *
g=G(-9,9,-13,13,8);X,Y,Z,A=g.X,g.Y,g.Z,g.AX;P=(X,Y,Z)
def petal(P,c,L1,L2,W,H,deg,rib=.0,z0=.6):     # лепесток: круглое основание, заострённый кончик; стенка внизу отвесная
    u,v=rot(P[0],P[1],c,deg);u=u-c[0];v=v-c[1];z=np.maximum(P[2]-z0,0)
    t=np.where(v<0,-v/L1,v/L2);tc=np.clip(t,0,.999);f=np.where(v<0,np.sqrt(1-tc**2),(1-tc**2.1)**.85)
    w=W*f+.12;hh=(H-z0)*(np.where(v<0,np.sqrt(1-tc**2),(1-tc**2.3)**.6))+.12
    d=(np.sqrt((u/w)**2+(z/hh)**2)-1)*np.minimum(w,hh)*.85
    d=d+rib*np.exp(-(u/.3)**2)*np.clip((v+L1*.5)/1.5,0,1)*np.clip((L2*.72-v)/1.5,0,1)*(P[2]>1)
    return mx(d,v-L2,-v-L1)
side=lambda P:petal((np.abs(P[0]),P[1],P[2]),(2.25,4.7),3.9,6.6,2.95,4.1,-9)
back=lambda P:petal((np.abs(P[0]),P[1],P[2]),(1.2,5.5),3.5,5.3,2.2,3.0,3)
cent=lambda P:petal(P,(0,4.3),4.2,6.0,3.2,5.6,0,.16)
def curve(P,pts,wd,H,rib):                     # лист вдоль кривой
    pts=np.array(pts,float);n=len(pts);best=None
    for i in range(n-1):
        a,b=pts[i],pts[i+1];e=b-a;s=np.clip(((P[0]-a[0])*e[0]+(P[1]-a[1])*e[1])/(e@e),0,1);dx=P[0]-a[0]-s*e[0];dy=P[1]-a[1]-s*e[1];r=np.hypot(dx,dy);t=(i+s)/(n-1)
        if best is None:best=[r,t]
        else:
            m=r<best[0];best=[np.where(m,r,best[0]),np.where(m,t,best[1])]
    r,t=best;w=wd(t);hh=H(t);z=np.maximum(P[2]-.4,0);d=(np.sqrt((r/w)**2+(z/hh)**2)-1)*np.minimum(w,hh)*.85
    return d+rib*np.exp(-(r/.28)**2)*np.clip((t-.12)*8,0,1)*np.clip((.86-t)*8,0,1)*(P[2]>.8)
def bez(p,n=14):
    p=np.array(p,float);t=np.linspace(0,1,n)[:,None];return (1-t)**3*p[0]+3*(1-t)**2*t*p[1]+3*(1-t)*t*t*p[2]+t**3*p[3]
wl=lambda t:.75+1.45*np.sin(np.pi*np.clip(t,0,1)**.8)**.8*(1-t*.25);hl=lambda t:1.5+.8*np.sin(np.pi*np.clip(t,0,1))
L1=bez([(0.5,-10.6),(3.0,-8.6),(4.9,-5.2),(5.5,-.6)]);L2=bez([(-.5,-10.8),(-2.8,-9.6),(-4.8,-7.0),(-5.6,-3.4)])
stem=lambda P:curve(P,[(0,-11),(0,-6),(0,1.5)],lambda t:1.35+0*t,lambda t:2.6+0*t,0)
leaf=lambda P:mn(curve(P,L1,wl,hl,.22),curve(P,L2,wl,hl,.22))
bud=smin(side(P),back(P),.1);bud=smin(bud,cent(P),.1)
gr=smin(stem(P),leaf(P),.18);d=smin(bud,gr,.12)
V,F=mesh(d,g);v=tuple(V.T)
b=mn(side(v),back(v),cent(v));gv=mn(stem(v),leaf(v))
save(V,F,[mn(mn(side(v),back(v))-cent(v),v[2]-.75),b-gv],'tu')
