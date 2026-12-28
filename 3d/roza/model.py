from lib import *
g=G(-10,10,-10,10,11);P=(g.X,g.Y,g.Z)
smax=lambda a,b,k:-smin(-a,-b,k)
def layer(P,n,off,Rb,Rt,h,dip,th,flo,tw,puff,roll=.35,p=1.25):   # слой лепестков внахлёст: один край снаружи, другой уходит под соседа
    x,y,z=P;s=2*np.pi/n;r=np.hypot(x,y);a=np.arctan2(y,x)-off;f=(a-np.round(a/s)*s)/(s/2)
    zz=np.clip(z,0,h);R=Rb+(Rt-Rb)*(1-(1-zz/h)**p)
    fall=np.clip(z/2.2,0,1);R=R-(tw*f*.5+puff*np.abs(f)**2.6)*fall
    H=h-dip*np.abs(f+.10)**2.2;R=R+roll*np.clip((z-H+1.5)/1.5,0,1)**2
    d=smax((r-R)*.85,(z-H)*.75,.5)
    return smax(d,mn((R-th-r)*.85,z-flo),.3)
O=np.pi/2
S=[(5,O,4.9,7.3,4.7,1.7,1.45,2.6,1.0,.55),(5,O+.75,4.3,6.0,6.1,1.7,1.3,4.0,.9,.45),(4,O+.2,3.6,4.7,7.2,1.5,1.2,5.4,.8,.35),(3,O+1.1,2.9,3.45,8.0,1.3,1.1,6.4,.75,.3)]
def core(P):      # закрученная серединка
    x,y,z=P;r=np.hypot(x,y);a=np.arctan2(y,x);top=8.5-.16*r**2
    q=(r/1.02-a/(2*np.pi)+.25);w=np.abs(q-np.round(q))*1.02;gr=.95*np.exp(-(w/.2)**2)*np.clip((r-.25)/.3,0,1)
    return smax(r-2.15,(z-top+gr)*.7,.3)
def leaf(P):
    x,y,z=P;s=2*np.pi/5;a=np.arctan2(y,x)-(O+s/2);a=a-np.round(a/s)*s;r=np.hypot(x,y);u=r*np.cos(a);v=r*np.sin(a)
    t=np.clip((u-4.6)/4.3,0,.999);w=2.5*(1-t**1.7)**.8+.1;d=(np.sqrt((v/w)**2+(np.maximum(z-.3,0)/(1.5-.35*t))**2)-1)*.8
    return mx(d+.2*np.exp(-(v/.28)**2)*(z>.6),u-8.8,3.5-u)
bl=lambda P:mn(*[layer(P,*q) for q in S],core(P))
d=mn(bl(P),leaf(P))
V,F=mesh(d,g);v=tuple(V.T)
save(V,F,[mn(bl(v)-leaf(v),1.95-v[2])],'ro')
