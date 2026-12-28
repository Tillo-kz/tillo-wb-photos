from lib import *
g=G(-8,8,-8,8,14);P=(g.X,g.Y,g.Z)
smax=lambda a,b,k:-smin(-a,-b,k)
def layer(P,n,off,Rm,Rb,Rt,zm,h,dip,th,puff,pw=2.0,flo=None):   # слой из n лепестков: стенка толщиной th, верхний край заострён
    x,y,z=P;s=2*np.pi/n;a=np.arctan2(y,x)-off;f=(a-np.round(a/s)*s)/(s/2);r=np.hypot(x,y)
    zz=np.clip(z,0,h);R=np.where(zz<zm,Rm-(Rm-Rb)*((zm-zz)/zm)**2,Rm-(Rm-Rt)*((zz-zm)/(h-zm))**2)
    R=R-puff*np.abs(f)**3+.16*np.exp(-(f/.10)**2)*0-.16*np.exp(-(f/.055)**2)*np.clip((z-1.2)/1.5,0,1)*np.clip((h-1.2-z)/1.5,0,1)     # пухлость и жилка
    H=h-dip*np.abs(f)**pw
    d=smax((r-R)*.9,(z-H)*.62,.55)
    if th:d=smax(d,mn((R-th-r)*.9,z-(flo or 0)),.35) if flo is None else smax(d,mn((R-th-r)*.9,(z-flo)),.3)
    return d
O=np.pi/2
L1=lambda P:layer(P,3,-O,6.3,5.1,5.45,3.8,7.7,4.9,1.4,.7,1.9,5.0)
L2=lambda P:layer(P,3,O,4.95,3.6,3.9,3.8,9.2,3.7,1.35,.4,1.9,6.5)
L3=lambda P:layer(P,3,-O,3.2,2.6,2.2,4.0,9.7,2.6,1.1,.25,1.9,7.9)
L4=lambda P:smax(np.hypot(P[0],P[1])-1.15,(np.hypot(P[0],P[1])**2*.5+P[2]-9.2)*.7,.4)
d=mn(L1(P),L2(P),L3(P),L4(P))
V,F=mesh(d,g);v=tuple(V.T);a,b,c,e=L1(v),L2(v),L3(v),L4(v)
save(V,F,[mn(mn(a,c,e)-b,v[2]-2.0)],'bu')
