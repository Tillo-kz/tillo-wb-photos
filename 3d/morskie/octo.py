from lib import *
g=G(-10,10,-10,10,16);X,Y,Z,A=g.X,g.Y,g.Z,g.AX;p=(X,Y,Z)
d=ell(p,(0,.2,9.0),(6.9,6.5,6.2))                           # голова
d=smin(d,ell(p,(0,.1,3.6),(5.2,5.0,5.0)),1.6)
for k in range(8):
    a=np.radians(22.5+45*k);c,s=np.cos(a),np.sin(a);u=lambda r,z:(r*c,r*s,z)
    leg=cap(p,u(2.6,3.4),u(5.6,1.0),1.9,1.65);leg=smin(leg,ell(p,u(6.5,.45),(1.65,1.65,2.15)),.5);d=smin(d,leg,.45)
V,F=mesh(d,g);x,y,z=V.T;ax=np.abs(x);fr=np.clip(-y*2-1,-3,9)
smile=mn(.4-np.abs(np.hypot(x,z-8.55)-1.4),8.05-z,fr)
black=mx(oval(V,2.9,8.9,1.05,1.25),smile)
blush=oval(V,4.55,7.1,1.0,.72)
spots=mx(*[r-np.sqrt((x-a)**2+(y-b)**2+(z-c)**2) for a,b,c,r in((-1.4,-1.6,15.0,1.35),(1.9,-.6,14.8,.95),(.2,1.9,14.9,1.1))])
save(V,F,[mx(blush,spots),black],'octo')
