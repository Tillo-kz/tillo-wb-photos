import lib;lib.h=h=.2
from lib import *
h=.2
g=G(-11.5,11.5,-17.5,16,8.5);X,Y,Z0,A=g.X,g.Y,g.Z,g.AX
K=2.0;um=lambda z:np.where(z<.7,z,.7+(z-.7)/K)   # тело вытянуто вверх, лапы и усы нет
Z=um(Z0);p=(X,Y,Z);q=(A,Y,Z)
tri=lambda t,w:np.abs((t/w)%1-.5)*2
def chain(q,pts,rs,k=.25):return smin(*[cap(q,a,b,r0,r1) for a,b,r0,r1 in zip(pts[:-1],pts[1:],rs[:-1],rs[1:])],k) if len(pts)==3 else mn(*[cap(q,a,b,r0,r1) for a,b,r0,r1 in zip(pts[:-1],pts[1:],rs[:-1],rs[1:])])
def curve(P,n=9):
    P=np.array(P,float);t=np.linspace(0,1,n)[:,None];return [tuple(v) for v in ((1-t)**3*P[0]+3*(1-t)**2*t*P[1]+3*(1-t)*t*t*P[2]+t**3*P[3])]
def rotz(x,y,deg,c):
    a=np.radians(deg);u,v=x-c[0],y-c[1];return u*np.cos(a)-v*np.sin(a),u*np.sin(a)+v*np.cos(a)
# брюшко с сегментами по краю
seg=.22*np.clip(1-tri(Y+.3,1.75)*3.2,0,1)
abd=mx(ell(p,(0,3.6,.2),(5.75,9.6,3.0)),Z-1.9)+seg*(Z>.0)
# крылья: левое поверх правого
def wing(x,y,z,s,up):
    u,v=rotz(x,y,-s*3.2,(s*2.35,-4.));th=np.degrees(np.arctan2(u*s+1.9,v+2.2));R=np.hypot(u*s+1.9,v+2.2)
    vein=.34*np.clip(1-tri(th+1,8.)*2.2,0,1)*np.clip((R-4.6)/3,0,1)*np.clip((z-1.1)*1.5,0,1)*np.clip((8.4-np.abs(v-7.2))/1.5,0,1)
    rx=3.25-.35*np.clip((-v+3)/5,0,1);k=(np.abs(u/rx)**2.5+np.abs((v-7.4)/9.6)**2.5+np.abs((z-.35-up)/3.05)**2.5)**(1/2.5)
    return mx((k-1)*2.9+vein,-(z-.85)*.8)
wr=wing(X,Y,Z,1,-.25);wl=wing(X,Y,Z,-1,.15)
# переднеспинка
ps=lambda x,y,z,o=0:((np.abs(x)/(5.35-.10*(y+6.3)*-1))**2.3+(np.abs(y+6.4)/3.75)**2.3+(np.abs(z-.6)/3.0)**2.3)**(1/2.4)
pro=mx((ps(X,Y,Z)-1)*3.1,-(Z-.75)*.8)
bodyf=mx(ell(p,(0,-6.3,.3),(5.0,3.5,2.6)),Z-1.6)
head=smin(ell(p,(0,-9.7,1.2),(2.2,1.8,1.55)),ell(p,(0,-10.6,.5),(1.15,1.2,1.0)),.4)
# лапы: бедро, голень с шипами, лапка
q=(A,Y,Z0)
legs=[]
for a,b,c,e in(((3.0,-6.4),(6.2,-8.0),(7.3,-10.6),(8.0,-11.8)),((3.4,-1.4),(7.2,-2.2),(8.8,.6),(9.6,1.9)),((3.6,3.0),(7.0,4.6),(8.2,9.0),(8.9,11.0))):
    legs.append(mn(cap(q,(*a,1.9),(*b,1.15),1.9,1.35),smin(cap(q,(*b,.95),(*c,.85),1.2,1.0),cap(q,(*c,.85),(*e,.8),.95,.9),.2)))
legs=mn(*legs)
an=curve([(1.0,-10.6,.95),(1.7,-13.2,.85),(3.6,-15.0,.8),(6.0,-15.6,.75)]);rs=np.linspace(1.0,.85,len(an))
ant=mn(*[cap(q,a,b,u,w) for a,b,u,w in zip(an[:-1],an[1:],rs[:-1],rs[1:])])
d=smin(abd,bodyf,.5);d=mn(d,wr);d=mn(d,wl);d=smin(d,pro,.05);d=smin(d,head,.12);d=smin(d,legs,.25);d=smin(d,ant,.2)
V,F=mesh(d,g);x,y,z=V.T;z=um(z);ax=np.abs(x)
pv=ps(x,y,z);onpro=mn(.35-(pv-1)*3.3,z-.95,-(y+2.6)+.0)
onpro=np.where((np.abs((pv-1)*3.3)<.16)&(z>.9),1.,-1.)*np.clip(np.abs(.16-np.abs((pv-1)*3.3))*6,0.02,1)
# тёмное пятно-«бабочка» в середине, светлая кайма по краю
r=((ax/3.95)**2.2+(np.abs(y+6.1)/2.7)**2.2)**(1/2.2);notch=.35*np.exp(-(x/.7)**2)*(y<-6)
tan=mn(onpro,(r-1+notch)*2.5)
eye=.10-ell((ax,y,z),(1.75,-10.55,1.7),(.85,.95,.55))
save(V,F,[tan,eye],'fin')
