from lib import *
g=G(-9.5,9.5,-8,8,20);X,Y,Z,A=g.X,g.Y,g.Z,g.AX
tri=lambda t,w:np.abs((t/w)%1-.5)*2
def tilt(x,y,z,deg,zc=9.):
    a=np.radians(deg);u=x;v=z-zc;return u*np.cos(a)-v*np.sin(a),y,zc+u*np.sin(a)+v*np.cos(a)
def box(p,c,r,n=3.):
    q=[np.abs(a-b)/s for a,b,s in zip(p,c,r)];k=(q[0]**n+q[1]**n+q[2]**n)**(1/n);return (k-1)*min(r)
def cone(x,y,z,r0,r1,h,sy=.88):return (np.hypot(x,y/sy)-(r0+(r1-r0)*np.clip(z/h,0,1)))*.9
def build(kind,name,pal):
    TL={'A':7,'B':-4}[kind]
    def parts(x,y,z,full=True):
        ax=np.abs(x);h=tilt(x,y,z,TL);ha=(np.abs(h[0]),h[1],h[2]);r={}
        r['head']=smin(box(h,(0,0,12.6),(5.9,5.2,4.9)),ell(h,(0,0,10.2),(4.9,4.5,3.7)),1.3)
        r['head']=smin(r['head'],ell(ha,(5.9,.3,12.0),(1.05,.95,1.4)),.5)
        r['pants']=mx(smin(cone(x,y,z,4.7,4.1,4.2),mx(cone(x,y,z,4.7,4.1,4.2),z-4.2),.1),z-4.6)
        r['pants']=smin(r['pants'],ell((ax,y,z),(2.45,-3.1,.35),(2.0,2.5,2.0)),.4)
        r['shirt']=smin(ell((x,y,z),(0,0,6.4),(4.35,3.75,4.3)),mx(cone(x,y,z,4.6,4.0,6.5),3.2-z,z-7.2),.6)
        up=lambda s:((s*3.5,-.6,6.6),(s*5.6,-2.9,10.4))
        arms=[]
        def one(a,b,rh):
            a,b=np.array(a),np.array(b);D=b-a;L=np.linalg.norm(D);t=((x-a[0])*D[0]+(y-a[1])*D[1]+(z-a[2])*D[2])/(L*L)
            skin=smin(cap((x,y,z),a,b,1.3,1.35),ell((x,y,z),b+D/L*.5,(rh,rh,rh)),.4);sl=mx(cap((x,y,z),a,b,1.6,1.65),(t-.42)*L);return skin,sl,(t-.42)*L
        arms.append(one(*up(1),1.45))
        arms.append(one(*up(-1),1.45) if kind=='B' else one((-3.6,-.3,7.0),(-3.75,-1.3,5.2),1.2))
        r['arms']=arms;return r,h
    r,h=parts(X,Y,Z);sh=r['shirt'];d=smin(r['pants'],sh,.15)
    for sk,sl,t in r['arms']:d=smin(d,sl,.3)
    d=smin(d,r['head'],1.1)
    for i,(sk,sl,t) in enumerate(r['arms']):d=smin(d,sk,.5 if kind=='A' and i else .12)
    d=mx(d,(1.0*(1-Z/2.7)-A)*.9)                                             # просвет между ногами
    if kind=='B':
        br=mn(*[ell(h,(1.4+a,b,16.9+c),(q,q,q*.9)) for a,b,c,q in((-1.5,-.9,.0,1.35),(.1,-1.5,0,1.35),(1.5,-.7,-.2,1.3),(-1.3,.9,.1,1.35),(.3,1.3,.05,1.4),(1.6,.9,-.2,1.25),(.1,0,.4,1.5))]);d=smin(d,br,.12)
    else:
        hair=mx(r['head']-.38,(15.0+.75*tri(np.degrees(np.arctan2(h[1],h[0]))+8,40)-h[2])*.8)
        for a,b,c,q in((-2.2,-.6,18.7,-3.1),(.3,.3,19.3,.7),(2.7,-.3,18.6,3.6)):hair=smin(hair,cap(h,(a,b,16.6),(q,b+.3,c-.6),1.7,.75),.4)
        d=smin(d,hair,.08)
    V,F=mesh(d,g);x,y,z=V.T
    r,h=parts(x,y,z);hx,hy,hz=h;H=np.stack([hx,hy,hz],1);fr=np.clip(-hy*2-1,-3,9)
    sk=mn(*[np.maximum(a[0],-a[2]) for a in r['arms']])                       # кожа рук
    slv=mn(*[a[1] for a in r['arms']]);oth=mn(r['pants'],r['shirt'],slv)
    hand=.12-sk
    neck=8.35+0*z
    cloth=mn(np.where(slv<.12,9.,neck-z),-hand)
    pants=3.75+.95*tri(np.degrees(np.arctan2(y,x))+15,40)-.45-z;pants=mn(pants,-hand)
    eye=mn(oval(H,2.6,12.6,1.25,1.5),13.55-.12*np.abs(hx)-hz)
    if kind=='A':
        m=mn((1-((np.abs(hx)/2.15)**2.6+(np.abs(hz-9.95-.10*hx)/1.15)**2.6)**(1/2.6))*1.2,fr);teeth=mx(mn(.5-np.abs(hx+.75),hz-9.95-.10*hx),mn(.5-np.abs(hx-.85),-(hz-9.95-.10*hx)));m=m*.8
        hairc=mx(.10-(mx(r['head']-.38,(15.0+.75*tri(np.degrees(np.arctan2(hy,hx))+8,40)-hz)*.8)),hz-16.6)
        black=mx(eye,m,hairc,pants);S=[cloth,black,mn(teeth,m+.0,fr)]
    else:
        mouth=mn(1.9-np.hypot(hx,hz-10.9),10.75-hz,mx(np.abs(hx+.6)-.52,10.0-hz),fr)
        s0=(hx+2.45)*.985+(hz-15.05)*.17;s1=-(hx+2.45)*.17+(hz-15.05)*.985
        scar=mn(mx(mn(.40-np.abs(s1),2.55-np.abs(s0)),*[mn(.44-np.abs(s0-k),1.12-np.abs(s1)) for k in(-1.35,1.25)]),fr)
        an=np.degrees(np.arctan2(hy,hx-1.4));pink=mx(mn(hz-16.2,3.0+.5*tri(an,45)-np.hypot(hx-1.4,hy)),.12-ell(h,(1.4,0,17.2),(2.6,2.4,1.4)))
        S=[cloth,pink,mx(eye,mouth,scar,pants)]
    save(V,F,S,name)
import sys
build('B','stB',0)
