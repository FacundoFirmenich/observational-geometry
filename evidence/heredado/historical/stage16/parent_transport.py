#!/usr/bin/env python3
"""Exact algebraic design and local numerical transport on Schwarzschild.
No empirical or synthetic observational data: exact analytic metric is input.
"""
import argparse,csv,json,itertools,math,time
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.linalg import logm
from scipy.integrate import solve_ivp

PAIRS=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
LOOK={p:(i,1) for i,p in enumerate(PAIRS)}|{p[::-1]:(i,-1) for i,p in enumerate(PAIRS)}
SYM=[(i,j) for i in range(6) for j in range(i,6)];IDX={p:i for i,p in enumerate(SYM)}
# Selected by finite numerical rank-revealing search in integer vectors and rest-frame planes.
# Proof relies on exact matrix, not on search nor numerical singular values.
DESIGN=[([0,1,0,0],[1,0,0,0,1,-2]),([0,0,1,0],[0,0,0,1,0,0]),([0,0,0,1],[0,0,1,0,-2,0]),([1,1,1,0],[0,1,-1,0,2,2]),([1,-1,0,1],[0,0,1,2,1,0]),([1,0,-1,-1],[0,1,0,0,0,2]),([1,-1,0,-1],[0,0,0,1,-1,0]),([1,-1,1,0],[0,0,0,0,0,1]),([1,0,-1,1],[1,0,0,0,1,-2]),([1,1,-1,-1],[0,0,0,1,1,-1])]
ETA=np.diag([-1.,1.,1.,1.]); E=np.eye(4);MASS=1.;BASE=np.array([0.,8.,np.pi/2,0.]);NORM=np.linalg.norm

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def algebra(out):
    rows=[]
    for a in range(4):
        r=[0]*84
        for i in range(3):r[21*a+IDX[i,i+3]]=1
        rows.append(r)
    for a,b,c in itertools.combinations(range(4),3):
        for i,j in PAIRS:
            r=[0]*84
            for d,e,f in [(a,b,c),(b,c,a),(c,a,b)]:
                k,s=LOOK[i,j];l,t=LOOK[e,f];r[21*d+IDX[tuple(sorted((k,l)))]]+=s*t
            rows.append(r)
    constraints=sp.Matrix(rows);assert constraints.rank()==24
    basis=sp.Matrix.hstack(*constraints.nullspace());assert basis.shape==(84,60);assert constraints*basis==sp.zeros(28,60)
    rankrows=[]
    for k in range(5):
        # Any k independent directions can be taken to coordinate axes by GL(4).
        # Only tensor symmetries are used, not metric signature.
        unseen=84-21*k-constraints[:,21*k:].rank()
        rankrows.append(dict(independent_directions=k,rank=60-unseen,kernel=unseen))
    assert [r['rank'] for r in rankrows]==[0,20,40,54,60]
    write_csv(out/'direction_ranks.csv',rankrows)
    # Direction-plane contraction in full coordinates.
    def obs(v,p):
        Q=sp.zeros(6,84)
        for i in range(6):
            for a in range(4):
                for j in range(6):Q[i,21*a+IDX[tuple(sorted((i,j)))]]+=v[a]*p[j]
        return Q
    O=sp.Matrix.vstack(*[obs(v,p) for v,p in DESIGN]);L=O*basis
    det=L.det(method='domain-ge');assert det!=0
    inv=L.inv();assert inv*L==sp.eye(60);assert L*inv==sp.eye(60)
    # All directions and bivectors spacelike. For P=(E,B), simple iff E dot B=0.
    # Rest frames u_A=(1,0,0,0), u_B=(2,1,0,0), u_C=(2,0,1,0)
    frames=[sp.Matrix(u) for u in [(1,0,0,0),(2,1,0,0),(2,0,1,0)]];g=sp.diag(-1,1,1,1)
    dr=[];scales=[];links=[];ps=[]
    for i,(v,p) in enumerate(DESIGN,1):
        q=sp.Matrix(v);P=sp.zeros(4)
        for x,(a,b) in zip(p,PAIRS):P[a,b]=x;P[b,a]=-x
        nn=(q.T*g*q)[0];aa=sum(x*x for x in p[3:])-sum(x*x for x in p[:3]);assert nn>0 and aa>0 and sum(p[j]*p[j+3] for j in range(3))==0
        admissible=[i+1 for i,u in enumerate(frames) if P*g*u==sp.zeros(4,1)];assert admissible
        dr.append(dict(pair=i,v=str(v),P=str(p),v_norm2=str(nn),P_area2=str(aa),rest_frames=';'.join(map(str,admissible))))
        scales.append(math.sqrt(float(nn*aa)));links.append(np.array(v,float)/math.sqrt(float(nn)));ps.append(np.array(p,float)/math.sqrt(float(aa)))
    write_csv(out/'design.csv',dr)
    T=np.zeros((4,6,6,60));b=np.array(basis,float).reshape(4,21,60)
    for k,(i,j) in enumerate(SYM):T[:,i,j,:]=T[:,j,i,:]=b[:,k,:]
    gram=np.einsum('abci,abcj->ij',T,T);ortho=np.linalg.inv(np.linalg.cholesky(gram).T)
    numeric=np.array(L,float)/np.repeat(scales,6)[:,None]@ortho
    sing=np.linalg.svd(numeric,compute_uv=False)
    exact=dict(constraints=rows,basis=[[str(x) for x in row] for row in basis.tolist()],matrix=[[str(x) for x in row] for row in L.tolist()],inverse=[[str(x) for x in row] for row in inv.tolist()],determinant=str(det),rank=60,condition_proper_areas_and_links=float(sing[0]/sing[-1]),sigma_min=float(sing[-1]),sigma_max=float(sing[0]))
    (out/'exact_system.json').write_text(json.dumps(exact,indent=2)+'\n')
    # normalized data -> full 4x6x6 tensor
    R=np.array(basis*inv,float)*np.repeat(scales,6)[None,:]
    def reconstruct(y):
        coeff=(R@np.array(y).ravel()).reshape(4,21);out=np.zeros((4,6,6))
        for k,(i,j) in enumerate(SYM):out[:,i,j]=out[:,j,i]=coeff[:,k]
        return out
    return reconstruct,links,ps,exact

def tetrad(x):
    r=x[1];th=x[2];f=1-2*MASS/r
    return np.diag([1/np.sqrt(f),np.sqrt(f),1/r,1/(r*np.sin(th))])

def metric(x):
    r=x[1];f=1-2*MASS/r
    return np.diag([-f,1/f,r*r,r*r*np.sin(x[2])**2])

def christoffel(x):
    r=x[1];th=x[2];f=1-2*MASS/r;fp=2*MASS/r**2;s=np.sin(th);c=np.cos(th)
    G=np.zeros((4,4,4))
    def put(a,b,c,v):G[a,b,c]=G[a,c,b]=v
    put(0,0,1,fp/(2*f));put(1,0,0,f*fp/2);put(1,1,1,-fp/(2*f));put(1,2,2,-r*f);put(1,3,3,-r*f*s*s)
    put(2,1,2,1/r);put(3,1,3,1/r);put(2,3,3,-s*c);put(3,2,3,c/s)
    return G

def exact_C(x):return np.diag([-2.,1.,1.,2.,-1.,-1.])*MASS/x[1]**3

def wedge_action(A):
    W=np.zeros((6,6))
    for j,(a,b) in enumerate(PAIRS):
        P=np.outer(A[:,a],E[b])+np.outer(E[a],A[:,b]);P=P-P.T
        W[:,j]=[P[i,k] for i,k in PAIRS]
    return W

def truth_derivative(x):
    # analytic static tetrad derivative and connection, no finite differences
    T=tetrad(x);Ti=np.linalg.inv(T);r=x[1];th=x[2];f=1-2*MASS/r;fp=2*MASS/r**2
    dT=np.zeros((4,4,4));dT[1]=np.diag([-fp/(2*f**1.5),fp/(2*np.sqrt(f)),-1/r**2,-1/(r*r*np.sin(th))]);dT[2,3,3]=-np.cos(th)/(r*np.sin(th)**2)
    C=exact_C(x);G=christoffel(x);der=[]
    for a in range(4):
        v=T[:,a];A=Ti@(np.einsum('b,bij->ij',v,dT)+np.einsum('ibj,b,jk->ik',G,v,T));W=wedge_action(A)
        der.append(-3*v[1]/r*C-W.T@C-C@W)
    return np.array(der)

def ode(rhs,y,rtol):
    sol=solve_ivp(rhs,[0,1],y,rtol=rtol,atol=rtol*.01,method='DOP853');assert sol.success
    return sol.y[:,-1]

def geodesic(v,d,rtol):
    T=tetrad(BASE)
    def rhs(_,y):
        x=y[:4];vel=y[4:8];Q=y[8:].reshape(4,4);G=christoffel(x);A=np.einsum('abc,b->ac',G,vel)
        return np.r_[vel,-A@vel,(-A@Q).ravel()]
    y=ode(rhs,np.r_[BASE,d*T@v,T.ravel()],rtol)
    return y[:4],y[8:].reshape(4,4)

def segment(x,y,rtol):
    edge=y-x
    def rhs(t,vec):return (-np.einsum('abc,b->ac',christoffel(x+t*edge),edge)@vec.reshape(4,4)).ravel()
    return ode(rhs,np.eye(4).ravel(),rtol).reshape(4,4)

def simple_plane(p):
    P=np.zeros((4,4))
    for val,(a,b) in zip(p,PAIRS):P[a,b]=val;P[b,a]=-val
    i,j=np.unravel_index(np.argmax(abs(P)),P.shape);u=P[:,j]/P[i,j];v=P[i,:].copy()
    u=u/np.sqrt(u@ETA@u);v=v-u*(u@ETA@v);v=v/np.sqrt(v@ETA@v)
    Q=np.outer(u,v)-np.outer(v,u)
    assert NORM(Q-P)<2e-14
    return u,v

def loop(x,T,h,u,v,rtol):
    corners=[x,x+h*T@u,x+h*T@(u+v),x+h*T@v,x]
    H=np.eye(4)
    for a,b in zip(corners,corners[1:]):H=segment(a,b,rtol)@H
    return np.linalg.solve(T,H@T)

def real_log(H):
    L=logm(H);assert np.max(abs(L.imag))<1e-9
    return L.real

def reading(x,T,h,u,v,rtol):
    a=loop(x,T,h,u,v,rtol);b=loop(x,T,-h,u,v,rtol)
    D=-ETA@(real_log(a)+real_log(b))/(2*h*h);D=(D-D.T)/2
    return np.array([D[i,j] for i,j in PAIRS]),max(NORM(a.T@ETA@a-ETA),NORM(b.T@ETA@b-ETA))

def pullback_C(x,T):
    A=np.linalg.solve(tetrad(x),T);W=np.zeros((6,6))
    for j,(i,k) in enumerate(PAIRS):
        P=np.outer(A[:,i],A[:,k]);P=P-P.T;W[:,j]=[P[a,b] for a,b in PAIRS]
    return W.T@exact_C(x)@W

def endomorphism(C,p):
    L=np.zeros((4,4))
    for x,(i,j) in zip(C@p,PAIRS):L[i,j]=x;L[j,i]=-x
    return ETA@L

def experiment(out,reconstruct,links,ps,rtol):
    D=truth_derivative(BASE);assert NORM(D)>0
    ytrue=[np.einsum('a,abc,c->b',v,D,p) for v,p in zip(links,ps)];assert NORM(reconstruct(ytrue)-D)/NORM(D)<1e-12
    # independently check differential and algebraic Bianchi for analytic truth
    def rval(a,i,j,k,l):
        if i==j or k==l:return 0.
        p,s=LOOK[i,j];q,t=LOOK[k,l];return s*t*D[a,p,q]
    bianchi=max(abs(rval(a,i,j,b,c)+rval(b,i,j,c,a)+rval(c,i,j,a,b)) for a,b,c in itertools.combinations(range(4),3) for i,j in PAIRS);assert bianchi<1e-15
    rows=[];prev={};uvecs=[simple_plane(p) for p in ps]
    for h in [.4,.2,.1,.05,.025,.0125]:
        d=h;y=[];yc=[];yn=[];lor=0.;frameerr=0.
        for v,p,(u,w) in zip(links,ps,uvecs):
            plus,Tp=geodesic(v,d,rtol);minus,Tm=geodesic(v,-d,rtol)
            frameerr=max(frameerr,NORM(Tp.T@metric(plus)@Tp-ETA),NORM(Tm.T@metric(minus)@Tm-ETA))
            rp,ep=reading(plus,Tp,h,u,w,rtol);rm,em=reading(minus,Tm,h,u,w,rtol);lor=max(lor,ep,em)
            y.append((rp-rm)/(2*d));yc.append((pullback_C(plus,Tp)-pullback_C(minus,Tm))@p/(2*d));yn.append((exact_C(plus)-exact_C(minus))@p/(2*d))
        for mode,vals in [('loops_and_links',y),('analytic_curvature_and_links',yc),('incorrect_static_frames',yn)]:
            err=NORM(reconstruct(vals)-D)/NORM(D);rows.append(dict(h=h,d=d,mode=mode,relative_error=err,previous_ratio=prev.get(mode,err)/err,max_lorentz_residual=lor,max_transported_frame_residual=frameerr));prev[mode]=err
    write_csv(out/'derivative_convergence.csv',rows)
    assert rows[-3]['relative_error']<3e-4
    (out/'analytic_derivative.json').write_text(json.dumps(dict(derivative=D.tolist(),norm=float(NORM(D)),bianchi_max_residual=bianchi),indent=2)+'\n')
    # Actual noncommutative loops at distinct events, both expressed at BASE.
    # geodesic frame at q implements the conjugation, not a comparison of local coordinates.
    x=BASE;T=tetrad(x);q,Q=geodesic(E[1],.5,rtol);p1=np.array([0,0,0,0,1,0.]);p2=np.array([0,.5,0,0,0,1.])/np.sqrt(.75)
    u1,v1=simple_plane(p1);u2,v2=simple_plane(p2)
    A=endomorphism(exact_C(x),p1);B=endomorphism(pullback_C(q,Q),p2);comm=A@B-B@A;assert NORM(comm)>0
    crows=[]
    for h in [.8,.4,.2,.1,.05,.025]:
        H=loop(x,T,h,u1,v1,rtol)@loop(x,T,-h,u1,v1,rtol);J=loop(q,Q,h,u2,v2,rtol)@loop(q,Q,-h,u2,v2,rtol)
        K=H@J@np.linalg.inv(H)@np.linalg.inv(J);estimate=real_log(K)/(4*h**4)
        crows.append(dict(h=h,separation=.5,relative_error=NORM(estimate-comm)/NORM(comm),order_difference_norm=NORM(H@J-J@H),commutator_signal=NORM(K-np.eye(4)),commutator_limit_norm=NORM(comm)))
    write_csv(out/'noncommuting_loops.csv',crows)
    # Connected graph from actual coordinate-segment transports. Two triangles share
    # root and edge: four vertices, five edges, two fundamental cycles.
    vertices=[x,x+.3*T@E[1],x+.3*T@E[2],x+.3*T@E[3]]
    TT=[tetrad(v) for v in vertices];edges=[(0,1),(0,2),(0,3),(1,2),(1,3)]
    L={(i,j):np.linalg.solve(TT[j],segment(vertices[i],vertices[j],rtol)@TT[i]) for i,j in edges}
    tree={0:np.eye(4),**{j:L[0,j] for j in [1,2,3]}};W={(i,j):np.linalg.solve(tree[j],L[i,j]@tree[i]) for i,j in edges}
    # Independent vertex Lorentz gauge transformations (analytic pure boosts).
    def boost(a,rapidity):
        G=np.eye(4);G[0,0]=G[a,a]=np.cosh(rapidity);G[0,a]=G[a,0]=np.sinh(rapidity);return G
    gauges=[np.eye(4),boost(1,.2),boost(2,-.3),boost(3,.4)]
    LG={(i,j):gauges[j]@L[i,j]@np.linalg.inv(gauges[i]) for i,j in edges};tG={0:np.eye(4),**{j:LG[0,j] for j in [1,2,3]}}
    WG={(i,j):np.linalg.solve(tG[j],LG[i,j]@tG[i]) for i,j in edges}
    residual=max(NORM(W[e]-WG[e]) for e in edges);assert residual<1e-12
    recon=max(NORM(tree[j]@W[i,j]@np.linalg.inv(tree[i])-L[i,j]) for i,j in edges);assert recon<1e-12
    graph=dict(vertices=4,edges=5,independent_fundamental_cycles=2,gauge_residual=residual,edge_reconstruction_residual=recon,commutator_norm=NORM(W[1,2]@W[1,3]-W[1,3]@W[1,2]))
    (out/'graph.json').write_text(json.dumps(graph,indent=2)+'\n')
    return dict(final_derivative_error=rows[-3]['relative_error'],final_analytic_link_error=rows[-2]['relative_error'],incorrect_static_error=rows[-1]['relative_error'],commutator_rows=crows,graph=graph)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--rtol',type=float,default=2e-12);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    rec,links,ps,exact=algebra(args.output);results=experiment(args.output,rec,links,ps,args.rtol)
    results.update(det=exact['determinant'],condition=exact['condition_proper_areas_and_links'],rtol=args.rtol,elapsed_seconds=time.perf_counter()-start,python=__import__('sys').version.split()[0],numpy=np.__version__,sympy=sp.__version__,scipy=__import__('scipy').__version__)
    (args.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
