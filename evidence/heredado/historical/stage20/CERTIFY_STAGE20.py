"""Fixed-design exact certificate. Requires Python, numpy, sympy. No data fitting."""
import itertools as it, math, json
import numpy as np
import sympy as s
from sympy.polys.matrices import DomainMatrix
P=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
L={z:(i,1) for i,z in enumerate(P)}|{z[::-1]:(i,-1) for i,z in enumerate(P)}
S=list(it.combinations_with_replacement(range(6),2)); I={z:i for i,z in enumerate(S)}
rows=[]
for a in range(4):
    r=[0]*84
    for i in range(3):r[21*a+I[i,i+3]]=1
    rows.append(r)
for a,b,c in it.combinations(range(4),3):
    for i,j in P:
        r=[0]*84
        for d,e,f in [(a,b,c),(b,c,a),(c,a,b)]:
            k,u=L[i,j];l,v=L[e,f];r[21*d+I[tuple(sorted((k,l)))]]+=u*v
        rows.append(r)
Q=s.Matrix(rows); B=s.Matrix.hstack(*Q.nullspace()); assert B.shape==(84,60) and Q*B==s.zeros(28,60)
assert all(x.q==1 for x in B); N=np.array(B,dtype=np.int64)
def ray(x,y,z=1):
    d=x*x+y*y+z*z
    return [d,2*x*z,2*y*z,z*z-x*x-y*y],[0,z*z-x*x+y*y,-2*x*y,-2*x*z],[0,-2*x*y,z*z+x*x-y*y,-2*y*z]
def obs(k,a,b,v):
    if all(isinstance(x,(int,np.integer)) for x in (*k,*a,*b,*v)):
        p=np.array([k[i]*a[j]-k[j]*a[i] for i,j in P]);q=np.array([k[i]*b[j]-k[j]*b[i] for i,j in P])
        def f(p,q):return np.array([p[i]*q[j]+(p[j]*q[i] if i!=j else 0) for i,j in S])
        pp,qq,pq=f(p,p),f(q,q),f(p,q)
        return s.Matrix(np.kron(np.array(v)[None,:],np.stack([pp+qq,pp-qq,2*pq]))@N)
    p=[k[i]*a[j]-k[j]*a[i] for i,j in P];q=[k[i]*b[j]-k[j]*b[i] for i,j in P]
    def f(p,q):return s.Matrix([[p[i]*q[j]+(p[j]*q[i] if i!=j else 0) for i,j in S]])
    pp,qq,pq=f(p,p),f(q,q),f(p,q)
    return (s.kronecker_product(s.Matrix([v]),(pp+qq).col_join(pp-qq).col_join(2*pq))*B).applyfunc(s.expand)
def rank(A,field=s.QQ):return DomainMatrix.from_Matrix(A).convert_to(field).rank()
def modular(A,p):
    a=np.array(A,dtype=np.int64).copy()%p;m,n=a.shape;r=0;ids=list(range(m));rr=[];cc=[];det=1
    for j in range(n):
        nz=np.flatnonzero(a[r:,j])
        if not len(nz):continue
        k=r+int(nz[0])
        if k!=r:a[[r,k]]=a[[k,r]];ids[r],ids[k]=ids[k],ids[r];det=-det
        x=int(a[r,j]);det=det*x%p;a[r]=a[r]*pow(x,-1,p)%p;a[r+1:]=(a[r+1:]-a[r+1:,j,None]*a[r])%p
        rr.append(ids[r]);cc.append(j);r+=1
        if r==m:break
    return r,rr,cc,det%p
# Coordinates are homogeneous rational stereographic triples; v is timelike future.
D=[(-1,-1,1),(1,1,2),(2,0,1),(0,0,1),(2,-2,3),(-2,1,3),(2,0,3),(-2,-2,1),(-1,2,2),(2,2,1),(1,-1,3),(-1,1,1),(2,2,3),(-1,0,3),(1,-2,2),(-2,0,3)]
E=[((-2,2,3),(2,-1,-1,-1)),((1,-2,3),(2,1,1,0)),((-1,0,1),(2,-1,0,-1)),((0,1,1),(2,-1,-1,1)),((2,-2,1),(2,-1,-1,0)),((2,0,1),(2,1,-1,1)),((1,0,3),(2,-1,0,-1))]
eta=s.diag(-1,1,1,1)
for d in D+[d for d,v in E]:
    k,a,b=map(s.Matrix,ray(*d));assert (k.T*eta*k)[0]==(a.T*eta*k)[0]==(b.T*eta*k)[0]==(a.T*eta*b)[0]==0 and (a.T*eta*a)[0]==(b.T*eta*b)[0]==k[0]**2
assert all(v[0]>0 and v[0]**2>sum(x*x for x in v[1:]) for d,v in E)
O=s.Matrix.vstack(*[obs(*ray(x,y),ray(x,y)[0]) for x,y in it.product(range(-5,6),repeat=2)])
r,rr,cc,_=modular(O,1000003);assert r==40
K=s.Matrix.hstack(*O[rr,:].nullspace());K=s.Matrix.hstack(*[c*s.ilcm(*[x.q for x in c]) for c in K.columnspace()]);assert K.shape==(60,20) and O*K==s.zeros(363,20)
assert rank(O[::3,:])==16 and rank(O[[i for i in range(363) if i%3],:])==24
A=s.Matrix.vstack(*[obs(*ray(*d),ray(*d)[0]) for d in D]);T=s.Matrix.vstack(*[obs(*ray(*d),v) for d,v in E]);H=A.col_join(T)
cert={}
for p in [1000003,1000033]:
    assert s.isprime(p);cert[str(p)]={}
    for name,M,expected in [('Q',Q,24),('B',B,60),('O',O,40),('K',K,20),('A',A,40),('TK',T*K,20),('H',H,60)]:
        r,rr,cc,_=modular(M,p);assert r==expected;d=modular(M[rr,cc],p)[3];assert d!=0;cert[str(p)][name]=[r,d]
print('modular OK',file=__import__('sys').stderr,flush=True)
# Ricci without trace and scalar gradient: contracted Bianchi.
def entry(a,b,c,d):
    r=s.zeros(1,21)
    if a!=b and c!=d:
        i,x=L[a,b];j,y=L[c,d];r[I[tuple(sorted((i,j)))]]=x*y
    return r
R=s.Matrix.vstack(*[sum((eta[k,k]*entry(k,i,k,j) for k in range(4)),s.zeros(1,21)) for i,j in it.combinations_with_replacement(range(4),2)])
sp=list(it.combinations_with_replacement(range(4),2));sc=sum((eta[i,i]*R[sp.index((i,i)),:] for i in range(4)),s.zeros(1,21));rs=s.Matrix.vstack(*[4*R[j,:]-(eta[i,k]*sc) for j,(i,k) in enumerate(sp)])
G=s.kronecker_product(s.eye(4),sc)*B;V=s.kronecker_product(s.eye(4),rs)*B
assert rank(V)==36 and rank(V*K)==20 and rank(G*K)==4
for a in range(4):assert G[a,:]==sum((eta[i,i]*V[10*i+sp.index(tuple(sorted((i,a)))),:] for i in range(4)),s.zeros(1,60))
print('Bianchi OK',file=__import__('sys').stderr,flush=True)
# Exact angular quadrature and geometric ranks.
axes=sorted(d for d in it.product((-1,0,1),repeat=3) if sum(x*x for x in d)==1);edges=sorted(d for d in it.product((-1,0,1),repeat=3) if sum(x*x for x in d)==2);corners=list(it.product((-1,1),repeat=3));dirs=axes+edges+corners;w=[s.Rational(1,21)]*6+[s.Rational(4,105)]*12+[s.Rational(9,280)]*8
for ex in it.product(range(8),repeat=3):
    if sum(ex)>7:continue
    val=sum(t*s.prod(d[i]**ex[i] for i in range(3))/s.Integer(sum(x*x for x in d))**s.Rational(sum(ex),2) for t,d in zip(w,dirs));want=0 if any(x%2 for x in ex) else s.prod(s.factorial2(x-1) for x in ex)/s.factorial2(sum(ex)+1);assert s.simplify(val-want)==0
def angular(d):
    d=s.Matrix(d);r=s.sqrt(d.dot(d));a=d.cross(s.Matrix([0,0,1]))
    if a==s.zeros(3,1):a=d.cross(s.Matrix([1,0,0]))
    b=d.cross(a);k=[r,*d];return obs(k,[0,*(r*a)],[0,*b],k)
blocks=[angular(d) for d in dirs];field=s.QQ.algebraic_field(s.sqrt(2),s.sqrt(3));ar=[]
for ids in [range(6),range(6,18),range(18),range(26)]:
    M=s.Matrix.vstack(*[blocks[i] for i in ids]);ar.append([rank(M,field),rank(M[::3,:],field),rank(M[[j for j in range(M.rows) if j%3],:],field)])
assert ar==[[18,6,12],[34,12,22],[39,15,24],[40,16,24]]
print('angular OK',file=__import__('sys').stderr,flush=True)
# Exact physical examples: FLRW and Jacobs, using analytic spin-connection action.
def jet(C,Ct,h):
    dd=[Ct];eye=s.eye(4)
    for i in range(1,4):
        X=s.zeros(4);X[0,i]=X[i,0]=h[i-1];W=s.zeros(6)
        for j,(a,b) in enumerate(P):
            U=X[:,a]*eye[:,b].T+eye[:,a]*X[:,b].T;U=U-U.T
            for k,(c,d) in enumerate(P):W[k,j]=U[c,d]
        dd.append(-W.T*C-C*W)
    t=s.Matrix([M[i,j] for M in dd for i,j in S]);assert Q*t==s.zeros(28,1);z=B.gauss_jordan_solve(t)[0];assert H.gauss_jordan_solve(H*z)[0]==z;return z
a,b=-s.Rational(2,9),s.Rational(4,9);C=s.diag(-a,-a,-a,b,b,b);zs=[];phys=[]
for h,ad in [(s.Rational(2,3),s.Rational(4,9)),(s.Rational(1,2),s.Rational(8,9))]:
    bd=2*h*(a-b);rt=2*(bd-ad);rk=rt-4*h*(b-a);z=jet(C,s.diag(-ad,-ad,-ad,bd,bd,bd),[h]*3);zs.append(z);assert rk==-s.Rational(40,9) and (rt-rk)/(4*(b-a))==h;phys.append([str(x) for x in (h,b-h*h,6*(ad+bd),rt,rk)])
assert O*(zs[0]-zs[1])==s.zeros(363,1) and zs[0]!=zs[1]
p=[s.Rational(1,2),s.Rational(1,3),s.Rational(1,6)];C=s.diag(*[x*(1-x) for x in p],p[1]*p[2],p[2]*p[0],p[0]*p[1]);jet(C,-2*C,p)
print(json.dumps({'modular_certificates':cert,'angular_ranks_total_trace_shear':ar,'FLRW_H_Ksp_dR_rt_rk':phys,'exact_physical_reconstructions':3,'status':'PASS'},indent=2))
