"""Exact second optical jet certificates. Python/NumPy/SymPy; no observations."""
import itertools as it, math, json, csv, time
from pathlib import Path
import numpy as np
import sympy as s
ROOT=Path(__file__).resolve().parent
P=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
L={z:(i,1) for i,z in enumerate(P)}|{z[::-1]:(i,-1) for i,z in enumerate(P)}
S=list(it.combinations_with_replacement(range(6),2)); I={z:i for i,z in enumerate(S)}
D=list(it.combinations_with_replacement(range(4),2)); DI={z:i for i,z in enumerate(D)}
eta=np.diag([-1,1,1,1]); primes=(1000003,1000033)

def constraints():
    rows=[]; meta=[]
    for a in D:
        r=[0]*210
        for i in range(3):r[21*DI[a]+I[i,i+3]]=1
        rows.append(r);meta.append(None)
    for a in range(4):
        for b,c,d in it.combinations(range(4),3):
            for i in range(6):
                r=[0]*210
                for e,f,g in [(b,c,d),(c,d,b),(d,b,c)]:
                    j,sign=L[f,g];r[21*DI[tuple(sorted((a,e)))]+I[tuple(sorted((i,j)))]]+=sign
                rows.append(r);meta.append((a,b,c,d,i))
    return s.Matrix(rows),meta

def integer_kernel(Q):
    A=Q.nullspace();return s.Matrix.hstack(*[v*s.ilcm(*[x.q for x in v]) for v in A])

def modrank(A,p=primes[0]):
    a=np.array(A,dtype=np.int64).copy()%p;m,n=a.shape;r=0;ids=list(range(m));rr=[];cc=[];det=1
    for j in range(n):
        nz=np.flatnonzero(a[r:,j])
        if not len(nz):continue
        k=r+int(nz[0]);
        if k!=r:a[[r,k]]=a[[k,r]];ids[r],ids[k]=ids[k],ids[r];det=-det
        x=int(a[r,j]);det=det*x%p;a[r]=a[r]*pow(x,-1,p)%p;a[r+1:]=(a[r+1:]-a[r+1:,j,None]*a[r])%p
        rr.append(ids[r]);cc.append(j);r+=1
        if r==m:break
    return r,rr,cc,int(det%p)

def ray(x,y,z=1):
    d=x*x+y*y+z*z;k=np.array([d,2*x*z,2*y*z,z*z-x*x-y*y],np.int64);a=np.array([0,z*z-x*x+y*y,-2*x*y,-2*x*z],np.int64);b=np.array([0,-2*x*y,z*z+x*x-y*y,-2*y*z],np.int64)
    assert k@eta@k==a@eta@k==b@eta@k==a@eta@b==0 and a@eta@a==b@eta@b==d*d
    return k,a,b

def raw(k,a,b,v):
    p=np.array([k[i]*a[j]-k[j]*a[i] for i,j in P]);q=np.array([k[i]*b[j]-k[j]*b[i] for i,j in P]);
    def form(p,q):return np.array([p[i]*q[j]+(p[j]*q[i] if i!=j else 0) for i,j in S])
    pp,qq,pq=form(p,p),form(q,q),form(p,q)
    w=np.array([v[i]*v[j]*(1 if i==j else 2) for i,j in D]);return np.kron(w[None,:],np.stack([pp+qq,pp-qq,2*pq]))

def obs(c,v=None):
    k,a,b=ray(*c);return raw(k,a,b,k if v is None else np.array(v,np.int64))

def gram(B):
    w=np.array([(1 if a==b else 2)*(1 if i==j else 2) for a,b in D for i,j in S]);return B.T@(w[:,None]*B)

def minor(A,p,r):
    q,rr,cc,_=modrank(A,p);assert q==r;d=modrank(A[np.ix_(rr,cc)],p)[3];assert d
    return {'rank':q,'minor_det':d,'rows':rr,'cols':cc}

D25=[[-3, 0, 4], [0, -2, 3], [3, -3, 2], [-1, 1, 1], [-3, -3, 1], [1, 0, 2], [-2, -3, 2], [1, 2, 2], [-1, 2, 4], [0, 1, 2], [1, -2, 2], [0, 0, 1], [3, -2, 1], [3, 2, 3], [-3, -3, 2], [-2, 1, 3], [0, -3, 1], [-2, -1, 4], [-1, -1, 4], [-3, 1, 1], [-1, 2, 2], [0, -1, 3], [-1, -1, 1], [3, 1, 4], [1, 3, 2]]
EXTRA=[[[2, -2, 3], [2, 0, -1, 1]], [[1, -2, 3], [2, -1, 1, 1]], [[-3, 2, 1], [2, -1, 1, 0]], [[-1, 0, 4], [2, 0, 1, -1]], [[2, 0, 1], [2, 1, 0, 1]], [[3, 0, 4], [2, -1, 1, -1]], [[1, 3, 4], [2, -1, 1, -1]], [[3, -1, 4], [2, -1, 0, -1]], [[2, 3, 4], [2, 1, 1, -1]], [[-1, 2, 3], [2, -1, 0, 0]], [[3, -3, 2], [2, 1, 0, -1]], [[-2, -3, 3], [2, -1, 0, 1]], [[-2, -1, 3], [2, -1, -1, -1]], [[2, -1, 3], [2, 1, 1, 1]], [[-2, 3, 4], [2, -1, 1, 0]], [[2, -3, 1], [2, 0, -1, 0]], [[-1, 1, 3], [2, 0, 0, 0]], [[2, -1, 4], [2, 1, -1, -1]], [[-1, -2, 2], [2, 1, -1, 0]], [[1, -2, 1], [2, -1, -1, 1]]]

def replay():
    Q,meta=constraints();B=integer_kernel(Q);assert B.shape==(210,126) and Q*B==s.zeros(106,126)
    N=np.array(B,dtype=np.int64);Qn=np.array(Q,dtype=np.int64)
    O=np.array([obs((x,y,1))@N for x,y in it.product(range(-6,7),repeat=2)]);L0=O.reshape(-1,126)
    r,rr,_,_=modrank(L0);assert r==67
    K=integer_kernel(s.Matrix(L0[rr]));assert K.shape==(126,59) and s.Matrix(L0)*K==s.zeros(507,59)
    Ki=np.array(K,dtype=np.int64)
    A=np.concatenate([obs(d)@N for d in D25]);T=np.concatenate([obs(d,v)@N for d,v in EXTRA]);H=np.concatenate((A,T))
    assert all(v[0]>0 and v[0]**2>sum(x*x for x in v[1:]) for _,v in EXTRA)
    # Check conservative bounds before further integer products.
    for X,Y in [(L0,Ki),(T,Ki)]:assert int(np.max(abs(X)))*int(np.max(abs(Y)))*X.shape[1]<2**63-1
    cert={}
    for p in primes:
        assert s.isprime(p)
        cert[str(p)]={n:minor(X,p,r) for n,X,r in [('Q',Qn,84),('B',N,126),('O',L0,67),('K',Ki,59),('A',A,67),('TK',T@Ki,59),('H',H,126),('trace',O[:,0],25),('shear',O[:,1:].reshape(-1,126),42)]}
    result={'dimension':126,'rank':67,'trace':25,'shear':42,'kernel':59,'directions':D25,'extra_pairs':EXTRA,'certificates':cert}
    if (ROOT/'certificate.json').exists():
        old=json.loads((ROOT/'certificate.json').read_text());assert old['certificates']==cert
    else:(ROOT/'certificate.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    replay();print('PASS: 18 modular minors, exact kernels, 25+20 frozen pairs')
