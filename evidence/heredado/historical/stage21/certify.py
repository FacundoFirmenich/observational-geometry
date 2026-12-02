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

def main():
    start=time.perf_counter();Q,meta=constraints();B=integer_kernel(Q);assert B.shape==(210,126) and Q*B==s.zeros(106,126)
    Qn=np.array(Q,dtype=np.int64);Bn=np.array(B,dtype=np.int64)
    # degree <= 12 on z=1; 13x13 integer grid, exact all-sky bound via polynomial interpolation
    O=np.array([obs((x,y,1))@Bn for x,y in it.product(range(-6,7),repeat=2)]);Oflat=O.reshape(-1,126)
    r,rr,cc,_=modrank(Oflat);tr=modrank(O[:,0])[0];sh=modrank(O[:,1:].reshape(-1,126))[0];print('global',r,tr,sh,flush=True)
    K=integer_kernel(s.Matrix(Oflat[rr]));assert K.shape==(126,126-r) and s.Matrix(Oflat)*K==s.zeros(len(Oflat),126-r)
    Kn=np.array(K,dtype=np.int64);print('K max',np.max(abs(Kn)),flush=True);assert int(np.max(abs(Kn)))<1000000
    assert not np.any(Oflat@Kn)
    # rational directions, normalized in Euclidean Frobenius of curvature components; design selection only
    V=[(x,y,z) for x,y in it.product(range(-3,4),repeat=2) for z in range(1,5) if math.gcd(x,y,z)==1]+[(1,0,0)]
    M=np.array([obs(c)@Bn for c in V]);G=gram(Bn);Z=np.linalg.inv(np.linalg.cholesky(G).T);Mn=M@Z/np.array([sum(x*x for x in c)**6 for c in V],float)[:,None,None]
    rng=np.random.default_rng(20261125);best=None
    for _ in range(200):
        ii=rng.choice(len(V),25,replace=False);sv=np.linalg.svd(Mn[ii].reshape(-1,126),compute_uv=False);rk=sum(sv>1e-9);score=(rk,float(sv[rk-1]));
        if best is None or score>best[0]:best=(score,ii)
    assert best[0][0]==r;D25=[V[i] for i in best[1]];A=M[best[1]].reshape(-1,126);print('min25',best[0],flush=True)
    # completing via second derivatives along timelike v with null optical projection.
    TV=[(2,x,y,z) for x,y,z in it.product(range(-1,2),repeat=3)]
    # smaller candidate pool for search, includes mixed boosts
    VP=[(c,v) for c in V for v in TV];F=np.array([(obs(c,v)@Bn)@Kn for c,v in VP]);print('extra global',modrank(F.reshape(-1,126-r))[0], 'trace',modrank(F[:,0])[0],'shear',modrank(F[:,1:].reshape(-1,126-r))[0],flush=True)
    Zk=np.linalg.inv(np.linalg.cholesky(gram(Bn@Kn)).T);Fn=F@Zk/np.array([sum(x*x for x in c)**4*(v[0]**2-sum(x*x for x in v[1:])) for c,v in VP],float)[:,None,None]
    best2=None
    for t in range(1800):
        ii=rng.choice(len(VP),math.ceil((126-r)/3),replace=False);sv=np.linalg.svd(Fn[ii].reshape(-1,126-r),compute_uv=False);rk=sum(sv>1e-9);score=(rk,float(sv[rk-1]));
        if best2 is None or score>best2[0]:best2=(score,ii)
        if rk==126-r and t>=100:break
    print('completion best',best2[0],flush=True)
    # If bound not attained, don't claim it. Find complete upper bound by adding weak directions.
    jj=list(best2[1]);extra_min=math.ceil((126-r)/3)
    while best2[0][0]<126-r:
        stack=Fn[jj].reshape(-1,126-r);_,sv,Vh=np.linalg.svd(stack,full_matrices=True);rk=sum(sv>1e-9);null=Vh[rk:].T;proj=Fn@null;sv2=np.linalg.svd(proj,compute_uv=False);rr2=(sv2>1e-9).sum(1);rr2[jj]=-1;mx=rr2.max();assert mx>0;ids=np.where(rr2==mx)[0];j=int(ids[np.argmax(sv2[ids,mx-1])]);jj.append(j);sv=np.linalg.svd(Fn[jj].reshape(-1,126-r),compute_uv=False);rk=sum(sv>1e-9);best2=((rk,float(sv[rk-1])),jj)
    extra=[VP[j] for j in jj];T=np.concatenate([obs(c,v)@Bn for c,v in extra]);H=np.concatenate([A,T]);assert modrank(H)[0]==126
    # complete algebraic certificates
    cert={}
    for p in primes:
        assert s.isprime(p);cert[str(p)]={name:minor(X,p,q) for name,X,q in [('Q',Qn,84),('B',Bn,126),('O',Oflat,r),('K',Kn,126-r),('A',A,r),('TK',T@Kn,126-r),('H',H,126),('trace',O[:,0],tr),('shear',O[:,1:].reshape(-1,126),sh)]}
    result={'dimension':126,'rank':r,'trace':tr,'shear':sh,'kernel':126-r,'directions':D25,'extra_pairs':extra,'min_extra_lower_bound':extra_min,'condition_selection_sigma_min':best[0][1],'extra_sigma_min':best2[0][1],'candidate_rays':len(V),'candidate_pairs':len(VP),'certificates':cert,'elapsed':time.perf_counter()-start}
    np.savez_compressed(ROOT/'matrices.npz',Q=Qn,B=Bn,O=Oflat,K=Kn,A=A,T=T)
    (ROOT/'certificate.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k!='certificates'},flush=True)
if __name__=='__main__':main()
