import sympy as S, numpy as np,itertools
pairs=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
lookup={p:(i,1) for i,p in enumerate(pairs)}|{p[::-1]:(i,-1) for i,p in enumerate(pairs)}
sym=[(i,j) for i in range(6) for j in range(i,6)];idx={p:i for i,p in enumerate(sym)}
def ind(a,i,j,k,l):
    if i==j or k==l:return None,0
    b,s=lookup[i,j];c,t=lookup[k,l];return 21*a+idx[tuple(sorted((b,c)))],s*t
rows=[]
for a in range(4):
    r=np.zeros(84,dtype=int)
    for i in range(3):r[21*a+idx[i,i+3]]=1
    rows.append(r)
for a,b,c in itertools.combinations(range(4),3):
    for i,j in pairs:
        r=np.zeros(84,dtype=int)
        for d,e,f in [(a,b,c),(b,c,a),(c,a,b)]:
            p,v=ind(d,i,j,e,f)
            r[p]+=v
        rows.append(r)
B=S.Matrix(np.array(rows));N=S.Matrix.hstack(*B.nullspace());print('B',B.rank(),N.shape)
for k in range(5):print(k, B[:,21*k:].rank(),84-21*k-B[:,21*k:].rank())
NN=np.array(N,dtype=float).reshape(4,21,60);bf=np.zeros((21,6,6),dtype=int)
for k,(i,j) in enumerate(sym):bf[k,i,j]=bf[k,j,i]=1
T=np.einsum('aik,ibc->abck',NN,bf)
E=np.eye(4,dtype=int);eta=np.array([-1,1,1,1]);
# small rational/integer v and P. All v spacelike or timelike, and P simple spacelike.
vs=[]
for v in itertools.product([-1,0,1],repeat=4):
    if not any(v) or next(i for i in v if i)!=1:continue
    if np.dot(eta,np.array(v)**2)>0:vs.append(np.array(v))
# planes from 3 rest frames, rational boosts 1/2, vector integer.
frames=[[E[1],E[2],E[3]],[2*E[1]+E[0],E[2],E[3]],[E[1],2*E[2]+E[0],E[3]]]
ps={}
for fr in frames:
    for q in itertools.product([-1,0,1],repeat=3):
        if not any(q) or next(i for i in q if i)!=1:continue
        a,b,c=q;P=a*np.outer(fr[1],fr[2])+b*np.outer(fr[2],fr[0])+c*np.outer(fr[0],fr[1]);P=P-P.T;p=tuple(P[i,j] for i,j in pairs)
        # canonical sign, gcd
        p=np.array(p);p=p//np.gcd.reduce(p);p=p*np.sign(next(i for i in p if i));ps[tuple(p)]=p
ps=list(ps.values());print('candidates',len(vs),len(ps))
# normalize input on ordinary Euclidean norm for design selection, derivative basis orthonormalization Frobenius
W=np.linalg.cholesky(np.einsum('abci,abcj->ij',T,T));T=np.einsum('abci,ij->abcj',T,np.linalg.inv(W.T))
choices=[(v,p) for v in vs for p in ps];arr=np.array([np.einsum('a,abck,c->bk',v/np.linalg.norm(v),T,p/np.linalg.norm(p)) for v,p in choices]);
# greedy choose best residual singular values via determinant regularized; use rank maximizing and product nonzero singular values. iterative orthogonal projection.
Q=np.empty((60,0));selected=[]
for k in range(12):
    proj=arr-arr@Q@Q.T if Q.shape[1] else arr
    sv=np.linalg.svd(proj,compute_uv=False);ranks=(sv>1e-8).sum(axis=1);score=(np.log(np.maximum(sv,1e-14))*(sv>1e-8)).sum(axis=1);order=np.lexsort((score,ranks));i=order[-1];selected.append(i);stack=arr[selected].reshape(-1,60);_,s,V=np.linalg.svd(stack,full_matrices=False);rank=sum(s>1e-8);Q=V[:rank].T;print(k+1,rank,choices[i],s[0]/s[rank-1]);
    if rank==60:break
print('exact rank',S.Matrix(np.vstack([np.einsum('a,abck,c->bk',v,np.einsum('aik,ibc->abck',NN,bf),p) for v,p in [choices[i] for i in selected]]).astype(int)).rank())
print('selected',[(choices[i][0].tolist(),choices[i][1].tolist()) for i in selected])
