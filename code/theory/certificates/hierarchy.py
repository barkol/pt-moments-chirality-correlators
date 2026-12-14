"""Generic builder of homogeneous Positivstellensatz certificates with Z2^k symmetry blocking.

spec: nv; fams = {name: [Ghat_a (m x m, real symmetric)]}; gens = [(p (nv,), {fam: u (m,)})];
target: gamma*CS(x) - F(x) = sum of terms.
Terms: sos(mult, basis) | mat(mult, fam, basis) | mat2(mult, f1, f2, basis) | free(h, deg).
The semidefinite program is solved with MOSEK (Fusion API, licence required)."""
import itertools, time, sys
import numpy as np, scipy.sparse as sp
from collections import defaultdict

def mono_mul(*ms):
    return tuple(sorted(sum(ms, ())))
def pmul(P, Q):
    R = defaultdict(float)
    for m1, c1 in P.items():
        for m2, c2 in Q.items():
            R[mono_mul(m1, m2)] += c1 * c2
    return dict(R)
def ppow(P, k):
    R = {(): 1.}
    for _ in range(k): R = pmul(R, P)
    return R
def monos(nv, d):
    return list(itertools.combinations_with_replacement(range(nv), d))

class Problem:
    def __init__(self, nv, fams, gens):
        self.nv, self.fams, self.gens = nv, fams, gens
        self.rows = {}; self.blocks = []
        self.lin = {}
        for name, Gh in fams.items():
            m = Gh[0].shape[0]
            L = [[[] for _ in range(m)] for _ in range(m)]
            for a in range(nv):
                for i, j in np.argwhere(np.abs(Gh[a]) > 1e-15):
                    L[i][j].append((a, Gh[a][i, j]))
            self.lin[name] = L
    def row(self, m):
        r = self.rows.get(m)
        if r is None: r = self.rows[m] = len(self.rows)
        return r
    def chm(self, m):
        return tuple(int(np.prod([p[a] for a in m])) for p, u in self.gens)
    def chv(self, m, idx):  # idx: list of (fam, i)
        out = []
        for p, u in self.gens:
            c = np.prod([p[a] for a in m])
            for f, i in idx: c *= u[f][i]
            out.append(int(c))
        return tuple(out)

    def add_sos(self, mult, basis, name):
        groups = defaultdict(list)
        for m in basis: groups[self.chm(m)].append(m)
        for ch, bl in groups.items():
            ent = []
            for k, m1 in enumerate(bl):
                for l, m2 in enumerate(bl[k:], k):
                    for mm, c in mult.items():
                        ent.append((self.row(mono_mul(m1, m2, mm)), k, l, c))
            self.blocks.append(dict(name=name, kind='sos', mult=mult, labels=bl, ent=ent))

    def add_mat(self, mult, fam, basis, name):
        L = self.lin[fam]; msz = len(L)
        groups = defaultdict(list)
        for m in basis:
            for i in range(msz): groups[self.chv(m, [(fam, i)])].append((m, i))
        for ch, bl in groups.items():
            ent = []
            for k, (m1, i) in enumerate(bl):
                for l, (m2, j) in enumerate(bl[k:], k):
                    for a, g in L[i][j]:
                        for mm, c in mult.items():
                            ent.append((self.row(mono_mul((a,), m1, m2, mm)), k, l, g * c))
            self.blocks.append(dict(name=name, kind='mat', fam=fam, mult=mult, labels=bl, ent=ent))

    def add_mat2(self, mult, f1, f2, basis, name):
        La, Lb = self.lin[f1], self.lin[f2]; ma, mb = len(La), len(Lb)
        groups = defaultdict(list)
        for m in basis:
            for i in range(ma):
                for j in range(mb):
                    groups[self.chv(m, [(f1, i), (f2, j)])].append((m, i, j))
        for ch, bl in groups.items():
            ent = []
            for k, (m1, i1, j1) in enumerate(bl):
                for l, (m2, i2, j2) in enumerate(bl[k:], k):
                    A = La[i1][i2]; B = Lb[j1][j2]
                    if not A or not B: continue
                    for a, ga in A:
                        for b, gb in B:
                            for mm, c in mult.items():
                                ent.append((self.row(mono_mul((a, b), m1, m2, mm)), k, l, ga * gb * c))
            self.blocks.append(dict(name=name, kind='mat2', fams=(f1, f2), mult=mult, labels=bl, ent=ent))

    def add_free(self, h, deg, name):
        chh = self.chm(next(iter(h)))
        labels = [q for q in monos(self.nv, deg) if self.chm(q) == chh]
        ent = []
        for k, q in enumerate(labels):
            for mm, c in h.items():
                ent.append((self.row(mono_mul(q, mm)), k, 0, c))
        self.blocks.append(dict(name=name, kind='free', h=h, labels=labels, ent=ent))

    def matrices(self):
        """For every block a matrix A (nr x K*K) such that its contribution = A vec(Z) (Z symmetric, only k <= l)."""
        nr = len(self.rows)
        out = []
        for b in self.blocks:
            K = len(b['labels'])
            e = np.array(b['ent'], dtype=float).reshape(-1, 4)
            r, k, l, v = e[:, 0].astype(int), e[:, 1].astype(int), e[:, 2].astype(int), e[:, 3]
            if b['kind'] == 'free':
                A = sp.coo_matrix((v, (r, k)), shape=(nr, K)).tocsr()
            else:
                # Z_kl (k<l) appears twice in <.,Z>: coefficient 2 for the variable Z_kl (lower triangle)
                v = np.where(k == l, v, 2 * v)
                A = sp.coo_matrix((v, (r, l * K + k)), shape=(nr, K * K)).tocsr()   # index (l,k), l >= k
            A.sum_duplicates()
            out.append((A, K))
        return out

    def solve(self, CS, F, log=False, tol=None, threads=20, fixed_gamma=None):
        import mosek.fusion as mf
        for m in list(CS) + list(F): self.row(m)
        nr = len(self.rows)
        csv = np.zeros(nr); fv = np.zeros(nr)
        for m, c in CS.items(): csv[self.rows[m]] += c
        for m, c in F.items(): fv[self.rows[m]] += c
        self.csv, self.fv = csv, fv
        mats = self.matrices()
        sizes = [K for A, K in mats]
        print(f'rows {nr}, blocks {len(sizes)}, max block {max(sizes)}, total {sum(sizes)}, sum K^2 {sum(K*K for K in sizes)}', flush=True)
        M = mf.Model('sos')
        if log: M.setLogHandler(sys.stdout)
        M.setSolverParam('numThreads', threads)
        if tol:
            for p in ['intpntCoTolPfeas', 'intpntCoTolDfeas', 'intpntCoTolRelGap']: M.setSolverParam(p, tol)
        g = M.variable('g', 1, mf.Domain.unbounded())
        expr = mf.Expr.mul(mf.Matrix.dense(-csv.reshape(-1, 1)), g)
        Zs = []
        for (A, K), b in zip(mats, self.blocks):
            A = A.tocoo()
            if b['kind'] == 'free':
                Z = M.variable(K, mf.Domain.unbounded())
                Mat = mf.Matrix.sparse(nr, K, A.row.astype(np.int32), A.col.astype(np.int32), A.data)
                expr = mf.Expr.add(expr, mf.Expr.mul(Mat, Z)); Zs.append((Z, -K)); continue
            Z = M.variable(mf.Domain.inPSDCone(K))
            Mat = mf.Matrix.sparse(nr, K * K, A.row.astype(np.int32), A.col.astype(np.int32), A.data)
            expr = mf.Expr.add(expr, mf.Expr.mul(Mat, Z.reshape(K * K)))
            Zs.append((Z, K))
        con = M.constraint('eq', expr, mf.Domain.equalsTo(-fv))
        if fixed_gamma is not None:
            M.constraint(g, mf.Domain.equalsTo(fixed_gamma))
        M.objective(mf.ObjectiveSense.Minimize, g)
        t0 = time.time(); M.solve()
        self.status = (M.getProblemStatus(), M.getPrimalSolutionStatus())
        try:
            self.gamma = g.level()[0]
            self.Z = [np.array(Z.level()).reshape(K, K) if K > 0 else np.array(Z.level()) for Z, K in Zs]
            self.y = np.array(con.dual())
        except Exception as e:
            print('no solution', e); self.gamma = None
        self.time = time.time() - t0
        M.dispose()
        return self.gamma
