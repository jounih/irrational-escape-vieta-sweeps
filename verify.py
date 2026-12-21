"""Numerical and exact checks for the note 'Irrational escape and generic orbits'.

Run: python3 verify.py   (prints PASS/FAIL lines and the tables used in the text)
"""
from flint import fmpq as Fraction
import sympy as sp
from mpmath import mp, mpf, log, polyroots

mp.dps = 60
t = sp.symbols('t')
ok = True

def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name)

def chi(n, p):
    return t**n - p*t**(n-1) + 1

# 1. Characteristic polynomials: p = 2 factors as (t-1) q_d, p >= 3 irreducible Pisot.
for n in range(3, 11):
    d = n - 1
    q = t**d - sum(t**j for j in range(d))
    check(f'n={n}: chi_2 = (t-1) q_d', sp.expand(chi(n, 2) - (t-1)*q) == 0)
    check(f'n={n}: q_d irreducible', sp.Poly(q, t).is_irreducible)
    rts = polyroots([int(c) for c in sp.Poly(q, t).all_coeffs()], maxsteps=200, extraprec=200)
    big = [z for z in rts if abs(z) > 1]
    check(f'n={n}: q_d has one root outside the unit disc, in (1,2)',
          len(big) == 1 and abs(big[0].imag) < mpf(10)**-40 and 1 < big[0].real < 2
          and all(abs(z) < 1 for z in rts if z is not big[0]))
    for p in (3, 4, 5, 7):
        c = chi(n, p)
        check(f'n={n}, p={p}: chi_p irreducible', sp.Poly(c, t).is_irreducible)
        rts = polyroots([int(a) for a in sp.Poly(c, t).all_coeffs()], maxsteps=200, extraprec=200)
        big = [z for z in rts if abs(z) > 1]
        check(f'n={n}, p={p}: one root outside the unit disc, in (p-1,p)',
              len(big) == 1 and p-1 < big[0].real < p
              and all(abs(z) < 1 for z in rts if z is not big[0]))

def dominant_root(n, p):
    rts = polyroots([1, -p] + [0]*(n-2) + [1], maxsteps=200, extraprec=200)
    return max(rts, key=lambda z: z.real).real

def orbit(start, p, steps):
    u = [Fraction(x) for x in start]
    n = len(u)
    for j in range(steps):
        u.append(sum(u[j+k]**p for k in range(1, n)) / u[j])
    return u

def biglog(x):
    # log of a positive Fraction with huge numerator/denominator
    return mp.log(mp.mpf(int(x.numerator))) - mp.log(mp.mpf(int(x.denominator)))

# 2. Growth, ordering, forcing bounds, limit, and the left-eigenvector formula for the limit.
def growth_test(start, p, steps, label):
    n = len(start); d = n - 1
    lam = dominant_root(n, p)
    u = orbit(start, p, steps)
    L = [biglog(x) for x in u]
    check(f'{label}: sequence nondecreasing, strictly from index n', all(u[j+1] >= u[j] for j in range(len(u)-1))
          and all(u[j+1] > u[j] for j in range(d, len(u)-1)))
    # forcing computed from exact ratios (subtracting the huge logs would lose it to rounding)
    def frac_to_mp(x):
        return mp.mpf(int(x.numerator)) / mp.mpf(int(x.denominator))
    phi = [mp.log1p(frac_to_mp(sum((u[j+k] / u[j+d])**p for k in range(1, d)))) for j in range(steps)]
    resid = max(abs(L[j+n] + L[j] - p*L[j+d] - phi[j]) / (1 + abs(L[j+n])) for j in range(steps))
    check(f'{label}: log recurrence L_(j+n) + L_j = p L_(j+d) + phi_j', resid < mpf(10)**-45)
    check(f'{label}: forcing in (0, log d]', all(0 < f <= log(d) + mpf(10)**-40 for f in phi))
    # predicted limit ell = F(v0 + sum phi_i lam^{-i-1} e_N) / (lam^d - d/lam)
    F0 = L[d] - sum(lam**(-(m+1)) * L[m] for m in range(d))
    ell_pred = (F0 + sum(phi[i] * lam**(-(i+1)) for i in range(steps))) / (lam**d - d/lam)
    ell_num = L[-1] / lam**(len(L)-1)
    check(f'{label}: L_j/lam^j converges to the predicted positive limit',
          ell_pred > 0 and abs(ell_num - ell_pred) < 50 * lam**(-(len(L)-1)) * (1 + abs(L[d])))
    return u, L, lam, ell_pred

u3, L3, r3, ell3 = growth_test([1, 1, 1], 2, 22, 'n=3,p=2,(1,1,1)')
u4, L4, r4, ell4 = growth_test([1, 1, 1, 1], 2, 22, 'n=4,p=2,(1,1,1,1)')
growth_test([Fraction(1, 7), Fraction(1, 3), 2, 5, 5], 2, 20, 'n=5,p=2, unscaled ordered start')
growth_test([1, 1, 1], 3, 14, 'n=3,p=3,(1,1,1)')
growth_test([1, 2, 2, 9], 4, 10, 'n=4,p=4,(1,2,2,9)')

# 3. p = 2: the level is preserved; p >= 3: H is not preserved.
def H(x, p=2):
    num = sum(c**2 for c in x); den = 1
    for c in x: den *= c
    return num / den
for n, st in ((3, [1, 1, 1]), (4, [1, 2, 3, 7]), (5, [1, 1, 2, 2, 5])):
    u = orbit(st, 2, 8)
    check(f'n={n}, p=2: H constant along the orbit', len({H(u[j:j+n]) for j in range(8)}) == 1)

# 4. Periodic loci for p = 2: two zero coordinates => every move negates.
for n in (4, 5):
    xs = sp.symbols(f'x1:{n+1}'); h = sp.symbols('h')
    for a in range(n):
        for b in range(a+1, n):
            sub = {xs[a]: 0, xs[b]: 0}
            good = True
            for i in range(n):
                prod = sp.Mul(*[xs[j] for j in range(n) if j != i])
                new = (h*prod - xs[i]).subs(sub)
                good = good and sp.simplify(new + xs[i].subs(sub)) == 0
            if not good:
                check(f'n={n}: negation on x{a+1}=x{b+1}=0', False)
    check(f'n={n}: on every locus x_a=x_b=0 each move is x_i -> -x_i', True)

# 5. Lemma 'sorted' (p = 2): every positive start becomes strictly increasing.
import random
random.seed(20261215)
def lse2(ls):
    m = max(ls)
    return m + mp.log(sum(mp.exp(2*(a - m)) for a in ls)) + m
worst = 0; allsorted = True
for n in (3, 4, 5, 6):
    d = n - 1
    for trial in range(300):
        Ls = [mp.mpf(random.uniform(-40, 40)) for _ in range(n)]
        j = 0; found = None
        while j < 400:
            w = Ls[j:j+n]
            if all(w[i] < w[i+1] for i in range(d)):
                found = j; break
            Ls.append(lse2(Ls[j+1:j+n]) - Ls[j]); j += 1
        allsorted = allsorted and found is not None
        worst = max(worst, found or 0)
check(f'p=2: 1200 random unordered positive starts become strictly increasing (latest at step {worst})', allsorted)

# 6. Growth lemma for general complex P and h (Lemma 'growth').
import itertools, cmath
def growth_case(n, h, P, B, steps=40):
    """P: dict frozenset(indices) -> coeff (multi-affine, |S| < n). Returns list of violated items."""
    d = n - 1
    r = mp.findroot(lambda t: t**d - sum(t**k for k in range(d)), 1.9)
    C = abs(mp.log(abs(h))) + 1
    sigma = r**(1 - d) / (r - 1)
    beta = B - C * sigma
    def dP(i, x):
        return sum(c * mp.fprod(x[k] for k in S if k != i) for S, c in P.items() if i in S)
    x = [mp.exp(B * r**j) for j in range(d)] + [mp.mpf(0)]
    s = h * mp.fprod(x[:d]) - dP(d, x)
    pi = sum(t**2 for t in x[:d]) + sum(c * mp.fprod(x[k] for k in S) for S, c in P.items() if d not in S)
    sq = mp.sqrt(s * s - 4 * pi)
    x[d] = max((s + sq) / 2, (s - sq) / 2, key=abs)
    L = [mp.log(abs(t)) for t in x]
    bad = set()
    def test(j):
        e = L[j] - sum(L[j - k] for k in range(1, d + 1))
        if abs(e) > C: bad.add('a')
        if abs(L[j] / r**j - B) > C * sigma: bad.add('b')
        if not (L[j] > L[j - 1] and L[j] >= beta): bad.add('c')
    test(d)
    for j in range(n, n + steps):
        i = j % n
        x[i] = h * mp.fprod(x[k] for k in range(n) if k != i) - dP(i, x) - x[i]
        L.append(mp.log(abs(x[i])))
        test(j)
    return bad
def minimal_B(n, h, P):
    d = n - 1
    r = mp.findroot(lambda t: t**d - sum(t**k for k in range(d)), 1.9)
    C = abs(mp.log(abs(h))) + 1
    sigma = r**(1 - d) / (r - 1)
    S = sum(abs(c) for c in P.values())
    return max((r + 1) / (r - 1) * C * sigma + 1,
               C * sigma + mp.log(max(2, 4 * (S + d) / min(abs(h), abs(h)**2))))
mp.dps = 80
random.seed(7)
hs = [mp.mpf('1e-20'), mp.mpf('1e-3'), mp.mpf(1), mp.mpf('1e20'), mp.mpc(1, 3) * mp.mpf('1e-10'), mp.mpf(-5), mp.mpc(0, 1)]
ncase = 0; nbad = 0
for n in (3, 4, 5, 6):
    subsets = [frozenset(c) for k in range(n) for c in itertools.combinations(range(n), k)]
    for h in hs:
        for trial in range(6):
            P = {}
            for S in subsets:
                if len(S) == n - 1 or random.random() < 0.6:
                    mag = mp.mpf(10) ** random.uniform(-5, 40 if trial % 2 else 3)
                    P[S] = mag * mp.expjpi(random.uniform(0, 2))
            B = minimal_B(n, h, P) + mp.mpf('1e-30')
            ncase += 1
            if growth_case(n, h, P, B): nbad += 1
check(f'growth lemma (a)-(c) at the minimal allowed B: {ncase} random complex (P,h), n=3..6, 40 steps ({nbad} violations)', nbad == 0)
P30 = {frozenset(c): mp.mpf('1e30') for k in range(3) for c in itertools.combinations(range(3), k)}
Bmin = minimal_B(3, mp.mpf(1), P30)
check(f'remark: n=3, h=1, seven coefficients 1e30: (ii) needs B >= {mp.nstr(Bmin, 6)}', abs(Bmin - mp.mpf('73.41')) < 0.01)
check('remark: (a) fails at B=60', 'a' in growth_case(3, mp.mpf(1), P30, mp.mpf(60)))
check('remark: (a)-(c) hold at the minimal B', not growth_case(3, mp.mpf(1), P30, Bmin))
mp.dps = 60

# 7. Bounded complex orbits near the origin (n = 3, P = 0, h = 1); floating point, indicative only.
random.seed(11)
worst_ratio = 0.0
for trial in range(20):
    a = 1e-3 * cmath.exp(2j * cmath.pi * random.random())
    b = 1e-3 * cmath.exp(2j * cmath.pi * random.random())
    disc = cmath.sqrt((a * b)**2 - 4 * (a * a + b * b))
    x = [a, b, (a * b + disc) / 2]
    size0 = max(abs(t) for t in x); big = size0
    for sweep in range(20000):
        x[0] = x[1] * x[2] - x[0]; x[1] = x[0] * x[2] - x[1]; x[2] = x[0] * x[1] - x[2]
        big = max(big, abs(x[0]), abs(x[1]), abs(x[2]))
    worst_ratio = max(worst_ratio, big / size0)
check(f'n=3, P=0, h=1: 20 complex starts of size 1e-3 stay within a factor {worst_ratio:.3f} of their initial size for 20000 sweeps (floating point)', worst_ratio < 5)

print()
print('Table 1 (n=3, start 1,1,1): j, u_j (or digits), L_j / r^j with r =', mp.nstr(r3, 12))
for j in range(3, 14):
    s = str(u3[j].numerator) if u3[j].denominator == 1 else str(u3[j])
    s = s if len(s) <= 22 else f'({len(s)} digits)'
    print(j, s, mp.nstr(L3[j] / r3**j, 8))
print('limit', mp.nstr(ell3, 10))
print('Table 2 (n=4, start 1,1,1,1): r =', mp.nstr(r4, 12))
for j in range(4, 14):
    s = str(u4[j].numerator) if u4[j].denominator == 1 else str(u4[j])
    s = s if len(s) <= 22 else f'({len(s)} digits)'
    print(j, s, mp.nstr(L4[j] / r4**j, 8))
print('limit', mp.nstr(ell4, 10))
print()
print('ALL PASS' if ok else 'SOME CHECKS FAILED')

if not ok:
    raise SystemExit(1)
