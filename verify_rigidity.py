"""Independent finite-field Jacobian witnesses. Small, bounded exact checks."""
from sympy import Matrix, symbols, rem, eye
q = 1000003
x = symbols("x")
def check():
    count = 0
    for n in range(3, 10):
        for p in (2,3,5):
            D = n-1 if p==2 else n
            poly = x**n-p*x**(n-1)+1
            if p==2:
                poly = (x**D - sum(x**j for j in range(D)))
            for m in (1,2,7,100):
                # Binary powering modulo the characteristic polynomial over F_q.
                def power(k):
                    y,z=1,x
                    while k:
                        if k & 1: y=rem(y*z,poly,x,modulus=q)
                        z=rem(z*z,poly,x,modulus=q)
                        k//=2
                    return y
                cols=[power(i*m*(n if p==2 else 1)) for i in range(D)]
                assert Matrix([[int(z.expand().coeff(x,j)) if z!=1 else int(j==0)
                                for z in cols] for j in range(D)]).det()%q
                count+=1
    print(count, "full rank power bases")
    # Pure level h = sum(x_i^2)/product(x_i), derivative with h fixed.
    # Seed tangent rows with the level normal, then D measurement rows.
    count=0
    from math import prod
    for n in range(3,9):
        for mixed in (0,1):
            for stride in (1,2,7,100):
                start=list(range(2,n+2))
                h=(sum(a*a for a in start)+mixed*start[0]*start[1])*pow(prod(start),-1,q)%q
                def grad(i):
                    return (2*u[i]+mixed*(u[1-i] if i<2 else 0)-h*prod(u[:i]+u[i+1:]))%q
                u=start.copy()
                rows=[[grad(i) for i in range(n)]]
                J=eye(n)
                for k in range(n-1):
                    rows.append(list((2*u[0]*J[0,:]+3*J[1,:]+J[-1,:])%q))
                    for _ in range(stride):
                        for i in range(n):
                            g=grad(i)
                            v=-J[i,:]
                            for j in range(n):
                                if j!=i:
                                    v+=(h*prod(u[t] for t in range(n) if t!=i and t!=j)
                                        -mixed*int(i+j==1))*J[j,:]
                            J[i,:]=v%q
                            u[i]=(u[i]-g)%q
                    assert (sum(a*a for a in u)+mixed*u[0]*u[1]-h*prod(u))%q==0
                assert Matrix(rows).det()%q,(n,mixed,stride)
                count+=1
    print(count, "full rank delay Jacobians with f=x1^2+3*x2+xn")
    t=x
    assert rem(3+8*t-t*(-1-3*t),t*t+3*t+1,t)==0
    assert rem((-1-3*t)**2-7*(-1-3*t)+1,t*t+3*t+1,t)==0
    print("Invariant lines and multiplier polynomial checked")
if __name__=="__main__":
    check()
