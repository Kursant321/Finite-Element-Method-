import numpy as np
import matplotlib.pyplot as plt

# dziedzina funkcji
A_dom, B_dom = 0.0, 2.0

# k(x) i f(x) z treści zadania
def k_fun(x: float) -> float:
    if 0.0 <= x <= 1.0: return 1.0
    elif 1.0 < x <= 2.0: return 2.0 * x
    raise ValueError(f"k(x) is not defined outside [0,2]. Got x={x}")


def f_fun(x: float) -> float:
    return 100.0 * x * x

# funkcje bazowe i ich pochodne
def e(i: int, h: float, x: float) -> float:
    xi = i * h
    if xi - h <= x < xi: return (x - (xi - h)) / h
    elif xi <= x <= xi + h: return ((xi + h) - x) / h
    return 0.0

def eprime(i: int, h: float, x: float) -> float:
    xi = i * h
    if (xi - h) < x < xi: return 1.0 / h
    elif xi < x < (xi + h): return -1.0 / h
    return 0.0

# 2 punktowa kwadratura Gaussa
#
_GPTS = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)) # punkty Lagrnage'a
_GWTS = (1.0, 1.0)

def gauss2(func, a: float, b: float) -> float:
    # liczymy całke kwadraturą gaussa na przedziale [a, b], z uwzględnieniem "skalowania" przedziału [a, b] do [-1, 1]
    if b <= a: return 0.0
    J, mid = 0.5 * (b - a), 0.5 * (a + b)
    s = sum(w * func(J * t + mid) for t, w in zip(_GPTS, _GWTS))
    return J * s

def integrate_piecewise(func, a: float, b: float, cuts):
    # dzielimy całki na podcałki w punktach nieciagłości
    pts = sorted(list(set([a, b] + [c for c in cuts if a < c < b])))
    val = 0.0
    for p0, p1 in zip(pts[:-1], pts[1:]):
        val += gauss2(func, p0, p1)
    return val

# składniki macierzy
def B_ij(i: int, j: int, h: float) -> float:
    # B(e_j, e_i)
    xi, xj = i * h, j * h
    a, b = max(A_dom, max(xi - h, xj - h)), min(B_dom, min(xi + h, xj + h)) # całkukjemy tylko na części współnej funkcji
    if b <= a: return 0.0

    val = integrate_piecewise(lambda x: k_fun(x) * eprime(j, h, x) * eprime(i, h, x),
                               a, b, cuts=[1.0, xi, xj])
    # odejmujemy -e_j(0)e_i(0)
    if i == 0 and j == 0: val -= 1.0
    return val

def L_i(i: int, h: float, n: int) -> float:
    # L(e_i)
    xi = i * h
    a, b = max(A_dom, xi - h), min(B_dom, xi + h)
    if b <= a: return 0.0

    #Całka z f * e_i
    val_f = integrate_piecewise(lambda x: f_fun(x) * e(i, h, x), a, b, cuts=[xi])

    #Lifting: u_tilde = -20 * e_n (wpływa tylko na węzeł i = n-1)
    val_lift = 0.0
    if i == n - 1:
        # Całka z k * u_shift' * e_i' na ostatnim elemencie
        val_lift = integrate_piecewise(lambda x: k_fun(x) * (-20.0/h) * eprime(i, h, x),
                                       B_dom - h, B_dom, cuts=[1.0])

    #Warunek Robina: -20 * e_i(0)
    robin_term = -20.0 if i == 0 else 0.0

    return val_f - val_lift + robin_term

# układamy układy równań
def solve_mes(n_elements: int):
    h = (B_dom - A_dom) / n_elements
    n_unk = n_elements # w_0...w_{n-1}
    B_mat = np.zeros((n_unk, n_unk)) # macierz po lewej stronie
    L_vec = np.zeros(n_unk) # macierz po prawej stronie

    for i in range(n_unk):
        L_vec[i] = L_i(i, h, n_elements)
        for j in range(max(0, i-1), min(n_unk, i+2)): #bierzemy od i-1, do i+1, bo reszta elementów zawsze zero
            B_mat[i, j] = B_ij(i, j, h)

    W = np.linalg.solve(B_mat, L_vec)

    x_nodes = np.linspace(A_dom, B_dom, n_elements + 1)
    u_nodes = np.zeros(n_elements + 1)
    u_nodes[:n_unk] = W
    u_nodes[n_elements] = -20.0 #uwzględniamy lifting

    return x_nodes, u_nodes

if __name__ == "__main__":
    n = int(input("Podaj n: "))
    x, u = solve_mes(n)
    plt.plot(x, u, 'o-', label=f"MES , n={n}")
    plt.grid(True); plt.legend(); plt.show()