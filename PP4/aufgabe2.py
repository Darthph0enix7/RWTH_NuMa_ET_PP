"""Programmierprojekt 4: Runge-Kutta-Verfahren.

Aufgabe 2: Implizite Runge-Kutta-Verfahren (Impliziter Euler, Crank-Nicolson,
           2-stufiges Gauß-Legendre-Verfahren), Newton-Löser für Stufengleichungen,
           Vergleich aller sechs Verfahren an der Testgleichung.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from aufgabe1 import (
    ist_explizit,
    loese as _loese_basis,
    ordnung,
    paarweise_ordnungen,
    rk_schritt as rk_schritt_explizit,
    tableau as tableau_explizit,
)


_SQRT3_6 = np.sqrt(3.0) / 6.0

_IMPLIZITE_TABLEAUS = {
    "euler_implizit": (
        np.array([[1.0]]),
        np.array([1.0]),
        np.array([1.0]),
    ),
    "crank_nicolson": (
        np.array([[0.0, 0.0], [0.5, 0.5]]),
        np.array([0.5, 0.5]),
        np.array([0.0, 1.0]),
    ),
    "gauss": (
        np.array(
            [
                [0.25, 0.25 - _SQRT3_6],
                [0.25 + _SQRT3_6, 0.25],
            ]
        ),
        np.array([0.5, 0.5]),
        np.array([0.5 - _SQRT3_6, 0.5 + _SQRT3_6]),
    ),
}


def tableau(name):
    """Gibt das Butcher-Tableau (A, b, c) für alle sechs Verfahren zurück."""
    if name in _IMPLIZITE_TABLEAUS:
        A, b, c = _IMPLIZITE_TABLEAUS[name]
        return A.copy(), b.copy(), c.copy()
    return tableau_explizit(name)


def _numerische_jacobi(f, t, y, eps=1e-8):
    """Finite-Differenzen-Approximation der Jacobi-Matrix J_f(t, y) als Fallback."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    d = y.shape[0]
    f0 = np.atleast_1d(f(t, y))
    J_mat = np.empty((d, d), dtype=float)
    for j in range(d):
        y_pert = y.copy()
        step = eps * max(1.0, abs(y[j]))
        y_pert[j] += step
        J_mat[:, j] = (np.atleast_1d(f(t, y_pert)) - f0) / step
    return J_mat


def _loese_stufen_newton(f, J, A, c, t, y_arr, h, tol=1e-12, max_iter=50):
    """Löst das nichtlineare Stufengleichungssystem G(k) = 0 mittels Newton-Verfahren.

    G_i(k) = k_i - f(t + c_i * h, y + h * sum_n a_in * k_n) = 0.
    Startwert: k_i^(0) = f(t, y).
    """
    s = len(c)
    d = y_arr.shape[0]
    I_d = np.eye(d, dtype=float)

    # Startwert: k_i = f(t, y)
    k0 = np.atleast_1d(f(t, y_arr)).astype(float)
    k = np.tile(k0, (s, 1))

    for _ in range(max_iter):
        G = np.empty((s, d), dtype=float)
        DG = np.zeros((s * d, s * d), dtype=float)

        for i in range(s):
            t_i = t + c[i] * h
            y_i = y_arr + h * np.dot(A[i], k)
            G[i] = k[i] - np.atleast_1d(f(t_i, y_i))

            J_i = np.atleast_2d(J(t_i, y_i)) if J is not None else _numerische_jacobi(f, t_i, y_i)
            row_slice = slice(i * d, (i + 1) * d)
            for n in range(s):
                col_slice = slice(n * d, (n + 1) * d)
                block = -h * A[i, n] * J_i
                if i == n:
                    block = I_d + block
                DG[row_slice, col_slice] = block

        res_norm = np.linalg.norm(G.ravel(), ord=np.inf)
        if res_norm < tol:
            return k

        delta = np.linalg.solve(DG, -G.ravel())
        k = k + delta.reshape((s, d))

        if not np.all(np.isfinite(k)):
            raise RuntimeError("Newton-Verfahren in rk_schritt divergiert (NaN/Inf).")

        if np.linalg.norm(delta, ord=np.inf) < tol:
            # Abschließende Residuumsprüfung
            for i in range(s):
                t_i = t + c[i] * h
                y_i = y_arr + h * np.dot(A[i], k)
                G[i] = k[i] - np.atleast_1d(f(t_i, y_i))
            if np.linalg.norm(G.ravel(), ord=np.inf) < max(tol, 1e-10):
                return k

    raise RuntimeError(
        f"Newton-Verfahren in rk_schritt nach {max_iter} Iterationen nicht konvergiert "
        f"(Schrittweite h={h} möglicherweise zu groß)."
    )


def rk_schritt(f, J, A, b, c, t, y, h, tol=1e-12, max_iter=50):
    """Führt einen Schritt eines expliziten oder impliziten Runge-Kutta-Verfahrens aus."""
    if ist_explizit(A):
        return rk_schritt_explizit(f, J, A, b, c, t, y, h)

    y_arr = np.atleast_1d(np.asarray(y, dtype=float))
    k = _loese_stufen_newton(f, J, A, c, t, y_arr, h, tol=tol, max_iter=max_iter)
    y_neu = y_arr + h * np.dot(b, k)
    return y_neu[0] if np.ndim(y) == 0 else y_neu


def loese(f, J, A, b, c, y0, T, N):
    """Löst y' = f(t, y), y(0) = y0 auf [0, T] mit N äquidistanten Schritten."""
    return _loese_basis(f, J, A, b, c, y0, T, N, schritt_fn=rk_schritt)


def main():
    # Testgleichung (Bsp. 4.11): y' = lambda * y, y(0) = 1, lambda = -4, T = 1
    lam = -4.0
    T = 1.0
    y0 = 1.0
    y_exakt = np.exp(lam * T)

    def f(t, y):
        return lam * y

    def J(t, y):
        return np.array([[lam]])

    ks = np.arange(1, 11)
    Ns = 2**ks
    hs = T / Ns

    verfahren = [
        ("euler_explizit", "Expliziter Euler", 1, "o", "-"),
        ("heun", "Heun", 2, "s", "-"),
        ("rk4", "RK4", 4, "^", "-"),
        ("euler_implizit", "Impliziter Euler", 1, "o", "--"),
        ("crank_nicolson", "Crank-Nicolson", 2, "s", "--"),
        ("gauss", "Gauß-Legendre (2-stufig)", 4, "^", "--"),
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    print("Aufgabe 2: Testgleichung y' = -4y, y(0) = 1, T = 1 (alle 6 Verfahren)")
    print("-" * 76)

    for key, label, p_theorie, marker, ls in verfahren:
        A, b, c = tableau(key)
        fehler = []
        for N in Ns:
            _, Y = loese(f, J, A, b, c, y0, T, int(N))
            fehler.append(abs(Y[-1] - y_exakt))
        fehler = np.array(fehler)

        q_fit = ordnung(hs, fehler)
        q_lokal = paarweise_ordnungen(hs, fehler)

        print(f"{label:25s} | Theorie: p = {p_theorie} | Fit: q = {q_fit:.3f}")
        print(f"  lokale Steigungen (k -> k+1): " + ", ".join(f"{val:.2f}" for val in q_lokal))

        ax.loglog(
            hs,
            fehler,
            marker=marker,
            linestyle=ls,
            linewidth=1.8,
            label=f"{label} (p={p_theorie}, q≈{q_fit:.2f})",
        )

    ax.set_xlabel("Schrittweite $h$")
    ax.set_ylabel("Fehler $|y_N - y(1)|$")
    ax.set_title("Aufgabe 2: Explizite vs. implizite Runge-Kutta-Verfahren ($y' = -4y$)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    ax.invert_xaxis()

    out_path = Path(__file__).resolve().parent / "aufgabe2_konvergenz.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nPlot gespeichert unter: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
