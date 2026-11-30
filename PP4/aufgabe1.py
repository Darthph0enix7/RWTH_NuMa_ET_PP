"""Programmierprojekt 4: Runge-Kutta-Verfahren.

Aufgabe 1: Explizite Runge-Kutta-Verfahren (Expliziter Euler, Heun, RK4),
           Butcher-Tableaus, Konvergenzordnung an der Testgleichung.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


# Butcher-Tableaus (Vorschlag 1: reine Funktionen)

_TABLEAUS = {
    "euler_explizit": (
        np.array([[0.0]]),
        np.array([1.0]),
        np.array([0.0]),
    ),
    "heun": (
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([0.5, 0.5]),
        np.array([0.0, 1.0]),
    ),
    "rk4": (
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        ),
        np.array([1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0]),
        np.array([0.0, 0.5, 0.5, 1.0]),
    ),
}


def tableau(name):
    """Gibt das Butcher-Tableau (A, b, c) für ein benanntes Verfahren zurück."""
    if name not in _TABLEAUS:
        raise ValueError(f"Unbekanntes Verfahren: {name!r}. Verfügbar: {list(_TABLEAUS)}")
    A, b, c = _TABLEAUS[name]
    return A.copy(), b.copy(), c.copy()


def ist_explizit(A):
    """Prüft, ob ein Butcher-Tableau explizit ist (a_in = 0 für n >= i)."""
    return bool(np.allclose(np.triu(A), 0.0))


def rk_schritt(f, J, A, b, c, t, y, h):
    """Führt einen Schritt eines expliziten Runge-Kutta-Verfahrens aus."""
    if not ist_explizit(A):
        raise ValueError("rk_schritt in aufgabe1 unterstützt nur explizite Tableaus.")

    y_arr = np.atleast_1d(np.asarray(y, dtype=float))
    s = len(b)
    d = y_arr.shape[0]
    k = np.zeros((s, d), dtype=y_arr.dtype)

    for i in range(s):
        # Explizite Stufenberechnung: Summe läuft nur über n < i
        y_stage = y_arr + h * np.dot(A[i, :i], k[:i])
        k[i] = np.atleast_1d(f(t + c[i] * h, y_stage))

    y_neu = y_arr + h * np.dot(b, k)
    return y_neu[0] if np.ndim(y) == 0 else y_neu


def loese(f, J, A, b, c, y0, T, N, schritt_fn=rk_schritt):
    """Löst y' = f(t, y), y(0) = y0 auf [0, T] mit N äquidistanten Schritten."""
    h = T / N
    ts = np.linspace(0.0, T, N + 1)

    y0_arr = np.atleast_1d(np.asarray(y0, dtype=float))
    d = y0_arr.shape[0]
    Y = np.empty((N + 1, d), dtype=y0_arr.dtype)
    Y[0] = y0_arr

    for j in range(N):
        Y[j + 1] = np.atleast_1d(schritt_fn(f, J, A, b, c, ts[j], Y[j], h))

    if np.ndim(y0) == 0:
        return ts, Y[:, 0]
    return ts, Y


def ordnung(hs, fehler, min_fehler=1e-13):
    """Misst die Konvergenzordnung q als Steigung im doppelt-logarithmischen Plot.

    Filtert Fehler unterhalb von min_fehler (Rundungsfehler-Plateau) heraus,
    sofern mindestens zwei Punkte verbleiben.
    """
    hs = np.asarray(hs, dtype=float)
    fehler = np.asarray(fehler, dtype=float)

    mask = fehler > min_fehler
    if np.sum(mask) >= 2:
        hs_fit = hs[mask]
        err_fit = fehler[mask]
    else:
        hs_fit = hs
        err_fit = np.maximum(fehler, 1e-16)

    q, _ = np.polyfit(np.log(hs_fit), np.log(err_fit), 1)
    return float(q)


def paarweise_ordnungen(hs, fehler):
    """Berechnet die lokalen Steigungen zwischen benachbarten Schrittweiten."""
    hs = np.asarray(hs, dtype=float)
    fehler = np.maximum(np.asarray(fehler, dtype=float), 1e-16)
    return np.diff(np.log(fehler)) / np.diff(np.log(hs))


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
        ("euler_explizit", "Expliziter Euler", 1, "o"),
        ("heun", "Heun", 2, "s"),
        ("rk4", "RK4", 4, "^"),
    ]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    print("Aufgabe 1: Testgleichung y' = -4y, y(0) = 1, T = 1")
    print("-" * 72)

    for key, label, p_theorie, marker in verfahren:
        A, b, c = tableau(key)
        fehler = []
        for N in Ns:
            _, Y = loese(f, J, A, b, c, y0, T, int(N))
            fehler.append(abs(Y[-1] - y_exakt))
        fehler = np.array(fehler)

        q_fit = ordnung(hs, fehler)
        q_lokal = paarweise_ordnungen(hs, fehler)

        print(f"{label:18s} | Theorie: p = {p_theorie} | Fit (ohne Rundungsplateau): q = {q_fit:.3f}")
        print(f"  h = 2^-k, lokale Steigungen (k -> k+1): " + ", ".join(f"{val:.2f}" for val in q_lokal))

        line = ax.loglog(hs, fehler, marker=marker, linewidth=1.8, label=f"{label} (q ≈ {q_fit:.2f})")
        color = line[0].get_color()
        # Referenzgerade h^p gestrichelt einzeichnen
        ref = fehler[3] * (hs / hs[3]) ** p_theorie
        ax.loglog(hs, ref, linestyle="--", color=color, alpha=0.45)

    ax.set_xlabel("Schrittweite $h$")
    ax.set_ylabel("Fehler $|y_N - y(1)|$")
    ax.set_title("Aufgabe 1: Fehler expliziter Runge-Kutta-Verfahren ($y' = -4y$)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    ax.invert_xaxis()

    out_path = Path(__file__).resolve().parent / "aufgabe1_konvergenz.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nPlot gespeichert unter: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
