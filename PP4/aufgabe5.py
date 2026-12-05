"""Programmierprojekt 4: Runge-Kutta-Verfahren.

Aufgabe 5: Laufzeit-Benchmark für Fall D (Prothero-Robinson-Gleichung,
           lambda = -10^4, y0 = 1, T = 10, tol = 10^-8, h <= 1).
           Bestimmt für jedes der sechs Verfahren die minimale Schrittzahl N
           (größte Schrittweite h = T/N <= 1), mit der die Toleranz eingehalten
           wird, misst die reine Rechenzeit ohne Plots und erstellt eine Top 3.
"""

from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np

from aufgabe2 import loese, tableau


def prothero_robinson_fall_d():
    """Definiert Fall D: y' = -10^4 (y - cos t) - sin t, y(0) = 1 auf [0, 10]."""
    lam = -1e4
    y0 = 1.0
    T = 10.0
    tol = 1e-8

    def f(t, y):
        return lam * (y - np.cos(t)) - np.sin(t)

    def J(t, y):
        return np.array([[lam]], dtype=float)

    def y_exakt(t):
        return np.cos(t)

    return f, J, y_exakt, y0, T, tol


def max_fehler_fuer_n(f, J, y_exakt, A, b, c, y0, T, N):
    """Berechnet max_i |y_i - y(t_i)| für N Schritte (gibt inf bei Instabilität zurück)."""
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            ts, Y = loese(f, J, A, b, c, y0, T, int(N))
        if not np.all(np.isfinite(Y)):
            return np.inf
        return float(np.max(np.abs(Y - y_exakt(ts))))
    except (RuntimeError, FloatingPointError, ValueError):
        return np.inf


def finde_optimales_n(f, J, y_exakt, A, b, c, y0, T, tol, n_max=500_000):
    """Sucht kleinstes N >= ceil(T) (also h <= 1) mit max_i |e_i| <= tol (auf 1 % genau)."""
    n_min = int(np.ceil(T))  # Erzwingt h = T / N <= 1
    n_hi = n_min
    err_hi = max_fehler_fuer_n(f, J, y_exakt, A, b, c, y0, T, n_hi)

    if err_hi <= tol:
        return n_hi, err_hi

    n_lo = n_hi
    while err_hi > tol:
        n_lo = n_hi
        n_hi *= 2
        if n_hi > n_max:
            raise RuntimeError(f"Toleranz {tol} bis N = {n_max} nicht erreicht.")
        err_hi = max_fehler_fuer_n(f, J, y_exakt, A, b, c, y0, T, n_hi)

    # Binäre Suche bis auf 1 % relative Genauigkeit in N
    links = n_lo + 1
    rechts = n_hi
    best_n = n_hi
    best_err = err_hi

    while rechts - links > max(1, int(0.01 * links)):
        mitte = (links + rechts) // 2
        err_m = max_fehler_fuer_n(f, J, y_exakt, A, b, c, y0, T, mitte)
        if err_m <= tol:
            best_n = mitte
            best_err = err_m
            rechts = mitte - 1
        else:
            links = mitte + 1

    return best_n, best_err


def messe_laufzeit(f, J, A, b, c, y0, T, N, wiederholungen=5):
    """Misst die reine Rechenzeit (ohne Plots) als Median mehrerer Durchläufe."""
    t0 = time.perf_counter()
    loese(f, J, A, b, c, y0, T, int(N))
    t_erster = time.perf_counter() - t0

    anzahl = 2 if t_erster > 0.5 else wiederholungen
    zeiten = []
    for _ in range(anzahl):
        t0 = time.perf_counter()
        loese(f, J, A, b, c, y0, T, int(N))
        zeiten.append(time.perf_counter() - t0)
    return float(np.median(zeiten))


def plot_benchmark(ergebnisse, fig_dir):
    """Erstellt nach Abschluss aller Zeitmessungen eine Übersichtsgrafik."""
    namen = [e["label"] for e in ergebnisse]
    zeiten_ms = [e["zeit_s"] * 1e3 for e in ergebnisse]
    schritte = [e["N"] for e in ergebnisse]
    farben = ["tab:green" if e["implizit"] else "tab:orange" for e in ergebnisse]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

    y_pos = np.arange(len(namen))
    ax1.barh(y_pos, zeiten_ms, color=farben)
    ax1.set_yticks(y_pos, namen)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlabel("Laufzeit [ms] (log-Skala)")
    ax1.set_title("Laufzeit bei optimaler Schrittweite")
    ax1.grid(True, which="both", axis="x", linestyle=":", alpha=0.6)

    ax2.barh(y_pos, schritte, color=farben)
    ax2.set_yticks(y_pos, namen)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlabel("Minimale Schrittzahl $N$ (log-Skala)")
    ax2.set_title("Erforderliche Schrittzahl für Fehler $\\leq 10^{-8}$")
    ax2.grid(True, which="both", axis="x", linestyle=":", alpha=0.6)

    fig.suptitle("Aufgabe 5: Benchmark Fall D (Prothero-Robinson, $\\lambda = -10^4$, $y_0 = 1$, $T = 10$)")
    out_path = fig_dir / "aufgabe5_benchmark.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nBenchmark-Plot (nach Zeitmessung erstellt) gespeichert unter: {out_path}")


def main():
    f, J, y_exakt, y0, T, tol = prothero_robinson_fall_d()

    verfahren = [
        ("euler_explizit", "Expliziter Euler", False),
        ("heun", "Heun", False),
        ("rk4", "RK4", False),
        ("euler_implizit", "Impliziter Euler", True),
        ("crank_nicolson", "Crank-Nicolson", True),
        ("gauss", "Gauß-Legendre (2-stufig)", True),
    ]

    print("Aufgabe 5: Benchmark Fall D (Prothero-Robinson, lam = -10^4, y0 = 1, T = 10, tol = 1e-8)")
    print("Laufzeitmessung läuft komplett ohne Plots ...\n")

    ergebnisse = []
    for key, label, implizit in verfahren:
        print(f"  Benchmark läuft für: {label} ...", flush=True)
        A, b, c = tableau(key)
        N_opt, err_opt = finde_optimales_n(f, J, y_exakt, A, b, c, y0, T, tol)
        h_opt = T / N_opt
        zeit_s = messe_laufzeit(f, J, A, b, c, y0, T, N_opt, wiederholungen=5)

        ergebnisse.append(
            {
                "key": key,
                "label": label,
                "implizit": implizit,
                "N": N_opt,
                "h": h_opt,
                "fehler": err_opt,
                "zeit_s": zeit_s,
            }
        )

    ergebnisse.sort(key=lambda eintrag: eintrag["zeit_s"])

    print(f"\n{'Platz':<6} {'Verfahren':<26} {'N':>8} {'h = T/N':>12} {'Max. Fehler':>13} {'Laufzeit [ms]':>15}")
    print("-" * 84)
    for platz, e in enumerate(ergebnisse, start=1):
        print(
            f"{platz:<6} {e['label']:<26} {e['N']:>8d} {e['h']:>12.3e} "
            f"{e['fehler']:>13.3e} {e['zeit_s'] * 1e3:>15.2f}"
        )

    print("\nTop 3 nach Laufzeit:")
    for platz, e in enumerate(ergebnisse[:3], start=1):
        print(f"  {platz}. {e['label']} (h = {e['h']:.3e}, N = {e['N']}, Laufzeit = {e['zeit_s'] * 1e3:.2f} ms)")

    fig_dir = Path(__file__).resolve().parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    plot_benchmark(ergebnisse, fig_dir)
    plt.show()


if __name__ == "__main__":
    main()