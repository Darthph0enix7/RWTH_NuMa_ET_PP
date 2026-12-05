"""Programmierprojekt 4: Runge-Kutta-Verfahren.

Aufgabe 3: Stabilitätsfunktion R(z), gemessene Stabilitätsgebiete aller sechs
           Verfahren auf [-5, 3] x [-4, 4]i sowie Experimente zur Steifheit
           an der Prothero-Robinson-Gleichung auf [0, 10].
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from aufgabe2 import loese, tableau


def stabilitaetsfunktion(A, b, c, z):
    """Berechnet R(z) über einen RK-Schritt für y' = z*y, y_0 = 1, h = 1.

    Löst das lineare Stufensystem (I - z*A) k = z*1 und wertet
    R(z) = 1 + b^T k aus (funktioniert für skalare und komplexe Array-z).
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    s = len(b)
    I_s = np.eye(s, dtype=complex)
    eins = np.ones(s, dtype=complex)

    z_arr = np.asarray(z, dtype=complex)
    R_arr = np.empty(z_arr.shape, dtype=complex)

    for idx, z_val in np.ndenumerate(z_arr):
        try:
            k = np.linalg.solve(I_s - z_val * A, z_val * eins)
            R_arr[idx] = 1.0 + np.dot(b, k)
        except np.linalg.LinAlgError:
            R_arr[idx] = np.inf

    return complex(R_arr) if np.ndim(z) == 0 else R_arr


def prothero_robinson(lam):
    """Gibt rechte Seite f, Jacobi-Matrix J und exakte Lösung (für y0 = 1) zurück."""
    def f(t, y):
        return lam * (y - np.cos(t)) - np.sin(t)

    def J(t, y):
        return np.array([[lam]], dtype=float)

    def y_exakt(t):
        return np.cos(t)

    return f, J, y_exakt


def plot_stabilitaetsgebiete(fig_dir):
    """Zeichnet {z : |R(z)| <= 1} auf [-5, 3] x [-4, 4]i für alle sechs Verfahren."""
    verfahren = [
        ("euler_explizit", "Expliziter Euler (p = 1)"),
        ("heun", "Heun (p = 2)"),
        ("rk4", "RK4 (p = 4)"),
        ("euler_implizit", "Impliziter Euler (p = 1)"),
        ("crank_nicolson", "Crank-Nicolson (p = 2)"),
        ("gauss", "Gauß-Legendre, 2-stufig (p = 4)"),
    ]

    re = np.linspace(-5.0, 3.0, 401)
    im = np.linspace(-4.0, 4.0, 401)
    Re, Im = np.meshgrid(re, im)
    Z = Re + 1j * Im

    fig, achsen = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True, layout="constrained")

    for ax, (key, titel) in zip(achsen.ravel(), verfahren):
        A, b, c = tableau(key)
        abs_R = np.abs(stabilitaetsfunktion(A, b, c, Z))

        ax.contourf(Re, Im, abs_R, levels=[0.0, 1.0], colors=["tab:blue"], alpha=0.28)
        ax.contour(Re, Im, abs_R, levels=[1.0], colors=["tab:blue"], linewidths=1.8)
        ax.axhline(0.0, color="0.35", linewidth=0.9)
        ax.axvline(0.0, color="0.35", linewidth=0.9)
        ax.set_title(titel)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.5)

    for ax in achsen[1, :]:
        ax.set_xlabel(r"$\operatorname{Re}(z)$")
    for ax in achsen[:, 0]:
        ax.set_ylabel(r"$\operatorname{Im}(z)$")

    fig.suptitle(r"Aufgabe 3: Gemessene Stabilitätsgebiete $\{z \in \mathbb{C} : |R(z)| \leq 1\}$")
    out_path = fig_dir / "aufgabe3_stabilitaetsgebiete.png"
    fig.savefig(out_path, dpi=150)
    print(f"Stabilitätsgebiete gespeichert unter: {out_path}")


def experimente_prothero_robinson(fig_dir):
    """Demonstriert Instabilität, Steifheit und lambda-unabhängige Genauigkeit auf [0, 10]."""
    T = 10.0
    y0 = 1.0

    print("\n" + "=" * 78)
    print("Begründung der Parameterwahl anhand der Stabilitätsgebiete (T = 10, y0 = 1):")
    print("=" * 78)
    print(
        "1) Instabilität (Expliziter Euler, lam = -50, h = 0.05):\n"
        "   Stabilitätsgebiet von Explizit-Euler ist {z : |1 + z| <= 1}, auf R also [-2, 0].\n"
        "   Mit z = h * lam = -2.5 < -2 gilt |R(-2.5)| = 1.5 > 1 -> Fehler wächst wie 1.5^N.\n"
        "2) Steifheit (lam = -1000, h = 0.05 -> z = -50):\n"
        "   - RK4 (explizit): reelles Stabilitätsintervall [-2.785, 0] -> z = -50 liegt weit\n"
        "     außerhalb (|R(-50)| ≈ 2.5e5), die Lösung explodiert.\n"
        "   - Gauß (implizit): A-stabil (ganze linke Halbebene Re(z) <= 0 stabil) -> z = -50\n"
        "     liegt im Stabilitätsgebiet, der Fehler bleibt trotz großem h winzig.\n"
        "3) Genauigkeit unabhängig von lam (Expliziter Euler, h = 0.001):\n"
        "   Für alle lam in [-2000, 0] gilt z = h * lam in [-2, 0], also |R(z)| <= 1.\n"
        "   Damit greift die Abschätzung |e_j| <= T * h / 2 = 10 * 0.001 / 2 = 5e-3."
    )

    fig, achsen = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")

    # --- 1. Instabilität ---
    lam_instab = -50.0
    h_instab = 0.05
    N_instab = int(round(T / h_instab))
    f, J, y_ex = prothero_robinson(lam_instab)
    A, b, c = tableau("euler_explizit")
    ts, Y = loese(f, J, A, b, c, y0, T, N_instab)
    err_instab = np.abs(Y - y_ex(ts))

    achsen[0].semilogy(ts, np.maximum(err_instab, 1e-16), color="tab:red", linewidth=1.8)
    achsen[0].set_title("1) Instabilität\n(Expl. Euler, $\\lambda=-50, h=0{,}05$)")
    achsen[0].set_xlabel("$t$")
    achsen[0].set_ylabel(r"Fehler $|y_j - \cos(t_j)|$")
    achsen[0].grid(True, which="both", linestyle=":", alpha=0.6)

    # --- 2. Steifheit: explizit vs. implizit bei gleichem h ---
    lam_steif = -1000.0
    h_steif = 0.05
    N_steif = int(round(T / h_steif))
    f, J, y_ex = prothero_robinson(lam_steif)

    A_rk4, b_rk4, c_rk4 = tableau("rk4")
    with np.errstate(over="ignore", invalid="ignore"):
        ts_rk4, Y_rk4 = loese(f, J, A_rk4, b_rk4, c_rk4, y0, T, N_steif)
    err_rk4 = np.abs(Y_rk4 - y_ex(ts_rk4))

    A_g, b_g, c_g = tableau("gauss")
    ts_g, Y_g = loese(f, J, A_g, b_g, c_g, y0, T, N_steif)
    err_g = np.abs(Y_g - y_ex(ts_g))

    achsen[1].semilogy(ts_rk4, np.maximum(err_rk4, 1e-16), color="tab:orange", linewidth=1.8, label="RK4 (explizit)")
    achsen[1].semilogy(ts_g, np.maximum(err_g, 1e-16), color="tab:green", linewidth=1.8, label="Gauß (implizit)")
    achsen[1].set_ylim(1e-11, 1e20)
    achsen[1].set_title("2) Steifheit ($\\lambda=-1000, h=0{,}05$)\nRK4 instabil vs. Gauß genau")
    achsen[1].set_xlabel("$t$")
    achsen[1].grid(True, which="both", linestyle=":", alpha=0.6)
    achsen[1].legend()

    # --- 3. Genauigkeit unabhängig von lambda im stabilen Bereich ---
    h_stab = 0.001
    N_stab = int(round(T / h_stab))
    schranke = T * h_stab / 2.0
    A_ee, b_ee, c_ee = tableau("euler_explizit")

    print("\nPrüfung der Fehlerschranke Th/2 = 0.005 (Expliziter Euler, h = 0.001):")
    for lam in [-1.0, -10.0, -100.0, -500.0, -1500.0, -2000.0]:
        f, J, y_ex = prothero_robinson(lam)
        ts_s, Y_s = loese(f, J, A_ee, b_ee, c_ee, y0, T, N_stab)
        err_s = np.abs(Y_s - y_ex(ts_s))
        max_err = float(np.max(err_s))
        print(f"  lam = {lam:7.1f} (z = {h_stab * lam:5.2f}): max |e_j| = {max_err:.3e} <= {schranke:.3e}")
        achsen[2].semilogy(ts_s[1:], err_s[1:], linewidth=1.3, label=rf"$\lambda = {int(lam)}$")

    achsen[2].axhline(schranke, color="black", linestyle="--", linewidth=1.6, label=rf"Schranke $Th/2 = {schranke}$")
    achsen[2].set_ylim(1e-6, 5e-2)
    achsen[2].set_title("3) Genauigkeit unabhängig von $\\lambda$\n(Expl. Euler, $h=0{,}001$)")
    achsen[2].set_xlabel("$t$")
    achsen[2].grid(True, which="both", linestyle=":", alpha=0.6)
    achsen[2].legend(fontsize="x-small", ncol=2)

    fig.suptitle("Aufgabe 3: Prothero-Robinson-Gleichung auf $[0, 10]$")
    out_path = fig_dir / "aufgabe3_prothero_robinson.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nFehlerplots gespeichert unter: {out_path}")

    print("\nAntwort auf die Leitfrage:")
    print(
        "Für steife Probleme eignen sich A-stabile implizite Verfahren (z. B. Impliziter Euler,\n"
        "Crank-Nicolson, 2-stufiges Gauß-Verfahren), weil ihr Stabilitätsgebiet die gesamte\n"
        "linke komplexe Halbebene {z : Re(z) <= 0} enthält. Dadurch erzwingen stark negative\n"
        "Eigenwerte (großes |h*lambda|) keine winzige Schrittweite aus Stabilitätsgründen;\n"
        "die Schrittweite richtet sich allein nach der gewünschten Genauigkeit des langsamen Anteils."
    )


def main():
    fig_dir = Path(__file__).resolve().parent / "figures"
    fig_dir.mkdir(exist_ok=True)

    plot_stabilitaetsgebiete(fig_dir)
    experimente_prothero_robinson(fig_dir)
    plt.show()


if __name__ == "__main__":
    main()