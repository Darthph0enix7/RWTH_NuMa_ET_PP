"""Aufgabe 4: Steifheitsquotient und Steifheit am Van-der-Pol-Oszillator."""

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

from aufgabe1 import loese, rk_schritt as rk4_schritt
from aufgabe2 import tableau


def vdp_funktionen(mu):
    def f(t, y):
        x, v = y
        return np.array([v, mu * (1.0 - x**2) * v - x])

    def J(t, y):
        x, v = y
        return np.array([[0.0, 1.0], [-2.0 * mu * x * v - 1.0, mu * (1.0 - x**2)]])

    return f, J


def gauss_schritt(f, J, A, b, c, t, y, h, tol=1e-10, max_iter=50):
    s = len(b)
    d = len(y)
    k = np.tile(f(t, y), (s, 1))
    I_sd = np.eye(s * d)

    for _ in range(max_iter):
        y_stufen = y + h * (A @ k)
        G = np.empty((s, d))
        DG = I_sd.copy()
        for i in range(s):
            ti = t + c[i] * h
            G[i] = k[i] - f(ti, y_stufen[i])
            Ji = J(ti, y_stufen[i])
            for n in range(s):
                DG[i * d : (i + 1) * d, n * d : (n + 1) * d] -= h * A[i, n] * Ji

        skala = 1.0 + np.max(np.abs(k))
        if np.max(np.abs(G)) <= tol * skala:
            return y + h * (b @ k)
        delta = np.linalg.solve(DG, -G.ravel())
        k += delta.reshape(s, d)
        if np.max(np.abs(delta)) <= tol * skala:
            return y + h * (b @ k)

    raise RuntimeError(f"Newton nicht konvergiert (h={h})")


def rk4_stabil(z):
    r = 1.0 + z + z**2 / 2.0 + z**3 / 6.0 + z**4 / 24.0
    return np.abs(r) <= 1.0


def eigenwerte_entlang(J, ts, Y):
    ew = np.array([np.linalg.eigvals(J(t, y)) for t, y in zip(ts, Y)])
    betrag = np.abs(ew)
    # Pro Zeile absteigend sortieren: Spalte 0 = |lambda_1| >= Spalte 1 = |lambda_2|
    idx = np.argsort(betrag, axis=1)[:, ::-1]
    return np.take_along_axis(ew, idx, axis=1)


def schraffiere_instabil(ax, ts, maske):
    wechsel = np.diff(maske.astype(int), prepend=0, append=0)
    starts = np.where(wechsel == 1)[0]
    enden = np.where(wechsel == -1)[0]
    for s, e in zip(starts, enden):
        ax.axvspan(ts[s], ts[min(e, len(ts) - 1)], color="tab:orange", alpha=0.18)


def pruefe_abschnitt(name, y0, T, k_bereich, n_ref, A_rk4, b_rk4, c_rk4, A_g, b_g, c_g):
    f, J = vdp_funktionen(100.0)
    ts_ref, Y_ref = loese(f, J, A_g, b_g, c_g, y0, T, n_ref, schritt_fn=gauss_schritt)
    ew = eigenwerte_entlang(J, ts_ref, Y_ref)
    lam_max = np.max(np.abs(ew[:, 0]))
    h_grenze = 2.785 / lam_max
    n_vorhersage = 2 ** int(np.ceil(np.log2(T / h_grenze)))

    y0_txt = tuple(float(v) for v in y0)
    print(f"\n=== {name} (mu=100, y0={y0_txt}, T={T}) ===")
    print(f"max |lambda_1| = {lam_max:.1f} -> RK4 stabil ab h <= {h_grenze:.5f} (Vorhersage: N >= {n_vorhersage})")

    verlauf = {}
    for verfahren, A, b, c, schritt in (
        ("RK4", A_rk4, b_rk4, c_rk4, rk4_schritt),
        ("Gauß", A_g, b_g, c_g, gauss_schritt),
    ):
        ns, fehler = [], []
        erstes_ok = None
        for k in k_bereich:
            N = 2**k
            if T / N > 1.0:
                continue
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    _, Y = loese(f, J, A, b, c, y0, T, N, schritt_fn=schritt)
                if not np.all(np.isfinite(Y)):
                    continue
                err = float(np.max(np.abs(Y[:, 0] - Y_ref[:: n_ref // N, 0])))
                ns.append(N)
                fehler.append(err)
                if erstes_ok is None and err < 1e-3:
                    erstes_ok = (N, T / N, err)
            except RuntimeError:
                continue

        verlauf[verfahren] = (ns, fehler)
        if erstes_ok:
            n_ok, h_ok, err_ok = erstes_ok
            print(f"  {verfahren:4s}: kleinstes N = {n_ok:5d} (h = {h_ok:.5f}), Fehler = {err_ok:.3e}")
        else:
            print(f"  {verfahren:4s}: Ziel < 1e-3 im Bereich nicht erreicht")
    return verlauf


def main():
    t_start = time.perf_counter()
    A_rk4, b_rk4, c_rk4 = tableau("rk4")
    A_g, b_g, c_g = tableau("gauss")

    # 1. Referenzlösungen für mu = 1, 10, 100 mit h = 0.001
    faelle = [(1, 8.0), (10, 22.0), (100, 180.0)]
    y0_periode = np.array([2.0, 0.0])

    fig, achsen = plt.subplots(3, 3, figsize=(13, 8), sharex="col", layout="constrained")
    print("Referenzlösungen (Gauß, h = 0.001):")

    for spalte, (mu, T) in enumerate(faelle):
        f, J = vdp_funktionen(mu)
        N = int(round(T / 0.001))
        ts, Y = loese(f, J, A_g, b_g, c_g, y0_periode, T, N, schritt_fn=gauss_schritt)
        ew = eigenwerte_entlang(J, ts, Y)
        betrag = np.abs(ew)
        quot = betrag[:, 0] / betrag[:, 1]
        instabil = ~np.all(rk4_stabil(0.01 * ew), axis=1)

        print(
            f"  mu={mu:3d} (T={T:5.1f}): max|lam1|={betrag[:, 0].max():6.2f}, "
            f"min|lam2|={betrag[:, 1].min():.2e}, max(|lam1|/|lam2|)={quot.max():.1e}"
        )

        ax_x, ax_l, ax_q = achsen[:, spalte]
        for ax in (ax_x, ax_l, ax_q):
            schraffiere_instabil(ax, ts, instabil)

        ax_x.plot(ts, Y[:, 0], color="0.15")
        ax_x.set_title(rf"$\mu = {mu}$")
        ax_l.semilogy(ts, betrag[:, 0], color="tab:orange", label=r"$|\lambda_1|$")
        ax_l.semilogy(ts, betrag[:, 1], color="tab:green", label=r"$|\lambda_2|$")
        ax_q.semilogy(ts, quot, color="tab:blue")
        ax_q.set_xlabel("$t$")
        for ax in (ax_x, ax_l, ax_q):
            ax.grid(True, alpha=0.25)

    achsen[0, 0].set_ylabel("$x(t)$")
    achsen[1, 0].set_ylabel(r"$|\lambda_i(t)|$")
    achsen[2, 0].set_ylabel(r"$|\lambda_1| / |\lambda_2|$")
    achsen[1, 2].legend(loc="center right", fontsize="small")
    fig.suptitle("Van-der-Pol-Oszillator: Lösung, Eigenwerte und Steifheitsquotient (orange: RK4 mit $h=0{,}01$ instabil)")

    fig_dir = Path(__file__).resolve().parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig.savefig(fig_dir / "aufgabe4_vanderpol.png", dpi=150)

    # 2. Vorhersagen prüfen: (i) langsamer Abschnitt, (ii) Sprung
    res_i = pruefe_abschnitt("(i) Langsamer Abschnitt", np.array([2.0, 0.0]), 50.0, range(6, 15), 65536,
                             A_rk4, b_rk4, c_rk4, A_g, b_g, c_g)
    res_ii = pruefe_abschnitt("(ii) Sprung", np.array([1.0, -0.222]), 0.4, range(0, 11), 4096,
                              A_rk4, b_rk4, c_rk4, A_g, b_g, c_g)

    fig2, ax2 = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, titel, daten in zip(
        ax2,
        ["(i) Langsamer Abschnitt ($T=50$)", "(ii) Sprung ($T=0{,}4$)"],
        [res_i, res_ii],
    ):
        for verfahren, stil in (("RK4", "o-"), ("Gauß", "s--")):
            ns, err = daten[verfahren]
            ax.loglog(ns, err, stil, label=verfahren)
        ax.axhline(1e-3, color="tab:red", linestyle=":", label="Toleranz $10^{-3}$")
        ax.set(title=titel, xlabel="Schrittzahl $N = 2^k$")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    ax2[0].set_ylabel(r"Maximaler Fehler $\max_i |x_i - x(t_i)|$")
    fig2.suptitle(r"Aufgabe 4: RK4 vs. Gauß bei $\mu = 100$ (nur stabile Läufe)")
    fig2.savefig(fig_dir / "aufgabe4_vergleich.png", dpi=150)

    print(f"\nLaufzeit gesamt: {time.perf_counter() - t_start:.1f} s")
    plt.show()


if __name__ == "__main__":
    main()
