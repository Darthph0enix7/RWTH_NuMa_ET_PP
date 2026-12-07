"""Aufgabe 4: Steifheitsquotient und Steifheit am Van-der-Pol-Oszillator."""

from pathlib import Path
import time

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from aufgabe1 import loese, rk_schritt as rk4_schritt
from aufgabe2 import tableau

# Konstanten für Darstellung und Toleranzen
TOL = 1e-3
H_PLOT_STAB = 0.01
RK4_RE_GRENZE = 2.785  # Stabilitätsgrenze von RK4 auf der negativen reellen Achse
DIV_SCHWELLE = 10.0    # Ab diesem Fehler gilt ein Lauf als divergiert


def vdp_funktionen(mu):
    """Rechte Seite f(t, y) und Jacobi-Matrix J(t, y) des Van-der-Pol-Oszillators."""
    def f(t, y):
        x, v = y
        return np.array([v, mu * (1.0 - x**2) * v - x])

    def J(t, y):
        x, v = y
        return np.array([
            [0.0, 1.0],
            [-2.0 * mu * x * v - 1.0, mu * (1.0 - x**2)],
        ])

    return f, J


def gauss_schritt(f, J, A, b, c, t, y, h, tol=1e-10, max_iter=50):
    """Ein impliziter Runge-Kutta-Schritt (Gauß) via Newton-Verfahren."""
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
    """Prüft |R(z)| <= 1 für das klassische RK4-Verfahren."""
    r = 1.0 + z + z**2 / 2.0 + z**3 / 6.0 + z**4 / 24.0
    return np.abs(r) <= 1.0


def eigenwerte_entlang(J, ts, Y):
    """Eigenwerte von J(t, y) entlang der Lösung, absteigend nach Betrag sortiert."""
    ew = np.array([np.linalg.eigvals(J(t, y)) for t, y in zip(ts, Y)])
    betrag = np.abs(ew)
    idx = np.argsort(betrag, axis=1)[:, ::-1]
    return np.take_along_axis(ew, idx, axis=1)


def schraffiere_instabil(ax, ts, maske):
    """Markiert Zeitbereiche, in denen maske == True ist, hellorange."""
    wechsel = np.diff(maske.astype(int), prepend=0, append=0)
    starts = np.where(wechsel == 1)[0]
    enden = np.where(wechsel == -1)[0]
    for s, e in zip(starts, enden):
        ax.axvspan(ts[s], ts[min(e, len(ts) - 1)], color="tab:orange", alpha=0.20, lw=0)


def plot_uebersicht_vdp(A_g, b_g, c_g, fig_dir):
    """Teil 1: Referenzlösung, Eigenwerte und Steifheitsquotient für mu = 1, 10, 100."""
    faelle = [
        (1, 8.0, "nicht steif"),
        (10, 22.0, "mäßig steif"),
        (100, 180.0, "stark steif"),
    ]
    y0 = np.array([2.0, 0.0])

    fig, achsen = plt.subplots(3, 3, figsize=(13.5, 8.5), sharex="col", layout="constrained")

    print("=" * 72)
    print("TEIL 1: Referenzlösungen (Gauß, h = 0.001) & Eigenwert-Analyse")
    print("=" * 72)

    for spalte, (mu, T, kategorie) in enumerate(faelle):
        f, J = vdp_funktionen(mu)
        N = int(round(T / 0.001))
        ts, Y = loese(f, J, A_g, b_g, c_g, y0, T, N, schritt_fn=gauss_schritt)
        ew = eigenwerte_entlang(J, ts, Y)
        betrag = np.abs(ew)
        quot = betrag[:, 0] / betrag[:, 1]

        # WICHTIG: Nur gedämpfte Eigenwerte (Re(lambda) < 0) auf numerische Instabilität prüfen!
        # Positive Realteile wachsen auch in der exakten Lösung und sind kein Stabilitätsproblem.
        instabil = np.any((ew.real < 0.0) & ~rk4_stabil(H_PLOT_STAB * ew), axis=1)
        anteil_instab = 100.0 * np.mean(instabil)

        print(
            f"  mu = {mu:3d} (T = {T:5.1f}): "
            f"max|lam1| = {betrag[:, 0].max():6.1f} | "
            f"min|lam2| = {betrag[:, 1].min():.2e} | "
            f"max(Quotient) = {quot.max():.1e} | "
            f"RK4(h=0.01) instabil: {anteil_instab:4.1f}%"
        )

        ax_x, ax_l, ax_q = achsen[:, spalte]
        for ax in (ax_x, ax_l, ax_q):
            schraffiere_instabil(ax, ts, instabil)
            ax.grid(True, alpha=0.25)

        # Zeile 1: Lösung x(t)
        ax_x.plot(ts, Y[:, 0], color="#1f4e5f", lw=1.8)
        ax_x.set_title(rf"$\mu = {mu}$ ({kategorie})", fontweight="bold")
        ax_x.set_ylim(-2.3, 2.3)

        # Zeile 2: Eigenwertbeträge
        ax_l.semilogy(ts, betrag[:, 0], color="tab:orange", lw=1.6, label=r"$|\lambda_1|$ (schnell)")
        ax_l.semilogy(ts, betrag[:, 1], color="tab:green", lw=1.4, label=r"$|\lambda_2|$ (langsam)")
        if betrag[:, 0].max() > 50.0:
            grenze = RK4_RE_GRENZE / H_PLOT_STAB
            ax_l.axhline(
                grenze, color="tab:red", ls="--", lw=1.2,
                label=rf"RK4-Grenze $\approx {grenze:.0f}$",
            )

        # Zeile 3: Steifheitsquotient
        ax_q.semilogy(ts, quot, color="tab:blue", lw=1.5)
        ax_q.set_xlabel("Zeit $t$")

    achsen[0, 0].set_ylabel("Auslenkung $x(t)$")
    achsen[1, 0].set_ylabel(r"Eigenwerte $|\lambda_i(t)|$")
    achsen[2, 0].set_ylabel(r"Steifheitsquotient $|\lambda_1|/|\lambda_2|$")

    # Kompakte, gut lesbare Legenden
    orange_patch = Patch(facecolor="tab:orange", alpha=0.25, label=r"RK4 ($h=0{,}01$) instabil")
    achsen[0, 2].legend(handles=[orange_patch], loc="lower left", fontsize="small", framealpha=0.9)
    achsen[1, 2].legend(loc="center right", fontsize="small", framealpha=0.9)

    fig.suptitle(
        "Van-der-Pol-Oszillator: Lösung, Eigenwerte und Steifheitsquotient",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "aufgabe4_vanderpol.png", dpi=180)
    return fig


def pruefe_abschnitt(name, y0, T, k_bereich, n_ref, A_rk4, b_rk4, c_rk4, A_g, b_g, c_g):
    """Vergleicht RK4 und Gauß auf einem Teilabschnitt bei mu = 100."""
    f, J = vdp_funktionen(100.0)
    ts_ref, Y_ref = loese(f, J, A_g, b_g, c_g, y0, T, n_ref, schritt_fn=gauss_schritt)
    ew = eigenwerte_entlang(J, ts_ref, Y_ref)

    # Stabilitätsvorhersage anhand der größten negativen (gedämpften) Eigenwerte
    neg_ew = ew[ew.real < 0.0]
    lam_max_neg = float(np.max(np.abs(neg_ew))) if neg_ew.size else float(np.max(np.abs(ew)))
    h_grenze = RK4_RE_GRENZE / lam_max_neg
    n_vorhersage = 2 ** int(np.ceil(np.log2(max(1.0, T / h_grenze))))

    y0_txt = tuple(float(v) for v in y0)
    print(f"\n--- {name} (mu = 100, y0 = {y0_txt}, T = {T}) ---")
    print(
        f"  Vorhersage: max|lambda_neg| = {lam_max_neg:.1f}  ->  "
        f"RK4 stabil ab h <= {h_grenze:.5f}  (N >= {n_vorhersage})"
    )

    ergebnis = {}
    for verfahren, A, b, c, schritt in (
        ("RK4", A_rk4, b_rk4, c_rk4, rk4_schritt),
        ("Gauß", A_g, b_g, c_g, gauss_schritt),
    ):
        ns_ok, err_ok, ns_div = [], [], []
        erstes_ziel = None

        for k in k_bereich:
            N = 2**k
            h = T / N
            if h > 1.0:
                continue

            t0 = time.perf_counter()
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    _, Y = loese(f, J, A, b, c, y0, T, N, schritt_fn=schritt)
                laufzeit_ms = 1000.0 * (time.perf_counter() - t0)

                if not np.all(np.isfinite(Y)):
                    ns_div.append(N)
                    continue

                err = float(np.max(np.abs(Y[:, 0] - Y_ref[:: n_ref // N, 0])))
                if err > DIV_SCHWELLE:
                    ns_div.append(N)
                    continue

                ns_ok.append(N)
                err_ok.append(err)
                if erstes_ziel is None and err < TOL:
                    erstes_ziel = (N, h, err, laufzeit_ms)
            except RuntimeError:
                ns_div.append(N)

        ergebnis[verfahren] = {
            "ns": ns_ok,
            "err": err_ok,
            "div": ns_div,
            "ziel": erstes_ziel,
        }

        if erstes_ziel:
            n_z, h_z, e_z, ms_z = erstes_ziel
            print(
                f"  {verfahren:4s}: kleinstes N = {n_z:5d} (h = {h_z:.5f}), "
                f"Fehler = {e_z:.2e}, Rechenzeit = {ms_z:6.1f} ms"
            )
        else:
            print(f"  {verfahren:4s}: Toleranz < {TOL:.0e} im getesteten Bereich nicht erreicht")

    z_rk4 = ergebnis["RK4"]["ziel"]
    z_g = ergebnis["Gauß"]["ziel"]
    if z_rk4 and z_g:
        faktor = z_rk4[0] / z_g[0]
        print(f"  => Schritt-Verhältnis: RK4 braucht {faktor:.1f}x so viele Schritte wie Gauß.")

    return {
        "daten": ergebnis,
        "ts_ref": ts_ref,
        "x_ref": Y_ref[:, 0],
        "n_vorhersage": n_vorhersage,
        "lam_max_neg": lam_max_neg,
    }


def plot_vergleich_abschnitte(res_i, res_ii, fig_dir):
    """Teil 2: 2x2-Plot (oben Lösung x(t), unten Fehlervergleich RK4 vs. Gauß)."""
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.2), layout="constrained")
    abschnitte = [
        (
            "(i) Langsamer Abschnitt ($T = 50$)",
            "Flache Kurve, aber großes $|\\lambda_1| \\approx 300$\n$\\rightarrow$ stark steif (Stabilität begrenzt RK4)",
            res_i,
        ),
        (
            "(ii) Sprung ($T = 0{,}4$)",
            "Steiler Absturz von $x=1$ auf $x=-2$\n$\\rightarrow$ genauigkeitsbegrenzt für beide",
            res_ii,
        ),
    ]

    stile = {
        "RK4": ("tab:blue", "o-"),
        "Gauß": ("tab:orange", "s--"),
    }
    div_y = 3.2  # Position der "x"-Marker für divergierte Läufe oben im Fehlerplot

    for spalte, (titel_oben, box_text, res) in enumerate(abschnitte):
        ax_top = ax[0, spalte]
        ax_bot = ax[1, spalte]

        # --- Obere Zeile: Funktionsverlauf x(t) ---
        ax_top.plot(res["ts_ref"], res["x_ref"], color="#1f4e5f", lw=2.2)
        ax_top.set_title(titel_oben, fontweight="bold")
        ax_top.set_xlabel("Zeit $t$")
        ax_top.set_ylim(-2.3, 2.3)
        ax_top.grid(True, alpha=0.3)
        ax_top.text(
            0.03, 0.08, box_text,
            transform=ax_top.transAxes,
            fontsize=9,
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.75", alpha=0.92),
        )

        # --- Untere Zeile: Fehler über N = 2^k ---
        hat_div = False
        for name in ("RK4", "Gauß"):
            d = res["daten"][name]
            farbe, linienstil = stile[name]
            n_ziel_txt = f"$N={d['ziel'][0]}$" if d["ziel"] else "nicht erreicht"
            ax_bot.loglog(
                d["ns"], d["err"], linienstil,
                color=farbe, lw=1.8, ms=5.5,
                label=f"{name} (Ziel ab {n_ziel_txt})",
            )

            # Erfolgreichsten (kleinsten) N-Punkt optisch hervorheben
            if d["ziel"]:
                ax_bot.loglog(
                    d["ziel"][0], d["ziel"][2], "o",
                    ms=11, mfc="none", mec=farbe, mew=2.0,
                )

            # Divergierte Läufe oben am Rand als "x" markieren
            if d["div"]:
                hat_div = True
                ax_bot.loglog(
                    d["div"], [div_y] * len(d["div"]), "x",
                    color=farbe, ms=7.5, mew=2.0,
                )

        # Toleranzlinie & theoretische Stabilitätsgrenze
        ax_bot.axhline(TOL, color="tab:red", ls=":", lw=1.6, label=r"Toleranz $10^{-3}$")
        ax_bot.axvline(
            res["n_vorhersage"], color="0.4", ls="-.", lw=1.3,
            label=rf"RK4-Vorhersage ($N={res['n_vorhersage']}$)",
        )

        # Dynamischer Untertitel mit Schritt-Verhältnis
        z_rk4 = res["daten"]["RK4"]["ziel"]
        z_g = res["daten"]["Gauß"]["ziel"]
        if z_rk4 and z_g:
            faktor = z_rk4[0] / z_g[0]
            if faktor >= 10:
                fazit = f"Gauß spart Faktor {faktor:.0f}× an Schritten -> implizit lohnt sich!"
            else:
                fazit = f"Gauß spart nur Faktor {faktor:.0f}× -> günstigeres RK4 effizienter!"
            ax_bot.set_title(fazit, fontsize=10, color="#222222")

        ax_bot.set_xlabel("Schrittzahl $N = 2^k$")
        ax_bot.set_ylim(1e-10, 1e1)
        ax_bot.grid(True, which="both", alpha=0.25)

        handles, labels = ax_bot.get_legend_handles_labels()
        if hat_div:
            handles.append(
                Line2D([0], [0], marker="x", color="0.3", ls="None", ms=7, mew=2,
                       label="instabil / divergiert")
            )
        ax_bot.legend(handles=handles, loc="lower left", fontsize=8.5, framealpha=0.92)

    ax[0, 0].set_ylabel("Lösung $x(t)$")
    ax[1, 0].set_ylabel(r"Max. Fehler $\max_i |x_i - x(t_i)|$")
    fig.suptitle(
        r"Aufgabe 4: RK4 (explizit) vs. Gauß (implizit) am Van-der-Pol-Oszillator ($\mu = 100$)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "aufgabe4_vergleich.png", dpi=180)
    return fig


def main():
    t_start = time.perf_counter()
    A_rk4, b_rk4, c_rk4 = tableau("rk4")
    A_g, b_g, c_g = tableau("gauss")

    fig_dir = Path(__file__).resolve().parent / "figures"
    fig_dir.mkdir(exist_ok=True)

    # 1. Übersicht über eine Periode für mu = 1, 10, 100
    plot_uebersicht_vdp(A_g, b_g, c_g, fig_dir)

    # 2. Direktvergleich in beiden Abschnitten (mu = 100)
    print("\n" + "=" * 72)
    print("TEIL 2: Vorhersage & Fehlervergleich (RK4 vs. Gauß bei mu = 100)")
    print("=" * 72)

    res_i = pruefe_abschnitt(
        "(i) Langsamer Abschnitt", np.array([2.0, 0.0]), 50.0, range(6, 15), 65536,
        A_rk4, b_rk4, c_rk4, A_g, b_g, c_g,
    )
    res_ii = pruefe_abschnitt(
        "(ii) Sprung", np.array([1.0, -0.222]), 0.4, range(0, 11), 4096,
        A_rk4, b_rk4, c_rk4, A_g, b_g, c_g,
    )
    plot_vergleich_abschnitte(res_i, res_ii, fig_dir)

    print(f"\nGesamtlaufzeit: {time.perf_counter() - t_start:.1f} s")
    print(f"Grafiken gespeichert in: {fig_dir}")
    plt.show()


if __name__ == "__main__":
    main()