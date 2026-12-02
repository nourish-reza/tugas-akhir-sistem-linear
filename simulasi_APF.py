"""
Simulasi persamaan (5):

    q''(t) + c q'(t) + k_t q(t) = k_t q_t(t)

    input  : q_t(t) = posisi target (m)
    output : q(t)   = posisi UAV (m)
    H(s)   = k_t / (s^2 + c s + k_t)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

# PARAMETER
KT = 1.0
C_LIST = [0.5, 2.0, 4.0]      # gain redaman c
C_LABEL = {0.5: "c = 0,5 (underdamped)",
           2.0: "c = 2 (critically damped)",
           4.0: "c = 4 (overdamped)"}
A = 1.0                       # amplitudo pulsa persegi (m)
T_PULSE = 10.0                # durasi pulsa T (s)
FOLDER = "gambar"
C_COLOR = {0.5: "tab:blue", 2.0: "tab:green", 4.0: "tab:red"}


# RUMUS SISTEM
def H_jw(w, c, kt=KT):
    """Respons frekuensi H(jw) = kt / ((kt - w^2) + j c w)   -> persamaan (39)/(50)."""
    return kt / ((kt - w**2) + 1j * c * w)


def h_t(t, c, kt=KT):
    """Respons impuls h(t), persamaan (29)-(31). Tiga kasus berdasarkan diskriminan."""
    t = np.asarray(t, dtype=float)
    tp = np.clip(t, 0, None)                 # hindari e^{+} untuk t<0
    disc = c**2 - 4 * kt
    if disc < 0:                             # underdamped (31)
        wd = 0.5 * np.sqrt(4 * kt - c**2)
        val = (kt / wd) * np.exp(-(c / 2) * tp) * np.sin(wd * tp)
    elif np.isclose(disc, 0):                # critically damped (30)
        val = kt * tp * np.exp(-(c / 2) * tp)
    else:                                    # overdamped (29)
        r1 = (-c + np.sqrt(disc)) / 2
        r2 = (-c - np.sqrt(disc)) / 2
        val = (kt / np.sqrt(disc)) * (np.exp(r1 * tp) - np.exp(r2 * tp))
    return np.where(t >= 0, val, 0.0)


def s_t(t, c, kt=KT):
    """Respons step s(t), persamaan (32)-(34)."""
    t = np.asarray(t, dtype=float)
    tp = np.clip(t, 0, None)
    disc = c**2 - 4 * kt
    if disc < 0:                             # underdamped (34)
        wd = 0.5 * np.sqrt(4 * kt - c**2)
        val = 1 - np.exp(-(c / 2) * tp) * (np.cos(wd * tp)
                                           + (c / (2 * wd)) * np.sin(wd * tp))
    elif np.isclose(disc, 0):                # critically damped (33)
        val = 1 - (1 + (c / 2) * tp) * np.exp(-(c / 2) * tp)
    else:                                    # overdamped (32)
        r1 = (-c + np.sqrt(disc)) / 2
        r2 = (-c - np.sqrt(disc)) / 2
        val = 1 + (r2 * np.exp(r1 * tp) - r1 * np.exp(r2 * tp)) / (r1 - r2)
    return np.where(t >= 0, val, 0.0)


def qt_pulse(t, amp=A, T=T_PULSE):
    """Input pulsa persegi q_t(t) = A [u(t) - u(t-T)], persamaan (44)."""
    t = np.asarray(t, dtype=float)
    return np.where((t >= 0) & (t < T), amp, 0.0)


def q_pulse(t, c, amp=A, T=T_PULSE):
    """Output UAV untuk pulsa persegi: q(t) = A [s(t) - s(t-T)], persamaan (45)."""
    t = np.asarray(t, dtype=float)
    return amp * (s_t(t, c) - s_t(t - T, c))


# GAMBAR
def gambar_2():
    """Fig. 2: magnitudo respons frekuensi |H(jw)| (dalam dB)."""
    w = np.logspace(-2, 2, 2000)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for c in C_LIST:
        mag_db = 20 * np.log10(np.abs(H_jw(w, c)))
        ax.semilogx(w, mag_db, color=C_COLOR[c], label=C_LABEL[c])

    # asimtot -40 dB/dekade untuk w > sqrt(kt)
    w_as = np.logspace(0, 2, 50)
    ax.semilogx(w_as, -40 * np.log10(w_as / np.sqrt(KT)), "k:", lw=1,
                label="asimtot −40 dB/dekade")
    ax.axvline(np.sqrt(KT), color="gray", lw=0.8, ls="--")
    ax.text(np.sqrt(KT) * 1.08, 8.5, r"$\omega=\sqrt{k_t}$", color="gray")

    ax.set_xlabel("Frekuensi sudut ω (rad/s)")
    ax.set_ylabel("Magnitudo |H(jω)| (dB)")
    ax.set_title("Magnitudo respons frekuensi")
    ax.set_ylim(-80, 18)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


def gambar_3():
    """Fig. 3: respons impuls h(t)."""
    t = np.linspace(0, 20, 3000)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for c in C_LIST:
        ax.plot(t, h_t(t, c), color=C_COLOR[c], label=C_LABEL[c])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Waktu t (s)")
    ax.set_ylabel("Respons impuls h(t) (m/s)")
    ax.set_title("Respons impuls")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def gambar_4():
    """Fig. 4: respons step s(t)."""
    t = np.linspace(0, 20, 3000)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for c in C_LIST:
        ax.plot(t, s_t(t, c), color=C_COLOR[c], label=C_LABEL[c])
    ax.axhline(1, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("Waktu t (s)")
    ax.set_ylabel("Posisi UAV q(t) (m)")
    ax.set_title("Respons step (target q_t(t) = u(t))")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def gambar_5():
    """Fig. 5: pengecekan rumus waktu (garis) vs hasil H(s) lewat scipy (putus-putus)."""
    t = np.linspace(0, 20, 3000)
    fig, ax = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    max_err = {}
    for c in C_LIST:
        sistem = signal.lti([KT], [1.0, c, KT])          # H(s) = kt / (s^2 + c s + kt)
        _, h_ls = signal.impulse(sistem, T=t)
        _, s_ls = signal.step(sistem, T=t)
        ax[0].plot(t, h_t(t, c), color=C_COLOR[c], label=f"Rumus waktu, c = {c:g}")
        ax[0].plot(t, h_ls, "k--", lw=1)
        ax[1].plot(t, s_t(t, c), color=C_COLOR[c], label=f"Rumus waktu, c = {c:g}")
        ax[1].plot(t, s_ls, "k--", lw=1)
        max_err[c] = (np.max(np.abs(h_t(t, c) - h_ls)),
                      np.max(np.abs(s_t(t, c) - s_ls)))

    ax[0].plot([], [], "k--", lw=1, label="Dari H(s) (scipy)")
    ax[0].set_ylabel("h(t) (m/s)")
    ax[0].set_title("Pengecekan: respons impuls")
    ax[1].set_ylabel("q(t) (m)")
    ax[1].set_xlabel("Waktu t (s)")
    ax[1].set_title("Pengecekan: respons step")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig, max_err


def gambar_6():
    """Fig. 6: efek pulsa persegi tunggal q_t(t) = A[u(t) - u(t-T)]."""
    t = np.linspace(0, 40, 6000)
    fig, ax = plt.subplots(2, 1, figsize=(6, 6), sharex=True)

    ax[0].plot(t, qt_pulse(t), color="k")
    ax[0].set_ylabel("Target q_t(t) (m)")
    ax[0].set_title(f"Input: pulsa persegi (A = {A:g} m, T = {T_PULSE:g} s)")
    ax[0].set_ylim(-0.1, 1.2 * A)
    ax[0].grid(alpha=0.3)

    for c in C_LIST:
        ax[1].plot(t, q_pulse(t, c), color=C_COLOR[c], label=C_LABEL[c])
    ax[1].plot(t, qt_pulse(t), "k:", lw=1, label="Target q_t(t)")
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].set_xlabel("Waktu t (s)")
    ax[1].set_ylabel("Posisi UAV q(t) (m)")
    ax[1].set_title("Output: posisi UAV")
    ax[1].grid(alpha=0.3)
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


# VERIFIKASI SILANG PULSA: rumus s(t)-s(t-T) vs simulasi langsung lsim
def cek_pulsa():
    t = np.linspace(0, 40, 6000)
    hasil = {}
    for c in C_LIST:
        sistem = signal.lti([KT], [1.0, c, KT])
        _, q_ls, _ = signal.lsim(sistem, U=qt_pulse(t), T=t)
        hasil[c] = np.max(np.abs(q_pulse(t, c) - q_ls))
    return hasil


if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)

    # Info poles untuk ditaruh di laporan
    for c in C_LIST:
        p = np.roots([1, c, KT])
        print(f"c = {c:>3}: pole = {np.round(p, 4)}")

    figs = {
        "fig2_magnitudo_frekuensi.png": gambar_2(),
        "fig3_respons_impuls.png": gambar_3(),
        "fig4_respons_step.png": gambar_4(),
    }
    f5, err = gambar_5()
    figs["fig5_perbandingan_impuls_step.png"] = f5
    figs["fig6_pulsa_persegi.png"] = gambar_6()

    for nama, fig in figs.items():
        fig.savefig(os.path.join(FOLDER, nama), dpi=300, bbox_inches="tight")
        plt.close(fig)

    print("\nGalat maksimum rumus waktu vs H(s):")
    for c, (eh, es) in err.items():
        print(f"  c = {c:>3}: |h - h_ls| = {eh:.2e},  |s - s_ls| = {es:.2e}")

    print("\nGalat maksimum pulsa (s(t)-s(t-T) vs lsim):")
    for c, e in cek_pulsa().items():
        print(f"  c = {c:>3}: {e:.2e}")

    print(f"\nGambar tersimpan di folder '{FOLDER}/'")