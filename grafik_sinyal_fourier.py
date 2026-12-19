import numpy as np
import matplotlib.pyplot as plt

m = 2.10e-5      
c = 0.0204       
k = 10.20        
A = 9.81        
T = 0.02         
T0 = 0.1         

w0 = np.sqrt(k / m)              
ws = 2 * np.pi / T0             
sigma = c / (2 * m)              
wd = np.sqrt(w0**2 - sigma**2)   


def a_k(n):
    return A * T / T0 * np.sinc(n * T / T0) * np.exp(-1j * n * np.pi * T / T0)


def H(w):
    return 1 / (w0**2 - w**2 + 1j * (c / m) * w)


def rekonstruksi(koef_fungsi, N, t):
    """x(t) = c_0 + 2 * sum_{k=1..N} |c_k| cos(k*ws*t + angle(c_k))   (persamaan 71 dan 76)"""
    hasil = np.zeros_like(t)
    for n in range(0, N + 1):
        ck = koef_fungsi(n)
        faktor = 1.0 if n == 0 else 2.0
        hasil += faktor * (ck * np.exp(1j * n * ws * t)).real
    return hasil


b_k = lambda n: a_k(n) * H(n * ws)  


t = np.linspace(-0.01, 0.05, 6001)        


def u(x):
    return np.where(x >= 0, 1.0, 0.0)



a_asli = sum(A * (u(t - n * T0) - u(t - n * T0 - T)) for n in range(-2, 3))



def z_step(x):
    xp = np.maximum(x, 0.0)
    return u(x) * (m / k) * (1 - np.exp(-sigma * xp) * (np.cos(wd * xp) + sigma / wd * np.sin(wd * xp)))


z_asli = sum(A * (z_step(t - n * T0) - z_step(t - n * T0 - T)) for n in range(-2, 8))

ABU, BIRU, ORANYE, AQUA = "#666666", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

daftar_N = [(3, BIRU, "-"), (10, ORANYE, "--"), (50, AQUA, ":")]

fig, ax = plt.subplots(2, 1, figsize=(3.5, 4.2), sharex=True, gridspec_kw={"hspace": 0.18})

#untuk masukan
ax[0].plot(t * 1e3, a_asli, color=ABU, lw=2.4, alpha=0.45, label="Asli")
for N, warna, gaya in daftar_N:
    ax[0].plot(t * 1e3, rekonstruksi(a_k, N, t), color=warna, ls=gaya, lw=1.4, label=f"N = {N}")
ax[0].set_ylabel("a(t) (m/s²)")
ax[0].set_ylim(-4, 14)
ax[0].legend(frameon=False, fontsize=6.5, ncol=4, loc="upper right", handlelength=1.8, columnspacing=0.8)
ax[0].text(0.02, 0.93, "(a)", transform=ax[0].transAxes, fontsize=8, va="top")

#keluaran
ax[1].plot(t * 1e3, z_asli * 1e6, color=ABU, lw=2.4, alpha=0.45, label="Asli")
for N, warna, gaya in daftar_N:
    ax[1].plot(t * 1e3, rekonstruksi(b_k, N, t) * 1e6, color=warna, ls=gaya, lw=1.4, label=f"N = {N}")
ax[1].set_ylabel("z(t) (µm)")
ax[1].set_xlabel("t (ms)")
ax[1].set_xlim(-10, 50)
ax[1].set_ylim(-5, 26)
ax[1].text(0.02, 0.93, "(b)", transform=ax[1].transAxes, fontsize=8, va="top")

for a in ax:
    a.grid(axis="y", color="#e6e6e6", lw=0.5)

fig.savefig("Gambar_rekonstruksi.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
