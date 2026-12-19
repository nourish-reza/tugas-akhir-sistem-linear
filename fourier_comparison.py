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


K = 3000                     
kk = np.arange(-K, K + 1)    


a = A * T / T0 * np.sinc(kk * T / T0) * np.exp(-1j * kk * np.pi * T / T0)


H = 1 / (w0**2 - (kk * ws) ** 2 + 1j * (c / m) * kk * ws)

b = a * H                

P_masukan = A**2 * T / T0
P_keluaran = np.sum(np.abs(b) ** 2)

Ns = np.arange(0, 101)       


def galat_rms(koef, P_total):
    return np.array(
        [np.sqrt(np.sum(np.abs(koef[np.abs(kk) > N]) ** 2) / P_total) * 100 for N in Ns]
    )


err_masukan = galat_rms(a, P_masukan)
err_keluaran = galat_rms(b, P_keluaran)

for N in (10, 50, 100):
    print(f"N = {N:3d}  masukan = {err_masukan[N]:.2f}%   keluaran = {err_keluaran[N]:.3f}%")

BIRU, ORANYE = "#257de0", "#f47230"
plt.rcParams.update({
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(3.5, 2.5))   
ax.semilogy(Ns[1:], err_masukan[1:], color=BIRU, lw=1.8, ls="-", label="Masukan a(t)")
ax.semilogy(Ns[1:], err_keluaran[1:], color=ORANYE, lw=1.8, ls="--", label="Keluaran z(t)")

ax.axhline(5, color="#9c9c9c", lw=0.8)      
ax.text(1, 5.5, "5%", ha="left", va="bottom", fontsize=7, color="#666")

ax.text(100, err_masukan[100] * 1.25, f"masukan: {err_masukan[100]:.1f}%",
        ha="right", va="bottom", fontsize=7)
ax.text(100, err_keluaran[100] * 1.25, f"keluaran: {err_keluaran[100]:.2f}%",
        ha="right", va="bottom", fontsize=7)

ax.set_xlabel("Jumlah harmonik N")
ax.set_ylabel("Galat RMS relatif (%)")
ax.set_xlim(0, 100)
ax.set_ylim(0.03, 100)
ax.legend(frameon=False, loc="lower left", fontsize=7)
ax.grid(axis="y", color="#e6e6e6", lw=0.5)

fig.savefig("Gambar_galat_vs_N.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
