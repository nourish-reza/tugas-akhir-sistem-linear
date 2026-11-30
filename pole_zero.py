"""
Plot bidang-s untuk H(s) = k_t / (s^2 + c s + k_t), k_t = 1.
Pole ditandai x; H(s) tidak memiliki zero.
Garis abu-abu = lintasan pole saat c naik dari 0 ke 6.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

kt = 1.0
c_crit = 2 * np.sqrt(kt)

# Lintasan pole terhadap c
c1 = np.linspace(0, c_crit, 300)            # pole kompleks (c < 2 sqrt(kt))
ur, ui = -c1 / 2, np.sqrt(kt - c1**2 / 4)
c2 = np.linspace(c_crit, 6, 300)            # pole real (c >= 2 sqrt(kt))
r1 = (-c2 + np.sqrt(c2**2 - 4 * kt)) / 2
r2 = (-c2 - np.sqrt(c2**2 - 4 * kt)) / 2

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.axvspan(-4.5, 0, color="#2ca02c", alpha=0.07)
ax.text(-4.35, 1.17, "Setengah bidang kiri (stabil)", color="#1b6b1b", fontsize=9)
ax.text(0.06, 1.17, "tidak stabil", color="#a02020", fontsize=9)
ax.axvline(0, color="k", lw=1.6, ls="--")
ax.axhline(0, color="0.5", lw=0.8)

ax.plot(ur, ui, color="0.6", lw=1.3)
ax.plot(ur, -ui, color="0.6", lw=1.3)
ax.plot(r1, np.zeros_like(r1), color="0.6", lw=1.3)
ax.plot(r2, np.zeros_like(r2), color="0.6", lw=1.3)

cases = [(0.5, "#1f77b4"), (2.0, "#2ca02c"), (4.0, "#d62728")]
for c, col in cases:
    p = np.roots([1, c, kt])
    ax.plot(p.real, p.imag, "x", ms=11, mew=2.6, color=col,
            label="c = " + (f"{c:g}").replace(".", ","))

def note(x, y, txt, dx=8, dy=8, col="k"):
    ax.annotate(txt, (x, y), textcoords="offset points", xytext=(dx, dy),
                fontsize=8.5, color=col)

note(-0.25, 0.968, "−0,25 + j0,968", -92, 6, "#1f77b4")
note(-0.25, -0.968, "−0,25 − j0,968", -92, -14, "#1f77b4")
note(-1.0, 0.0, "−1 (ganda)", -10, 10, "#2ca02c")
note(-0.268, 0.0, "−0,268", -26, -17, "#d62728")
note(-3.732, 0.0, "−3,732", -18, 10, "#d62728")

ax.set_xlim(-4.5, 0.9)
ax.set_ylim(-1.35, 1.35)
ax.set_xlabel("Re(s)")
ax.set_ylabel("Im(s)")
ax.set_title("Letak pole H(s) = k_t / (s² + cs + k_t) untuk k_t = 1 (tidak ada zero)")
ax.legend(loc="lower left", fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("pole_zero_plot.png", dpi=200)
print("sudah tersimpan")