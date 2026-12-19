import numpy as np
import matplotlib.pyplot as plt

m = 2.10e-5
k = 10.20
c_nom = 0.0204

w0 = np.sqrt(k / m)
zeta_nom = c_nom / (2 * np.sqrt(k * m))

pole_styles = [
    (0.49, r"$\zeta = 0.49$ ($s_{1,2} = -341.5 \pm j607.5$)", "#d62728"),
    (zeta_nom, r"$\zeta = 0.70$ ($s_{1,2} = -485.7 \pm j499.8$)", "#1f77b4"),
    (0.89, r"$\zeta = 0.89$ ($s_{1,2} = -620.3 \pm j317.8$)", "#2ca02c"),
]


print(f"omega_0 = {w0:.2f} rad/s | zeta_nom = {zeta_nom:.5f}")
for z, _, _ in pole_styles:
    re_v = -z * w0
    im_v = w0 * np.sqrt(1 - z**2)
    print(f"Teoretis zeta={z:.2f} -> s_1,2 = {re_v:.2f} ± j{im_v:.2f} rad/s")

w0_fem = 2 * np.pi * 115.32
for z in (0.47, 0.85):
    re_f = -z * w0_fem
    im_f = w0_fem * np.sqrt(1 - z**2)
    print(f"FEM      zeta={z:.2f} -> s_1,2 = {re_f:.2f} ± j{im_f:.2f} rad/s")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.9,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.9,
    "legend.fontsize": 7.4,
})

fig, ax = plt.subplots(figsize=(6.0, 3.7))

ax.axvspan(-820, 0, color="#eef7ee", alpha=0.55, zorder=0)
ax.axvspan(0, 290, color="#fdeeee", alpha=0.55, zorder=0)

ax.axhline(0, color="black", linewidth=0.9, zorder=1)
ax.axvline(0, color="black", linewidth=1.2, linestyle="--", zorder=1)

theta = np.linspace(np.pi / 2, 3 * np.pi / 2, 400)
ax.plot(
    w0 * np.cos(theta),
    w0 * np.sin(theta),
    color="gray",
    linestyle=":",
    linewidth=1.3,
    label=r"Locus $\omega_0 = 696.93\ \mathrm{rad/s}$",
    zorder=2,
)

for z, lbl, col in pole_styles:
    re_v = -z * w0
    im_v = w0 * np.sqrt(1 - z**2)
    ax.scatter(
        [re_v, re_v],
        [im_v, -im_v],
        marker="x",
        s=82,
        linewidths=2.2,
        color=col,
        label=lbl,
        zorder=4,
    )

ax.text(-785, 715, "OLHP (Stable)", fontsize=8.6, color="#1b5e20", fontweight="bold")
ax.text(20, 715, "ORHP (Unstable)", fontsize=8.6, color="#b71c1c", fontweight="bold")

ax.set_xlim(-820, 290)
ax.set_ylim(-800, 820)
ax.set_xlabel(r"Real Axis $\mathrm{Re}(s)$ ($\mathrm{s}^{-1}$)")
ax.set_ylabel(r"Imaginary Axis $\mathrm{Im}(s)$ ($\mathrm{rad/s}$)")
ax.set_title(r"$s$-Plane Pole Locations of MEMS Accelerometer")
ax.grid(True, linestyle=":", alpha=0.6, zorder=1)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.19),
    ncol=2,
    framealpha=0.95,
    fontsize=7.3,
)

plt.tight_layout()
plt.savefig("fig_iv1_splane_poles.png", dpi=300, bbox_inches="tight")
plt.show()
