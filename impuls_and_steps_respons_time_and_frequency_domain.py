import numpy as np
import matplotlib.pyplot as plt

# === System Parameters ===
m = 2.10e-5
k = 10.20
omega_0 = np.sqrt(k / m)

zetas  = [0.49, 0.70, 0.89]
labels = [
    r'$\zeta = 0.49$ (Low Viscosity)',
    r'$\zeta = 0.70$ (Nominal, 0 °C)',
    r'$\zeta = 0.89$ (High Viscosity)',
]
colors = ['#d62728', '#1f77b4', '#2ca02c']
styles = ['--', '-', '-.']

#FIG 1
t = np.linspace(0, 0.020, 4000)  # 0 to 20 ms

fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True, dpi=300)
fig1.suptitle('Time-Domain Impulse and Unit Step Responses', fontsize=11, fontweight='bold')

for zeta, label, color, style in zip(zetas, labels, colors, styles):
    sigma  = zeta * omega_0
    omega_d = omega_0 * np.sqrt(1.0 - zeta**2)

    # Impulse response h(t) = (1/omega_d) * exp(-sigma*t) * sin(omega_d*t)
    h_t = (1.0 / omega_d) * np.exp(-sigma * t) * np.sin(omega_d * t)

    # Step response s(t) = (m/k)[1 - exp(-sigma*t)(cos(omega_d*t) + (sigma/omega_d)*sin(omega_d*t))]
    s_t = (m / k) * (1.0 - np.exp(-sigma * t) * (
        np.cos(omega_d * t) + (sigma / omega_d) * np.sin(omega_d * t)
    ))

    ax1.plot(t * 1e3, h_t * 1e3, color=color, linestyle=style, linewidth=1.6, label=label)
    ax2.plot(t * 1e3, s_t * 1e6, color=color, linestyle=style, linewidth=1.6, label=label)

ax2.axhline((m / k) * 1e6, color='gray', linestyle=':', linewidth=1.0,
            label=rf'Steady State $m/k = {m/k*1e6:.2f}\ \mu\mathrm{{m/(m/s^2)}}$')

ax1.set_ylabel(r'Impulse $h(t)$ (ms)')
ax1.grid(True, linestyle=':', alpha=0.7)
ax1.legend(loc='upper right', fontsize=8)

ax2.set_ylabel(r'Step $s(t)$ [$\mu\mathrm{m/(m/s^2)}$]')
ax2.set_xlabel('Time (ms)')
ax2.set_xlim(0, 20)
ax2.grid(True, linestyle=':', alpha=0.7)
ax2.legend(loc='lower right', fontsize=8)

fig1.tight_layout()
fig1.savefig('fig_v1_time_domain.png', dpi=300, bbox_inches='tight')

# FIG 2
f = np.logspace(np.log10(1), np.log10(1000), 5000)  # 1 Hz to 1 kHz
omega = 2.0 * np.pi * f

fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, dpi=300)
fig2.suptitle(r'Frequency-Domain Spectra $|H(j\omega)|$ and $|S_{cont}(j\omega)|$',
              fontsize=11, fontweight='bold')

for zeta, label, color, style in zip(zetas, labels, colors, styles):
    c_val  = 2.0 * zeta * np.sqrt(k * m)
    H_jw   = 1.0 / ((k / m - omega**2) + 1j * (c_val / m) * omega)
    H_mag  = np.abs(H_jw)
    H_norm_dB = 20.0 * np.log10(H_mag / (m / k))

    # S_cont(jω) = H(jω) / (jω)
    S_cont = H_jw / (1j * omega)
    S_mag  = np.abs(S_cont)

    ax3.semilogx(f, H_norm_dB, color=color, linestyle=style, linewidth=1.5, label=label)
    ax4.loglog(f, S_mag * 1e6, color=color, linestyle=style, linewidth=1.5, label=label)

ax3.axhline(-3, color='gray', linestyle='--', linewidth=0.8, label=r'$-3$ dB Bandwidth Limit')
f0 = omega_0 / (2.0 * np.pi)
ax3.axvline(f0, color='gray', linestyle=':', linewidth=0.8, label=rf'$f_0 = {f0:.1f}$ Hz')
ax4.axvline(f0, color='gray', linestyle=':', linewidth=0.8)

ax3.set_ylabel(r'Normalized $|H(j\omega)|$ (dB)')
ax3.set_ylim(-45, 5)
ax3.grid(True, which='both', linestyle=':', alpha=0.7)
ax3.legend(loc='lower left', fontsize=7.5)

ax4.set_ylabel(r'$|S_{cont}(j\omega)|$ [$\mu\mathrm{m \cdot s/(m/s^2)}$]')
ax4.set_xlabel('Frequency (Hz)')
ax4.grid(True, which='both', linestyle=':', alpha=0.7)

fig2.tight_layout()
fig2.savefig('fig_v2_freq_domain.png', dpi=300, bbox_inches='tight')

plt.show()
