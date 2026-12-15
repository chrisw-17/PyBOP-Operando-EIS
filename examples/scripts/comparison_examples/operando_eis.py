import matplotlib.pyplot as plt
import numpy as np
import pybamm

import pybop

"""
Comparison of EIS simulation approaches during a 1C constant-current discharge
using the Single Particle Model with Electrolyte (SPMe):

1. Stationary EIS: relaxed open-circuit state at the matching SoC.
2. Frozen trajectory (`moving_trajectory=False`): freezes the Jacobian at each t_i.
3. Moving trajectory, single-sine (`moving_trajectory=True, perturbation=None`):
   integrates the time-varying linear DAE separately for each frequency.
4. Moving trajectory, odd random-phase multisine (`moving_trajectory=True`,
   `perturbation=odd_random_phase_multisine`): excites all odd harmonics at once.
"""

# Define SPMe with double-layer capacitance and contact resistance
model = pybamm.lithium_ion.SPMe(
    options={"surface form": "differential", "contact resistance": "true"},
)
parameter_values = pybamm.ParameterValues("Chen2020")
parameter_values["Contact resistance [Ohm]"] = 0.01
initial_soc = 0.95
parameter_values.set_initial_state(initial_soc)

# Simulate the baseline 0.3C discharge trajectory
experiment = pybamm.Experiment(
    ["Discharge at 0.3C for 10000 seconds"], period="10 seconds"
)
baseline_solution = pybamm.Simulation(
    model, parameter_values=parameter_values, experiment=experiment
).solve()
dataset = pybop.import_pybamm_solution(baseline_solution)
acquisition_indices = [30, 390, 800]  # t = 300 s, 3900 s, 8000 s

# Odd random-phase multisine: odd multiples (2k + 1) * f0 from 10 mHz to 1 kHz
f0 = 0.007  # fundamental frequency [Hz] (100 s period)
odd_harmonics = np.unique(
    2 * np.round((np.logspace(-2, 3, 16) / f0 - 1) / 2).astype(int) + 1
)
f_eval = odd_harmonics * f0
n_cycles = 4

rng = np.random.default_rng(0)
phases = rng.uniform(0.0, 2.0 * np.pi, size=len(f_eval))


def odd_random_phase_multisine(t):
    angles = 2.0 * np.pi * f_eval[:, None] * np.asarray(t) + phases[:, None]
    return 1e-3 * np.sum(np.sin(angles), axis=0)


# 1. Frozen-state coupled EIS
z_frozen = (
    pybop.pybamm.EISSimulator(
        model,
        f_eval=f_eval,
        parameter_values=parameter_values,
        protocol=dataset,
        acquisition_indices=acquisition_indices,
        moving_trajectory=False,
    )
    .solve()["Impedance [Ohm]"]
    .data
)

# 2. Moving-trajectory EIS with per-frequency single-sine excitation (perturbation=None)
z_moving_sine = (
    pybop.pybamm.EISSimulator(
        model,
        f_eval=f_eval,
        parameter_values=parameter_values,
        protocol=dataset,
        acquisition_indices=acquisition_indices,
        moving_trajectory=True,
        perturbation=None,
        n_cycles=n_cycles,
        steps_per_cycle=48,
    )
    .solve()["Impedance [Ohm]"]
    .data
)

# 3. Moving-trajectory EIS with odd random-phase multisine excitation
multisine_solution = pybop.pybamm.EISSimulator(
    model,
    f_eval=f_eval,
    parameter_values=parameter_values,
    protocol=dataset,
    acquisition_indices=acquisition_indices,
    moving_trajectory=True,
    perturbation=odd_random_phase_multisine,
    n_cycles=n_cycles,
    steps_per_cycle=16,
    store_window_waveforms=True,
).solve()
z_moving_multisine = multisine_solution["Impedance [Ohm]"].data

# 4. Stationary EIS at the relaxed open-circuit SoC matching each acquisition time
socs = (
    initial_soc
    - dataset["Discharge capacity [A.h]"]
    / parameter_values["Nominal cell capacity [A.h]"]
)
z_stationary = np.array(
    [
        pybop.pybamm.EISSimulator(
            model,
            f_eval=f_eval,
            parameter_values=parameter_values.copy(),
            initial_state={"Initial SoC": float(socs[idx])},
        )
        .solve()["Impedance [Ohm]"]
        .data
        for idx in acquisition_indices
    ]
)

# Figure 1: Baseline discharge curve with acquisition windows + Nyquist comparison
time = dataset["Time [s]"]
voltage = dataset["Voltage [V]"]
window_len = n_cycles / f0

fig1 = plt.figure(figsize=(14, 8), constrained_layout=True)
gs = fig1.add_gridspec(2, len(acquisition_indices), height_ratios=[1.0, 1.5])

ax_v = fig1.add_subplot(gs[0, :])
ax_v.plot(time, voltage, color="#1f2937", linewidth=2, label="1C baseline voltage")
colours = ["#2563eb", "#059669", "#dc2626"]
for k, idx in enumerate(acquisition_indices):
    t_start = time[idx]
    ax_v.axvline(t_start, color=colours[k], linestyle="--", linewidth=1.5)
    ax_v.axvspan(
        t_start,
        min(t_start + window_len, time[-1]),
        color=colours[k],
        alpha=0.15,
        label=f"Window {k + 1}: t = {t_start:.0f} s (SoC = {socs[idx]:.2f})",
    )
ax_v.set(xlabel="Time / s", ylabel="Voltage / V", title="1C Discharge and EIS Windows")
ax_v.grid(True, alpha=0.3)
ax_v.legend(loc="upper right")

for k, idx in enumerate(acquisition_indices):
    ax = fig1.add_subplot(gs[1, k])
    ax.plot(
        z_stationary[k].real * 1e3,
        -z_stationary[k].imag * 1e3,
        "s--",
        color="#6b7280",
        markersize=4,
        label="Stationary (relaxed SoC)",
    )
    ax.plot(
        z_frozen[idx].real * 1e3,
        -z_frozen[idx].imag * 1e3,
        "o-",
        color="#2563eb",
        fillstyle="none",
        markersize=5,
        label="Frozen trajectory",
    )
    ax.plot(
        z_moving_sine[idx].real * 1e3,
        -z_moving_sine[idx].imag * 1e3,
        "^-",
        color="#dc2626",
        markersize=4,
        label="Moving (single-sine)",
    )
    ax.plot(
        z_moving_multisine[idx].real * 1e3,
        -z_moving_multisine[idx].imag * 1e3,
        "x",
        color="#059669",
        markersize=6,
        markeredgewidth=1.8,
        label="Moving (odd multisine)",
    )
    ax.set(
        xlabel=r"$Z_{\mathrm{re}}$ / $\mathrm{m\Omega}$",
        ylabel=r"$-Z_{\mathrm{im}}$ / $\mathrm{m\Omega}$",
        title=f"t = {time[idx]:.0f} s (SoC = {socs[idx]:.2f})",
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    if k == 0:
        ax.legend(loc="upper left")

# Figure 2: Bode plots at the final window + multisine perturbation signal preview
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
last_k = len(acquisition_indices) - 1
last_idx = acquisition_indices[last_k]

for z_spec, label, style, colour in [
    (z_stationary[last_k], "Stationary (relaxed SoC)", "s--", "#6b7280"),
    (z_frozen[last_idx], "Frozen trajectory", "o-", "#2563eb"),
    (z_moving_sine[last_idx], "Moving (single-sine)", "^-", "#dc2626"),
    (z_moving_multisine[last_idx], "Moving (odd multisine)", "x", "#059669"),
]:
    axes2[0].semilogx(f_eval, np.abs(z_spec) * 1e3, style, color=colour, label=label)
    axes2[1].semilogx(
        f_eval, -np.angle(z_spec, deg=True), style, color=colour, label=label
    )

axes2[0].set(
    xlabel="Frequency / Hz",
    ylabel=r"$|Z|$ / $\mathrm{m\Omega}$",
    title=f"Bode Magnitude (t = {time[last_idx]:.0f} s)",
)
axes2[0].grid(True, which="both", alpha=0.3)
axes2[0].legend()

axes2[1].set(
    xlabel="Frequency / Hz",
    ylabel=r"$-\arg(Z)$ / deg",
    title=f"Bode Phase (t = {time[last_idx]:.0f} s)",
)
axes2[1].grid(True, which="both", alpha=0.3)

t_preview = np.linspace(0.0, 0.05, 1000)
i_ms = odd_random_phase_multisine(t_preview)
# Compute crest factor over one full fundamental period 1 / f0
t_cf = np.linspace(0.0, 1.0 / f0, 50_000, endpoint=False)
i_cf = odd_random_phase_multisine(t_cf)
crest_factor = np.max(np.abs(i_cf)) / np.sqrt(np.mean(i_cf**2))
axes2[2].plot(t_preview * 1e3, i_ms * 1e3, color="#059669", linewidth=1.0)
axes2[2].set(
    xlabel="Time / ms",
    ylabel="Perturbation current / mA",
    title=f"Odd Random-Phase Multisine (50 ms zoom, CF = {crest_factor:.2f})",
)
axes2[2].grid(True, alpha=0.3)

# Figure 3: Raw single-sided FFT magnitudes |I(f)| and |V(f)| on the final window
win = multisine_solution.window_waveforms[last_idx]
t_win = win["Time [s]"]
n_fft = len(t_win)
freqs_fft = np.fft.rfftfreq(n_fft, d=t_win[1] - t_win[0])
excited_bins = n_cycles * odd_harmonics

i_fft_ma = (2.0 / n_fft) * np.abs(np.fft.rfft(win["Perturbation current [A]"])) * 1e3
v_pert_fft_mv = (
    (2.0 / n_fft) * np.abs(np.fft.rfft(win["Perturbation voltage [V]"])) * 1e3
)
v_tot_ac = win["Voltage [V]"] - np.mean(win["Voltage [V]"])
v_tot_fft_mv = (2.0 / n_fft) * np.abs(np.fft.rfft(v_tot_ac)) * 1e3

fig3, (ax_i, ax_v_fft) = plt.subplots(
    2, 1, figsize=(11, 7), sharex=True, constrained_layout=True
)

ax_i.loglog(
    freqs_fft[1:],
    np.maximum(i_fft_ma[1:], 1e-13),
    color="#9ca3af",
    linewidth=0.6,
    label="Raw FFT spectrum",
)
ax_i.loglog(
    freqs_fft[excited_bins],
    i_fft_ma[excited_bins],
    "o",
    color="#059669",
    markersize=5,
    label="Excited odd harmonics",
)
ax_i.set(
    ylabel=r"$|I(f)|$ / mA",
    ylim=(1e-12, 3.0),
    title=f"Raw Multisine Input and Output FFT Magnitudes (Window at t = {time[last_idx]:.0f} s)",
)
ax_i.grid(True, which="both", alpha=0.3)
ax_i.legend(loc="upper right")

ax_v_fft.loglog(
    freqs_fft[1:],
    np.maximum(v_tot_fft_mv[1:], 1e-10),
    color="#93c5fd",
    linewidth=0.7,
    label=r"Total voltage $|V_0(f) + \tilde{V}(f)|$ (baseline drift skirt)",
)
ax_v_fft.loglog(
    freqs_fft[1:],
    np.maximum(v_pert_fft_mv[1:], 1e-10),
    color="#fca5a5",
    linewidth=0.6,
    label=r"Perturbation voltage $|\tilde{V}(f)|$ (non-stationarity sidebands)",
)
ax_v_fft.loglog(
    freqs_fft[excited_bins],
    v_pert_fft_mv[excited_bins],
    "o",
    color="#dc2626",
    markersize=5,
    label="Excited odd harmonics",
)
ax_v_fft.set(
    xlabel="Frequency / Hz",
    ylabel=r"$|V(f)|$ / mV",
    xlim=(freqs_fft[1], 1.5 * f_eval[-1]),
    ylim=(1e-8, 20.0),
)
ax_v_fft.grid(True, which="both", alpha=0.3)
ax_v_fft.legend(loc="upper right")

plt.show()
