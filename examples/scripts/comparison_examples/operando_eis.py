import matplotlib.pyplot as plt
import numpy as np
import pybamm

import pybop

"""
Comparison of three EIS linearisation approaches during a 1C constant-current discharge
using the Single Particle Model with Electrolyte (SPMe):

1. Stationary EIS: linearised about the relaxed open-circuit state at the matching SoC
   (zero DC current, uniform concentration profiles).
2. Frozen-state operando EIS (`moving_trajectory=False`): linearised about the
   instantaneous non-equilibrium state reached along the discharge protocol, with the
   Jacobian held constant across all frequencies.
3. Moving-trajectory operando EIS (`moving_trajectory=True`): integrates the
   time-varying linearised DAE along the evolving discharge trajectory for each
   frequency, capturing SoC and concentration drift over low-frequency windows.
"""

# Define SPMe with double-layer capacitance and contact resistance
model = pybamm.lithium_ion.SPMe(
    options={"surface form": "differential", "contact resistance": "true"},
)
parameter_values = pybamm.ParameterValues("Chen2020")
parameter_values["Contact resistance [Ohm]"] = 0.01
initial_soc = 0.9
parameter_values.set_initial_state(initial_soc)

# Simulate the baseline 1C discharge trajectory
experiment = pybamm.Experiment(
    ["Discharge at 1C for 3100 seconds"],
    period="10 seconds",
)
baseline_solution = pybamm.Simulation(
    model, parameter_values=parameter_values, experiment=experiment
).solve()
dataset = pybop.import_pybamm_solution(baseline_solution)

# Select three acquisition points along the discharge (early, mid, and low-SoC knee)
acquisition_indices = [10, 130, 250]  # t = 100 s, 1300 s, 2500 s
f_eval = np.logspace(-2.3, 3, 18)  # ~5 mHz to 1 kHz
n_cycles = 3

# 1. Frozen-state coupled EIS (freezes the Jacobian at each t_i)
frozen_solution = pybop.pybamm.EISSimulator(
    model,
    f_eval=f_eval,
    parameter_values=parameter_values,
    protocol=dataset,
    acquisition_indices=acquisition_indices,
    moving_trajectory=False,
).solve()
z_frozen = frozen_solution["Impedance [Ohm]"].data

# 2. Moving-trajectory operando EIS (integrates the LTV DAE along y_0(t))
moving_solution = pybop.pybamm.EISSimulator(
    model,
    f_eval=f_eval,
    parameter_values=parameter_values,
    protocol=dataset,
    acquisition_indices=acquisition_indices,
    moving_trajectory=True,
    n_cycles=n_cycles,
    steps_per_cycle=48,
).solve()
z_moving = moving_solution["Impedance [Ohm]"].data

# 3. Stationary EIS at the relaxed open-circuit SoC matching each acquisition time
nominal_capacity = parameter_values["Nominal cell capacity [A.h]"]
socs = initial_soc - dataset["Discharge capacity [A.h]"] / nominal_capacity
z_stationary = np.empty((len(acquisition_indices), len(f_eval)), dtype=np.complex128)
for k, idx in enumerate(acquisition_indices):
    stationary_params = parameter_values.copy()
    stationary_params.set_initial_state(float(socs[idx]))
    z_stationary[k] = (
        pybop.pybamm.EISSimulator(
            model, f_eval=f_eval, parameter_values=stationary_params
        )
        .solve()["Impedance [Ohm]"]
        .data
    )

# Figure 1: Baseline discharge voltage with acquisition windows + Nyquist comparison
time = dataset["Time [s]"]
voltage = dataset["Voltage [V]"]
max_window = n_cycles / f_eval[0]

fig1 = plt.figure(figsize=(14, 8), constrained_layout=True)
gs = fig1.add_gridspec(2, len(acquisition_indices), height_ratios=[1.0, 1.5])

ax_v = fig1.add_subplot(gs[0, :])
ax_v.plot(time, voltage, color="#1f2937", linewidth=2, label="1C baseline voltage")
window_colours = ["#2563eb", "#059669", "#dc2626"]
for k, idx in enumerate(acquisition_indices):
    t_start = time[idx]
    t_end = min(t_start + max_window, time[-1])
    ax_v.axvline(t_start, color=window_colours[k], linestyle="--", linewidth=1.5)
    ax_v.axvspan(
        t_start,
        t_end,
        color=window_colours[k],
        alpha=0.15,
        label=f"Window {k + 1}: t = {t_start:.0f}s (SoC = {socs[idx]:.2f})",
    )
ax_v.set_xlabel("Time / s")
ax_v.set_ylabel("Voltage / V")
ax_v.set_title(
    f"Baseline 1C Discharge and Low-Frequency EIS Windows ({f_eval[0] * 1e3:.1f} mHz, {n_cycles} cycles)"
)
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
        z_moving[idx].real * 1e3,
        -z_moving[idx].imag * 1e3,
        "^-",
        color="#dc2626",
        markersize=4,
        label="Moving trajectory",
    )
    ax.set_xlabel(r"$Z_{\mathrm{re}}$ / $\mathrm{m\Omega}$")
    ax.set_ylabel(r"$-Z_{\mathrm{im}}$ / $\mathrm{m\Omega}$")
    ax.set_title(f"t = {time[idx]:.0f} s (SoC = {socs[idx]:.2f})")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    if k == 0:
        ax.legend(loc="upper left")

# Figure 2: Bode plots (at the low-SoC knee) and relative moving-vs-frozen difference
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
knee_k = len(acquisition_indices) - 1
knee_idx = acquisition_indices[knee_k]

for z_spec, label, style, colour in [
    (z_stationary[knee_k], "Stationary (relaxed SoC)", "s--", "#6b7280"),
    (z_frozen[knee_idx], "Frozen trajectory", "o-", "#2563eb"),
    (z_moving[knee_idx], "Moving trajectory", "^-", "#dc2626"),
]:
    axes2[0].semilogx(
        f_eval, np.abs(z_spec) * 1e3, style, color=colour, markersize=4, label=label
    )
    axes2[1].semilogx(
        f_eval,
        -np.angle(z_spec, deg=True),
        style,
        color=colour,
        markersize=4,
        label=label,
    )

axes2[0].set_xlabel("Frequency / Hz")
axes2[0].set_ylabel(r"$|Z|$ / $\mathrm{m\Omega}$")
axes2[0].set_title(
    f"Bode Magnitude at t = {time[knee_idx]:.0f} s (SoC = {socs[knee_idx]:.2f})"
)
axes2[0].grid(True, which="both", alpha=0.3)
axes2[0].legend()

axes2[1].set_xlabel("Frequency / Hz")
axes2[1].set_ylabel(r"$-\arg(Z)$ / deg")
axes2[1].set_title(
    f"Bode Phase at t = {time[knee_idx]:.0f} s (SoC = {socs[knee_idx]:.2f})"
)
axes2[1].grid(True, which="both", alpha=0.3)

for k, idx in enumerate(acquisition_indices):
    rel_diff_pct = 100.0 * np.abs(z_moving[idx] - z_frozen[idx]) / np.abs(z_frozen[idx])
    axes2[2].loglog(
        f_eval,
        rel_diff_pct,
        "o-",
        color=window_colours[k],
        markersize=4,
        label=f"t = {time[idx]:.0f} s (SoC = {socs[idx]:.2f})",
    )
axes2[2].set_xlabel("Frequency / Hz")
axes2[2].set_ylabel(
    r"$|Z_{\mathrm{moving}} - Z_{\mathrm{frozen}}| / |Z_{\mathrm{frozen}}|$ / %"
)
axes2[2].set_title("Relative Drift Between Moving and Frozen Linearisation")
axes2[2].grid(True, which="both", alpha=0.3)
axes2[2].legend()

plt.show()
