import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING

import casadi
import numpy as np
import pybamm
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

if TYPE_CHECKING:
    from pybop.parameters.parameter import Inputs
from pybop.processing.dataset import Dataset
from pybop.pybamm.simulator import Simulator
from pybop.pybamm.utils import SymbolReplacer
from pybop.simulators.base_simulator import BaseSimulator, Solution
from pybop.simulators.failed_solution import FailedSolution


class EISSimulator(BaseSimulator):
    """
    A class to extend a PyBaMM model for EIS, automatically build/rebuild a pybamm.Simulation to obtain
    a built model which can be solved to compute the complex impedance for a given set of frequencies.

    There are two contexts in which this class can be used:
    1. A pybamm model can be built once and then run multiple times with different inputs.
    2. A pybamm model needs to be built and then run for each set of inputs, for example in the case
        where one of the inputs is a geometric parameter which requires a new mesh.

    The logic for (1) and (2) occurs within the composed Simulator and happens automatically.
    To override this logic, the argument `build_every_time` can be set to `True` which will force (2) to
    occur.

    Parameters
    ----------
    model : pybamm.BaseModel
        The PyBaMM model to be used.
    f_eval : list
        The frequencies at which to evaluate the impedance.
    parameter_values : pybamm.ParameterValues, optional
        The parameter values to be used in the model.
    protocol : pybop.Dataset, optional
        A dataset defining a time-domain protocol. If None, stationary EIS is computed about the
        initial state.
    acquisition_indices : array-like, optional
        The indices at which to compute a spectrum, required when a Dataset is passed as the protocol.
    initial_state : dict, optional
        A valid initial state, e.g. `"Initial open-circuit voltage [V]"` or ``"Initial SoC"`.
        Defaults to None, indicating that the existing initial state of charge (for an ECM)
        or initial concentrations (for an EChem model) will be used.
    solver : pybamm.BaseSolver, optional
        The solver to simulate the composed Simulator. If None, uses `pybop.pybamm.RecommendedSolver`.
    geometry : pybamm.Geometry, optional
        The geometry upon which to solve the model.
    submesh_types : dict, optional
        A dictionary of the types of submesh to use on each subdomain.
    var_pts : dict, optional
        A dictionary of the number of points used by each spatial variable.
    spatial_methods : dict, optional
        A dictionary of the types of spatial method to use on each domain (e.g. pybamm.FiniteVolume).
    discretisation_kwargs : dict, optional
        Any keyword arguments to pass to the Discretisation class.
        See :class:`pybamm.Discretisation` for details.
    cache_esoh : bool, optional
        If True, the electrode SOH computation is cached for repeated calls to `pybamm.Simulation.solve`
        (default: True).
    build_every_time : bool, optional
        If True, the model will be rebuilt every evaluation. Otherwise, the need to rebuild will be
        determined automatically.
    remove_voltage_events : bool, optional
        If True, the minimum and maximum voltage events are removed (default: True).
    moving_trajectory : bool, optional
        If True, compute the impedance by integrating the time-varying linearised DAE
        along the baseline trajectory rather than freezing the Jacobian at each
        acquisition state (default: False). Requires a `protocol`.
    perturbation : callable or np.ndarray, optional
        An applied current perturbation [A] for `moving_trajectory=True`, given either
        as a callable `f(t)` or a 1D array of length `len(protocol)`. If None, a
        sinusoidal current perturbation is applied over `n_cycles` periods for each
        frequency in `f_eval` starting at each acquisition time.
    perturbation_amplitude : float, optional
        Amplitude [A] of the per-frequency sinusoidal current perturbation used when
        `moving_trajectory=True` and `perturbation=None` (default: 1e-3).
    n_cycles : int, optional
        Number of oscillation periods simulated per frequency when
        `moving_trajectory=True` (default: 4). When `perturbation=None`, the final
        period is used to extract the complex impedance after initial turn-on
        transients have decayed.
    steps_per_cycle : int, optional
        Number of integration steps per oscillation period in the time-varying linear
        DAE solver (default: 64).
    """

    def __init__(
        self,
        model: pybamm.BaseModel,
        f_eval: np.ndarray | list[float],
        parameter_values: pybamm.ParameterValues | None = None,
        protocol: Dataset | None = None,
        acquisition_indices: np.ndarray | list[float] | None = None,
        initial_state: float | str | None = None,
        solver: pybamm.BaseSolver | None = None,
        geometry: pybamm.Geometry | None = None,
        submesh_types: dict | None = None,
        var_pts: dict | None = None,
        spatial_methods: dict | None = None,
        discretisation_kwargs: dict | None = None,
        cache_esoh: bool = True,
        build_every_time: bool = False,
        remove_voltage_events: bool = True,
        moving_trajectory: bool = False,
        perturbation: Callable[[float | np.ndarray], float | np.ndarray]
        | np.ndarray
        | None = None,
        perturbation_amplitude: float = 1e-3,
        n_cycles: int = 4,
        steps_per_cycle: int = 64,
    ):
        if not moving_trajectory and perturbation is not None:
            raise ValueError(
                "A perturbation can only be passed when moving_trajectory is True."
            )
        if n_cycles < 1:
            raise ValueError("n_cycles must be at least 1.")
        if steps_per_cycle < 8:
            raise ValueError("steps_per_cycle must be at least 8.")
        if perturbation_amplitude <= 0:
            raise ValueError("perturbation_amplitude must be positive.")

        # Locate the times at which to compute a spectrum
        if moving_trajectory:
            if protocol is None:
                raise ValueError(
                    "A protocol is required when moving_trajectory is True."
                )
            if acquisition_indices is None and perturbation is None:
                raise ValueError(
                    "Either acquisition_indices or a perturbation is required when "
                    "moving_trajectory is True."
                )
            if acquisition_indices is None:
                acquisition_indices = [0]
            elif len(acquisition_indices) == 0:
                raise ValueError("acquisition_indices cannot be empty.")
            elif np.min(acquisition_indices) < 0 or np.max(acquisition_indices) >= len(
                protocol
            ):
                raise ValueError(
                    "One or more acquisition_indices is greater than the length of protocol."
                )
            if perturbation is not None and not callable(perturbation):
                perturbation = np.asarray(perturbation, dtype=float)
                if perturbation.ndim != 1 or len(perturbation) != len(protocol):
                    raise ValueError(
                        "An array perturbation must be 1D with the same length as protocol."
                    )
        else:
            if protocol is None and acquisition_indices is not None:
                raise ValueError(
                    "A protocol is required when a list of acquisition_indices is passed."
                )
            elif protocol is not None and acquisition_indices is None:
                warnings.warn(
                    "A protocol was not provided so acquisition_indices will not be used.",
                    stacklevel=2,
                )
                acquisition_indices = None
            elif acquisition_indices is not None and np.max(acquisition_indices) >= len(
                protocol
            ):
                raise ValueError(
                    "One or more acquisition_indices is greater than the length of protocol."
                )
        self._acquisition_indices = acquisition_indices
        self._moving_trajectory = moving_trajectory
        self._perturbation = perturbation
        self._perturbation_amplitude = float(perturbation_amplitude)
        self._n_cycles = int(n_cycles)
        self._steps_per_cycle = int(steps_per_cycle)
        self._discontinuities = (
            protocol.get_discontinuities() if isinstance(protocol, Dataset) else None
        )

        # Set-up model for EIS
        self._f_eval = f_eval
        model = self.set_up_for_eis(model)
        parameter_values = (
            parameter_values.copy()
            if parameter_values is not None
            else model.default_parameter_values
        )
        parameter_values["Current function [A]"] = 0

        super().__init__(parameters=parameter_values)

        # Set up a simulation. When a protocol is given, the Simulator overwrites the
        # "Current function [A]" and sets t_interp to the domain data, so the entries of
        # the solution align with the rows of the dataset.
        self._simulator = Simulator(
            model,
            parameter_values=parameter_values,
            protocol=protocol,
            initial_state=initial_state,
            solver=solver,
            geometry=geometry,
            submesh_types=submesh_types,
            var_pts=var_pts,
            spatial_methods=spatial_methods,
            discretisation_kwargs=discretisation_kwargs,
            cache_esoh=cache_esoh,
            build_every_time=build_every_time,
            remove_voltage_events=remove_voltage_events,
        )
        self.debug_mode = False

        # Initialise
        self.M = None
        self.b = None
        self._diff_indices = None
        self._alg_indices = None

        v_scale = getattr(model.variables["Voltage [V]"], "scale", 1)
        i_scale = getattr(model.variables["Current [A]"], "scale", 1)
        self._v_scale = float(self.parameter_values.evaluate(v_scale))
        self._i_scale = float(self.parameter_values.evaluate(i_scale))
        self._z_scale = self.parameter_values.evaluate(v_scale / i_scale)

        # Set up solution method
        if self._moving_trajectory:
            self._solve = self._simulate_moving_trajectory
        elif self._acquisition_indices is None:
            self._solve = self._simulate_stationary
        else:
            self._solve = self._simulate_with_protocol

    def set_output_variables(self, target: list[str]) -> None:
        """
        Deliberately a no-op. Restricting the solver to a list of output variables stops
        PyBaMM from returning the state vector, which is required to linearise the model
        about the state at each acquisition time.
        """
        return None

    def _set_up_matrices(self, inputs: "Inputs") -> None:
        """
        Set up the solver and the parts of the linear system that do not depend on the
        operating point. Called once, unless the model has to be rebuilt.
        """
        built_model = self.simulation.built_model
        # Sort so the compiled functions expect the same order that
        # BaseSolver._set_up_model_inputs() will use if the time-domain simulation
        # recompiles them in _simulate_with_protocol(). _jacobian() stacks sorted to match.
        self.simulation.solver.set_up(
            built_model,
            inputs={k: inputs[k] for k in sorted(inputs)} if inputs else inputs,
        )

        self.M = csc_matrix(built_model.mass_matrix.entries)
        row_nnz = np.diff(self.M.tocsr().indptr)
        self._diff_indices = np.flatnonzero(row_nnz > 0)
        self._alg_indices = np.flatnonzero(row_nnz == 0)

        # Add forcing to the RHS on the current density
        self.b = np.zeros((self.M.shape[0], 1))
        self.b[-1] = -1

    def _jacobian(self, t: float, y: np.ndarray, inputs: "Inputs") -> csc_matrix:
        """Evaluate the Jacobian of the built model about the state y at time t."""
        built_model = self.simulation.built_model

        # Stacked in sorted order to match _set_up_matrices() and pybamm's
        # BaseSolver._set_up_model_inputs() convention.
        casadi_inputs = (
            casadi.vertcat(*[inputs[name] for name in sorted(inputs)])
            if inputs is not None and built_model.convert_to_format == "casadi"
            else inputs or []
        )
        jac = built_model.jac_rhs_algebraic_eval(t, y, casadi_inputs).sparse()
        return csc_matrix(jac)

    def set_up_for_eis(self, model: pybamm.BaseModel) -> pybamm.BaseModel:
        """
        Set up the model for electrochemical impedance spectroscopy (EIS) simulations.
        This method adds the necessary algebraic equations and variables to the model.
        Originally developed by pybamm-eis: https://github.com/pybamm-team/pybamm-eis

        Parameters
        ----------
        model : pybamm.BaseModel
            The PyBaMM model to be used for EIS simulations.

        Returns
        -------
        pybamm.BaseModel
            The modified model ready for EIS simulations.

        Raises
        ------
        ValueError
            If the model is missing required variables.
        """
        # Verify model has required variables
        required_vars = ["Voltage [V]", "Current [A]"]
        for var in required_vars:
            if var not in model.variables:
                raise ValueError(
                    f"Model must contain variable '{var}' for EIS simulation"
                )

        V_cell = pybamm.Variable("Voltage variable [V]")
        model.variables["Voltage variable [V]"] = V_cell
        V = model.variables["Voltage [V]"]

        # Add algebraic equation for the voltage
        model.algebraic[V_cell] = V_cell - V
        model.initial_conditions[V_cell] = model.param.ocv_init

        # Create the FunctionControl submodel and extract variables
        external_circuit_variables = pybamm.external_circuit.FunctionControl(
            model.param,
            external_circuit_function=None,
            options=model.options,
            control="algebraic",
        ).get_fundamental_variables()

        # Define the variables to replace
        symbol_replacement_map = {}
        for name, variable in external_circuit_variables.items():
            if name in model.variables.keys():
                symbol_replacement_map[model.variables[name]] = variable

        # Don't replace initial conditions, as these should not contain
        # variable objects
        replacer = SymbolReplacer(
            symbol_replacement_map, process_initial_conditions=False
        )
        replacer.process_model(model, inplace=True)

        # Add an algebraic equation for the current density variable
        # External circuit submodels are always equations on the current
        I_cell = model.variables["Current variable [A]"]
        I = model.variables["Current [A]"]
        I_applied = pybamm.FunctionParameter(
            "Current function [A]", {"Time [s]": pybamm.t}
        )
        model.algebraic[I_cell] = I - I_applied
        model.initial_conditions[I_cell] = 0

        return model

    def _model_rebuild(self, inputs: "Inputs") -> None:
        """
        Rebuild the EIS model if required, and set up the operating-point-independent
        matrices. Mirroring the Simulator, the model and these matrices are set up once
        unless a rebuild is required on every evaluation.
        """
        if self._simulator.requires_model_rebuild:
            self.parameter_values.update(inputs)
            self._simulator.create_simulation()
            self.simulation.build(initial_soc=self._simulator.initial_state)
            self._set_up_matrices(inputs=inputs)
        elif self.M is None:
            self._set_up_matrices(inputs=inputs)

    def solve(
        self,
        inputs: "Inputs | list[Inputs] | None" = None,
        calculate_sensitivities: bool = False,
    ) -> Solution | list[Solution]:
        """
        Run the EIS simulation for one or more sets of inputs and return the result(s).

        Parameters
        ----------
        inputs : Inputs | list[Inputs], optional
            Input parameters (default: None).
        calculate_sensitivities : bool
            Whether to also return the sensitivities (default: False).
            Currently not implemented for EIS.

        Returns
        -------
        Solution | list[Solution]
            Complex impedance results.
        """
        if calculate_sensitivities:
            warnings.warn(
                "Sensitivity calculation not implemented for EIS simulations",
                stacklevel=2,
            )

        if not isinstance(inputs, list):
            return self._catch_errors([inputs])[0]

        return self._catch_errors(inputs)

    def solve_batch(
        self, inputs: "list[Inputs]" = None, calculate_sensitivities: bool = False
    ) -> list[Solution | FailedSolution]:
        """
        Run the EIS simulation for each set of inputs and return dict-like results.

        Parameters
        ----------
        inputs : list[Inputs]
            A list of input parameters.
        calculate_sensitivities : bool
            Whether to calculate sensitivities (default: False).
            Currently not implemented for EIS.

        Returns
        -------
        list[Solution]
            A list of len(inputs) containing the complex impedance results.
        """
        if calculate_sensitivities:
            warnings.warn(
                "Sensitivity calculation not implemented for EIS simulations",
                stacklevel=2,
            )

        # The underlying solve method is one of two methods set during initialisation
        return self._catch_errors(inputs)

    def _catch_errors(self, inputs: "list[Inputs]") -> list[Solution | FailedSolution]:
        if not self.debug_mode:
            simulations = []
            for x in inputs:
                try:
                    simulations.append(self._solve(x))
                except (ZeroDivisionError, RuntimeError, ValueError) as e:
                    simulations.append(self.get_failed_solution(e))
            return simulations

        simulations = []
        for x in inputs:
            simulations.append(self._solve(x))
        return simulations

    def _simulate_stationary(self, inputs: "Inputs") -> Solution:
        """
        Run the EIS simulation to calculate impedance at all specified frequencies.
        For a stationary simulation, one spectrum is computed about the initial state.

        Parameters
        ----------
        inputs : Inputs
            Input parameters.

        Returns
        -------
        Solution
            Complex impedance results.
        """
        # Rebuild the model only if necessary, then set up the constant matrices
        self._model_rebuild(inputs)

        y0 = self.simulation.built_model.concatenated_initial_conditions.evaluate(
            0, inputs=inputs
        )
        zs = self._calculate_impedance(self._jacobian(0, y0, inputs))

        solution = Solution(inputs)
        solution.set_solution_variable("Impedance [Ohm]", data=zs)
        return solution

    def _simulate_with_protocol(self, inputs: "Inputs") -> Solution:
        """
        Run the EIS simulation to calculate impedance at all specified frequencies.
        When coupled to a protocol, the time-domain trajectory is solved once and then
        a spectrum is computed by linearising about the state at each acquisition time.

        Parameters
        ----------
        inputs : Inputs
            Input parameters.

        Returns
        -------
        Solution
            Complex impedance results, and also the time-domain variables when coupled
            to a protocol.
        """
        protocol_solution = self._simulator.solve(inputs)
        if isinstance(protocol_solution, FailedSolution):
            raise ValueError("The time-domain simulation failed.")

        t, y = protocol_solution.t, protocol_solution.y
        if self._acquisition_indices[-1] >= len(t):
            raise ValueError(
                "The time-domain simulation terminated before the last EIS time."
            )

        # Rebuild the model only if necessary, then set up the constant matrices
        # Note that this must be after any time-domain solve, which discards the
        # simulation when the model has to be rebuilt for every set of inputs
        self._model_rebuild(inputs)

        # Evaluate the impedance at the acquisition times only
        zs = np.empty((len(t), len(self._f_eval)), dtype=np.complex128)
        zs[:] = np.nan
        for i in self._acquisition_indices:
            y_i = np.asarray(y[:, i]).reshape(-1, 1)
            if np.abs(y_i[-1]) > 1e-10:
                warnings.warn(
                    f"The current is not zero at time t={t[i]} s, meaning the "
                    "impedance is linearised about a non-stationary operating point.",
                    stacklevel=2,
                )
            zs[i, :] = self._calculate_impedance(self._jacobian(t[i], y_i, inputs))

        solution = Solution(inputs)
        solution.set_solution_variable("Time [s]", data=t)
        solution.set_solution_variable(
            "Current [A]", data=protocol_solution["Current [A]"].data
        )
        solution.set_solution_variable(
            "Voltage [V]", data=protocol_solution["Voltage [V]"].data
        )
        solution.set_solution_variable("Impedance [Ohm]", data=zs)
        return solution

    def _calculate_impedance(self, jac: csc_matrix) -> np.ndarray:
        """
        Calculate the impedance at every frequency for a given Jacobian.

        This method computes the system matrix, solves the linear system, and calculates
        the impedance based on the solution.

        Parameters
        ----------
        jac : csc_matrix
            The Jacobian of the built model about the operating point.

        Returns
        -------
        np.ndarray
            An array of complex impedance values.
        """
        zs = np.zeros_like(self._f_eval, dtype=np.complex128)
        for i, frequency in enumerate(self._f_eval):
            # Compute the system matrix
            A = 1.0j * 2 * np.pi * frequency * self.M - jac

            # Solve the system
            x = spsolve(A, self.b)

            # Calculate the impedance (voltage / current)
            zs[i] = -x[-2] / x[-1]

        return zs * self._z_scale

    def _simulate_moving_trajectory(self, inputs: "Inputs") -> Solution:
        """
        Run the EIS simulation along a moving time-domain trajectory without freezing
        the operating point.

        The baseline nonlinear protocol is solved first to obtain the state trajectory
        y_0(t). A time-varying linear DAE, obtained by evaluating the Jacobian along
        y_0(t), is then integrated in time under an applied current perturbation while
        enforcing the algebraic constraints at every stage.

        Parameters
        ----------
        inputs : Inputs
            Input parameters.

        Returns
        -------
        Solution
            Complex impedance results and baseline time-domain variables, plus the
            perturbation current and voltage trajectories when a continuous custom
            perturbation is supplied.
        """
        protocol_solution = self._simulator.solve(inputs)
        if isinstance(protocol_solution, FailedSolution):
            raise ValueError("The time-domain simulation failed.")

        t = protocol_solution.t
        t_traj = np.asarray(t, dtype=float).ravel()
        y_traj = np.hstack(
            [np.asarray(y_seg, dtype=float) for y_seg in protocol_solution.all_ys]
        )
        if np.max(self._acquisition_indices) >= len(t_traj):
            raise ValueError(
                "The time-domain simulation terminated before the last EIS time."
            )

        # Rebuild the model only if necessary, then set up the constant matrices.
        # As in _simulate_with_protocol, this must come after the time-domain solve.
        self._model_rebuild(inputs)

        if self._perturbation is None:
            zs = self._simulate_per_frequency_windows(t_traj, y_traj, inputs)
            pert_current = None
            pert_voltage = None
        else:
            zs, pert_current, pert_voltage = self._simulate_custom_perturbation(
                t_traj, y_traj, inputs
            )

        solution = Solution(inputs)
        solution.set_solution_variable("Time [s]", data=t)
        solution.set_solution_variable(
            "Current [A]", data=protocol_solution["Current [A]"].data
        )
        solution.set_solution_variable(
            "Voltage [V]", data=protocol_solution["Voltage [V]"].data
        )
        solution.set_solution_variable("Impedance [Ohm]", data=zs)
        if pert_current is not None:
            solution.set_solution_variable(
                "Perturbation current [A]", data=pert_current
            )
            solution.set_solution_variable(
                "Perturbation voltage [V]", data=pert_voltage
            )
        return solution

    def _simulate_per_frequency_windows(
        self, t_traj: np.ndarray, y_traj: np.ndarray, inputs: "Inputs"
    ) -> np.ndarray:
        """
        Integrate the time-varying linearised DAE under a single-frequency sinusoidal
        current perturbation over `n_cycles` periods starting at each acquisition time,
        and compute the impedance from the final period.
        """
        frequencies = np.asarray(self._f_eval, dtype=float)
        zs = np.empty((len(t_traj), len(frequencies)), dtype=np.complex128)
        zs[:] = np.nan

        warned_beyond_end = False
        t_end_proto = float(t_traj[-1])
        end_tol = 1e-12 * max(1.0, abs(t_end_proto))

        for idx in self._acquisition_indices:
            t_start = float(t_traj[idx])
            for f_idx, frequency in enumerate(frequencies):
                period = 1.0 / frequency
                t_end = t_start + self._n_cycles * period
                if t_end > t_end_proto + end_tol and not warned_beyond_end:
                    warnings.warn(
                        f"The EIS window starting at t={t_start:g} s for f={frequency:g} Hz "
                        f"extends beyond the end of the protocol (t={t_end_proto:g} s); "
                        "holding the final protocol state after the protocol ends.",
                        stacklevel=2,
                    )
                    warned_beyond_end = True

                n_total_steps = self._n_cycles * self._steps_per_cycle
                t_osc = np.linspace(t_start, t_end, n_total_steps + 1)
                t_meas = t_osc[-self._steps_per_cycle - 1 : -1]

                t_grid = t_osc
                if self._discontinuities is not None:
                    in_window = self._discontinuities[
                        (self._discontinuities > t_start)
                        & (self._discontinuities < t_end)
                    ]
                    if len(in_window) > 0:
                        tol = 1e-7 * (period / self._steps_per_cycle)
                        min_dist = np.min(
                            np.abs(in_window[:, None] - t_osc[None, :]), axis=1
                        )
                        extra = in_window[min_dist > tol]
                        if len(extra) > 0:
                            t_grid = np.union1d(t_osc, extra)
                meas_indices = np.searchsorted(t_grid, t_meas)

                omega = 2.0 * np.pi * frequency
                amplitude = self._perturbation_amplitude

                def u_sine(
                    t_val: float,
                    om: float = omega,
                    t0: float = t_start,
                    amp: float = amplitude,
                ) -> float:
                    return amp * float(np.sin(om * (t_val - t0)))

                dy = self._integrate_ltv_dae(t_grid, t_traj, y_traj, u_sine, inputs)
                dy_meas = dy[:, meas_indices]

                phase = np.exp(-1.0j * omega * (t_meas - t_meas[0]))
                v_hat = np.dot(dy_meas[-2, :], phase) / len(t_meas)
                i_hat = np.dot(dy_meas[-1, :], phase) / len(t_meas)
                zs[idx, f_idx] = (-v_hat / i_hat) * self._z_scale

        return zs

    def _simulate_custom_perturbation(
        self, t_traj: np.ndarray, y_traj: np.ndarray, inputs: "Inputs"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Integrate the time-varying linearised DAE once across the protocol under a
        user-supplied current perturbation (such as a single sine or multisine) and
        extract both the time-domain perturbation response and windowed impedances.
        """
        frequencies = np.asarray(self._f_eval, dtype=float)
        is_callable_pert = callable(self._perturbation)

        if is_callable_pert:
            pert_fn = self._perturbation

            def u_func(t_val: float) -> float:
                return float(np.asarray(pert_fn(t_val)).item())

            if len(frequencies) > 0 and t_traj[-1] > t_traj[0]:
                f_max = float(np.max(frequencies))
                dt_target = 1.0 / (self._steps_per_cycle * f_max)
                total_span = float(t_traj[-1] - t_traj[0])
                max_substeps = 200_000
                if total_span / dt_target > max_substeps:
                    dt_target = total_span / max_substeps
                    warnings.warn(
                        f"Continuous perturbation integration capped at {max_substeps} "
                        f"steps (dt={dt_target:g} s). Consider lowering max(f_eval) or "
                        "shortening the protocol window.",
                        stacklevel=2,
                    )
                segments = []
                proto_indices = np.empty(len(t_traj), dtype=int)
                cursor = 0
                for k in range(len(t_traj) - 1):
                    proto_indices[k] = cursor
                    dt_k = float(t_traj[k + 1] - t_traj[k])
                    n_sub = max(1, int(np.ceil(dt_k / dt_target)))
                    segments.append(
                        np.linspace(t_traj[k], t_traj[k + 1], n_sub + 1)[:-1]
                    )
                    cursor += n_sub
                proto_indices[-1] = cursor
                segments.append(np.array([t_traj[-1]], dtype=float))
                t_grid = np.concatenate(segments)
            else:
                t_grid = t_traj
                proto_indices = np.arange(len(t_traj))
        else:
            pert_arr = self._perturbation

            def u_func(t_val: float) -> float:
                if t_val <= t_traj[0]:
                    return float(pert_arr[0])
                if t_val >= t_traj[-1]:
                    return float(pert_arr[-1])
                k = int(np.searchsorted(t_traj, t_val, side="right")) - 1
                k = min(max(k, 0), len(t_traj) - 2)
                dt_k = t_traj[k + 1] - t_traj[k]
                if dt_k <= 0.0:
                    return float(pert_arr[k + 1])
                alpha = (t_val - t_traj[k]) / dt_k
                return float((1.0 - alpha) * pert_arr[k] + alpha * pert_arr[k + 1])

            t_grid = t_traj
            proto_indices = np.arange(len(t_traj))

        dy_grid = self._integrate_ltv_dae(t_grid, t_traj, y_traj, u_func, inputs)
        pert_current = self._i_scale * dy_grid[-1, proto_indices]
        pert_voltage = self._v_scale * dy_grid[-2, proto_indices]

        zs = np.empty((len(t_traj), len(frequencies)), dtype=np.complex128)
        zs[:] = np.nan
        if len(frequencies) == 0:
            return zs, pert_current, pert_voltage

        acq_list = list(self._acquisition_indices)
        f_min = float(np.min(frequencies))
        for pos, idx in enumerate(acq_list):
            t_w_start = float(t_traj[idx])
            if len(acq_list) == 1 and idx == 0:
                t_w_end = float(t_traj[-1])
            else:
                next_bound = (
                    float(t_traj[acq_list[pos + 1]])
                    if pos + 1 < len(acq_list) and t_traj[acq_list[pos + 1]] > t_w_start
                    else float(t_traj[-1])
                )
                t_w_end = min(t_w_start + self._n_cycles / f_min, next_bound)

            duration = t_w_end - t_w_start
            n_avail = int(np.floor(duration * f_min + 1e-12))
            n_settle = min(n_avail - 1, self._n_cycles - 1) if n_avail >= 2 else 0
            t_meas_start = t_w_start + n_settle / f_min

            mask = (t_grid >= t_meas_start - 1e-12) & (t_grid <= t_w_end + 1e-12)
            zs[idx, :] = self._extract_harmonic_impedance(
                t_grid[mask],
                dy_grid[:, mask],
                frequencies,
                check_nyquist=not is_callable_pert,
            )

        return zs, pert_current, pert_voltage

    def _integrate_ltv_dae(
        self,
        t_grid: np.ndarray,
        t_traj: np.ndarray,
        y_traj: np.ndarray,
        u_func: Callable[[float], float],
        inputs: "Inputs",
    ) -> np.ndarray:
        """
        Integrate the time-varying linear semi-explicit index-1 DAE

            M * d(delta_y)/dt = J(t, y_0(t)) * delta_y + (b / i_scale) * u(t)

        on `t_grid` using the two-stage, second-order, L-stable TR-BDF2 scheme, where
        `u(t)` is the applied current perturbation in Amperes.

        Because the algebraic rows of `M` are identically zero, zeroing the algebraic
        components of the stage derivative from `t_n` ensures that Stage 1 (trapezoidal)
        and Stage 2 (BDF2) both enforce the linearised algebraic constraints directly at
        every stage time without algebraic drift.
        """
        n_states = self.M.shape[0]
        n_pts = len(t_grid)
        dy = np.zeros((n_states, n_pts), dtype=float)

        gamma = 2.0 - np.sqrt(2.0)
        d_coeff = 0.5 * gamma
        c2 = 1.0 / (gamma * (2.0 - gamma))
        c1 = ((1.0 - gamma) ** 2) / (gamma * (2.0 - gamma))

        # PyBaMM scales the current algebraic residual by 1 / i_scale, so a physical
        # current perturbation u(t) [A] enters with forcing vector b / i_scale.
        b_vec = self.b[:, 0] / self._i_scale
        alg = self._alg_indices

        t_n = float(t_grid[0])
        y0_n = self._evaluate_trajectory_state(t_n, t_traj, y_traj)
        jac_n = self._jacobian(t_n, y0_n, inputs)
        u_n = u_func(t_n)
        x_n = self._consistent_initial_perturbation(jac_n, u_n)
        dy[:, 0] = x_n

        for step in range(n_pts - 1):
            t_next = float(t_grid[step + 1])
            h = t_next - t_n
            if h <= 0.0:
                dy[:, step + 1] = x_n
                continue

            h_d = h * d_coeff
            t_gamma = t_n + gamma * h

            # Differential stage contribution at t_n; algebraic rows are zero on the
            # constraint manifold so Stage 1 enforces the algebraic equations at t_gamma.
            r_n = jac_n @ x_n + b_vec * u_n
            r_n[alg] = 0.0

            # Stage 1: trapezoidal step from t_n to t_gamma
            y0_gamma = self._evaluate_trajectory_state(t_gamma, t_traj, y_traj)
            jac_gamma = self._jacobian(t_gamma, y0_gamma, inputs)
            u_gamma = u_func(t_gamma)
            rhs_gamma = self.M @ x_n + h_d * (r_n + b_vec * u_gamma)
            x_gamma = spsolve(self.M - h_d * jac_gamma, rhs_gamma)

            # Stage 2: stiffly-accurate BDF2 step to t_next (reused as FSAL at next step)
            y0_next = self._evaluate_trajectory_state(t_next, t_traj, y_traj)
            jac_next = self._jacobian(t_next, y0_next, inputs)
            u_next = u_func(t_next)
            rhs_next = self.M @ (c2 * x_gamma - c1 * x_n) + h_d * (b_vec * u_next)
            x_next = spsolve(self.M - h_d * jac_next, rhs_next)

            dy[:, step + 1] = x_next
            t_n = t_next
            x_n = x_next
            jac_n = jac_next
            u_n = u_next

        return dy

    def _consistent_initial_perturbation(
        self, jac_0: csc_matrix, u_0: float
    ) -> np.ndarray:
        """
        Compute a consistent initial state perturbation at the start of an excitation
        window, with zero differential state perturbation and algebraic states solving
        `J_ad * delta_y_d + J_aa * delta_y_a + (b_a / i_scale) * u(t_0) = 0`.
        """
        dy0 = np.zeros(self.M.shape[0], dtype=float)
        if u_0 == 0.0 or len(self._alg_indices) == 0:
            return dy0

        alg = self._alg_indices
        j_aa = jac_0[alg, :][:, alg].tocsc()
        rhs_a = -(self.b[alg, 0] / self._i_scale) * u_0
        dy0[alg] = spsolve(j_aa, rhs_a)
        return dy0

    @staticmethod
    def _evaluate_trajectory_state(
        t_eval: float, t_traj: np.ndarray, y_traj: np.ndarray
    ) -> np.ndarray:
        """
        Evaluate the baseline state trajectory `y_0(t)` at time `t_eval` by piecewise
        linear interpolation, clamping to the endpoint states outside `[t_traj[0], t_traj[-1]]`.
        """
        if t_eval <= t_traj[0]:
            return np.asarray(y_traj[:, 0]).reshape(-1, 1)
        if t_eval >= t_traj[-1]:
            return np.asarray(y_traj[:, -1]).reshape(-1, 1)

        idx = int(np.searchsorted(t_traj, t_eval, side="right")) - 1
        idx = min(max(idx, 0), len(t_traj) - 2)
        dt = t_traj[idx + 1] - t_traj[idx]
        if dt <= 0.0:
            return np.asarray(y_traj[:, idx + 1]).reshape(-1, 1)

        alpha = (t_eval - t_traj[idx]) / dt
        y_interp = (1.0 - alpha) * y_traj[:, idx] + alpha * y_traj[:, idx + 1]
        return np.asarray(y_interp).reshape(-1, 1)

    def _extract_harmonic_impedance(
        self,
        t_window: np.ndarray,
        dy_window: np.ndarray,
        frequencies: np.ndarray,
        check_nyquist: bool = False,
    ) -> np.ndarray:
        """
        Estimate the complex impedance at `frequencies` from a time-domain perturbation
        window by least-squares harmonic projection. Unexcited frequencies (or
        frequencies at or above the Nyquist rate of a discrete perturbation array) are
        assigned NaN.
        """
        n_freqs = len(frequencies)
        z_window = np.full(n_freqs, np.nan + 0.0j, dtype=np.complex128)
        n_samples = len(t_window)
        if n_samples < 3:
            return z_window

        tau = t_window - t_window[0]
        vi_data = np.column_stack((dy_window[-2, :], dy_window[-1, :]))
        i_scale_tol = 1e-12 * max(1.0, float(np.max(np.abs(dy_window[-1, :]))))

        valid_mask = np.ones(n_freqs, dtype=bool)
        if check_nyquist and n_samples > 1:
            median_dt = float(np.median(np.diff(t_window)))
            if median_dt > 0.0:
                valid_mask = frequencies < (0.5 / median_dt)

        active_indices = np.flatnonzero(valid_mask)
        if len(active_indices) == 0:
            return z_window

        if n_samples >= 2 * len(active_indices) + 1:
            design = np.ones((n_samples, 2 * len(active_indices) + 1), dtype=float)
            for col_idx, f_idx in enumerate(active_indices):
                angle = 2.0 * np.pi * frequencies[f_idx] * tau
                design[:, 2 * col_idx + 1] = np.cos(angle)
                design[:, 2 * col_idx + 2] = np.sin(angle)
            coeffs, _, _, _ = np.linalg.lstsq(design, vi_data, rcond=None)
            for col_idx, f_idx in enumerate(active_indices):
                v_phasor = (
                    coeffs[2 * col_idx + 1, 0] - 1.0j * coeffs[2 * col_idx + 2, 0]
                )
                i_phasor = (
                    coeffs[2 * col_idx + 1, 1] - 1.0j * coeffs[2 * col_idx + 2, 1]
                )
                if abs(i_phasor) > i_scale_tol:
                    z_window[f_idx] = (-v_phasor / i_phasor) * self._z_scale
        else:
            for f_idx in active_indices:
                angle = 2.0 * np.pi * frequencies[f_idx] * tau
                design = np.column_stack(
                    (np.ones(n_samples), np.cos(angle), np.sin(angle))
                )
                coeffs, _, _, _ = np.linalg.lstsq(design, vi_data, rcond=None)
                v_phasor = coeffs[1, 0] - 1.0j * coeffs[2, 0]
                i_phasor = coeffs[1, 1] - 1.0j * coeffs[2, 1]
                if abs(i_phasor) > i_scale_tol:
                    z_window[f_idx] = (-v_phasor / i_phasor) * self._z_scale

        return z_window

    @property
    def simulation(self):
        return self._simulator._simulation  # noqa: SLF001

    @property
    def parameter_values(self):
        return self._simulator.parameter_values

    @property
    def input_parameter_names(self) -> list[str]:
        return self._simulator.input_parameter_names

    @property
    def default_variables(self) -> list[str]:
        variables = ["Impedance [Ohm]"]
        if self._acquisition_indices is not None and len(self._acquisition_indices) > 0:
            variables.extend(self._simulator.default_variables)
        if self._moving_trajectory and self._perturbation is not None:
            variables.extend(["Perturbation current [A]", "Perturbation voltage [V]"])
        return variables

    @property
    def acquisition_indices(self):
        return self._acquisition_indices

    @property
    def moving_trajectory(self) -> bool:
        return self._moving_trajectory

    @property
    def has_sensitivities(self) -> bool:
        return False

    @property
    def debug_mode(self) -> bool:
        return self._debug_mode

    @debug_mode.setter
    def debug_mode(self, value: bool):
        self._debug_mode = value
        self._simulator.debug_mode = value
