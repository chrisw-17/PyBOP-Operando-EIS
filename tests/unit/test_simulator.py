from copy import copy

import numpy as np
import pybamm
import pytest

import pybop
from pybop.simulators.base_simulator import BaseSimulator


class TestSimulator:
    """
    A class to test the BaseSimulator class.
    """

    pytestmark = pytest.mark.unit

    def test_parameter_errors_constructor(self):
        params = {
            "Negative particle radius [m]": pybop.Parameter(
                pybop.Gaussian(2e-05, 1e-6, truncated_at=[1e-6, 5e-5])
            ),
            "Positive particle radius [m]": pybop.Parameter(
                pybop.Gaussian(0.5e-05, 1e-6, truncated_at=[1e-6, 5e-5])
            ),
        }

        simulator = BaseSimulator(copy(params))
        for key in params.keys():
            assert simulator.parameters[key] is params[key]
        # Check that pybop.Parameter objects are removed from the dictionary
        simulator = BaseSimulator(params)
        for key in params.keys():
            assert params[key] == "[input]"

        params = {
            "Negative particle radius [m]": (
                pybop.Gaussian(2e-05, 0.1e-5, truncated_at=[1e-6, 5e-5])
            ),
            "Positive particle radius [m]": (
                pybop.Gaussian(0.5e-05, 0.1e-5, truncated_at=[1e-6, 5e-5])
            ),
        }

        simulator = BaseSimulator(copy(params))
        assert len(simulator.parameters) == 0

        params = [
            pybop.Parameter(pybop.Gaussian(2e-05, 1e-6, truncated_at=[1e-6, 5e-5])),
            pybop.Parameter(pybop.Gaussian(2e-05, 1e-6, truncated_at=[1e-6, 5e-5])),
        ]

        with pytest.raises(
            TypeError,
            match="Parameters must be a dictionary of pybop.Parameter objects or a pybop.Parameters object.",
        ):
            BaseSimulator(params)

        out = simulator.set_output_variables(None)
        assert (
            out is NotImplementedError
        )  # raising an error in BaseSimulator breaks Problem.set_target

        with pytest.raises(NotImplementedError):
            simulator.get_failed_solution("error")


class TestFailedSolution:
    """
    A class to test the FailedSolution class.
    """

    pytestmark = pytest.mark.unit

    def test_failed_solution(self):
        failed_solution = pybop.FailedSolution(
            ["Variable name"], ["Parameter name"], reason="Reason"
        )
        solution = failed_solution.copy()
        assert solution.variable_names == ["Variable name"]
        assert solution.parameter_names == ["Parameter name"]
        assert solution.reason == "Reason"

        assert solution.save() is None


class TestPybammSimulator:
    """
    A class to test the pybamm.Simulator class.
    """

    pytestmark = pytest.mark.unit

    @pytest.fixture
    def model(self):
        return pybamm.lithium_ion.SPM()

    @pytest.fixture
    def experiment(self):
        return pybamm.Experiment(["Discharge at 1C for 5 minutes"])

    def test_simulator_solve(self, model, experiment):
        # Test the different types of protocol
        simulator = pybop.pybamm.Simulator(model, protocol=None)
        simulator.debug_mode = True
        with pytest.raises(pybamm.SolverError):
            simulator.solve()

        solution = pybop.pybamm.Simulator(model, protocol=experiment).solve()
        assert isinstance(solution, pybamm.Solution)
        dataset = pybop.import_pybamm_solution(solution)

        for protocol in [
            dataset,
            dataset["Time [s]"],
            (dataset["Time [s]"][[0, -1]], dataset["Time [s]"]),
        ]:
            solution = pybop.pybamm.Simulator(model, protocol=protocol).solve()
            assert isinstance(solution, pybamm.Solution)
            np.testing.assert_allclose(solution["Time [s]"].data, dataset["Time [s]"])

    def test_set_output_variables(self):
        model = pybamm.lithium_ion.SPM()
        simulator = pybop.pybamm.Simulator(model)

        with pytest.raises(
            ValueError, match="Not a variable is not a variable in the model."
        ):
            simulator.set_output_variables(["Not a variable"])

        simulator.set_output_variables(value=None)
        assert simulator.output_variables is None

        # Check that a FailedSolution with no output variables contains the default variables
        solution = simulator.solve()
        assert isinstance(solution, pybop.FailedSolution)
        assert isinstance(simulator.default_variables, list)
        for var in simulator.default_variables:
            assert var in solution.variable_names

        simulator.set_output_variables(["Voltage [V]"])
        assert simulator.default_variables == ["Voltage [V]"]

    def test_remove_voltage_events(self, model):
        simulator = pybop.pybamm.Simulator(model, remove_voltage_events=False)
        assert "Maximum voltage [V]" in [e.name for e in simulator.model.events]

        simulator = pybop.pybamm.Simulator(model, remove_voltage_events=True)
        assert "Maximum voltage [V]" not in [e.name for e in simulator.model.events]


class TestCoupledEISSimulator:
    """
    A class to test the pybamm.EISSimulator class when coupled to a protocol.
    """

    pytestmark = pytest.mark.unit

    @pytest.fixture
    def model(self):
        return pybamm.lithium_ion.SPM(options={"surface form": "differential"})

    @pytest.fixture
    def parameter_values(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.set_initial_state(0.9)
        return parameter_values

    @pytest.fixture
    def frequencies(self):
        return np.logspace(-1, 3, 4)

    @pytest.fixture
    def acquisitions(self):
        """The rows at which a spectrum is acquired: one at the start, one at rest."""
        return [0, 40]

    @pytest.fixture
    def dataset(self):
        time = np.arange(0, 601, 10.0)
        return pybop.Dataset(
            {
                "Time [s]": time,
                "Current [A]": np.zeros_like(time),
                "Voltage [V]": np.zeros_like(time),
            }
        )

    def test_simulator_solve(self, model, dataset, acquisitions, frequencies):
        simulator = pybop.pybamm.EISSimulator(
            model,
            protocol=dataset,
            acquisition_indices=acquisitions,
            f_eval=frequencies,
        )
        assert "Impedance [Ohm]" in simulator.default_variables

        simulator.debug_mode = True
        solution = simulator.solve()
        assert isinstance(solution, pybop.Solution | pybop.FailedSolution)
        assert "Impedance [Ohm]" in solution.variable_names

    def test_output_shape_and_zero_padding(
        self, model, parameter_values, dataset, acquisitions, frequencies
    ):
        simulator = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            protocol=dataset,
            acquisition_indices=acquisitions,
            f_eval=frequencies,
        )
        solution = simulator.solve()

        n_time = len(dataset["Time [s]"])
        for name in solution.variable_names:
            data = solution[name].data
            assert len(data) == n_time
            # Check the number of non-NaN values in the impedance array
            if name == "Impedance [Ohm]":
                assert np.count_nonzero(~np.isnan(data)) == len(acquisitions) * len(
                    frequencies
                )

    def test_matches_stationary_at_initial_state(
        self, model, parameter_values, dataset, acquisitions, frequencies
    ):
        """The spectrum at t=0 must match a stationary simulation of the same state."""
        coupled = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            protocol=dataset,
            acquisition_indices=acquisitions,
            f_eval=frequencies,
        ).solve()
        stationary = pybop.pybamm.EISSimulator(
            model, parameter_values=parameter_values, f_eval=frequencies
        ).solve()

        np.testing.assert_allclose(
            coupled["Impedance [Ohm]"].data[0],
            stationary["Impedance [Ohm]"].data,
            rtol=1e-10,
        )

    @pytest.mark.parametrize("coupled", [False, True])
    def test_input_parameters_are_not_swapped(
        self, model, parameter_values, dataset, acquisitions, frequencies, coupled
    ):
        """
        Passing values as inputs must give the same spectrum as fixing them in the
        parameter values, whatever the order of the inputs dictionary. The compiled
        Jacobian takes a single stacked vector, so an order which disagrees with the
        one used to compile it silently evaluates the model at the wrong point.
        """
        # Deliberately not in alphabetical order
        inputs = {
            "Positive particle diffusivity [m2.s-1]": 4e-15,
            "Negative particle diffusivity [m2.s-1]": 3.0e-14,
        }

        def simulator(values):
            protocol = dataset if coupled else None
            acquisition_indices = acquisitions if coupled else None
            return pybop.pybamm.EISSimulator(
                model,
                parameter_values=values,
                protocol=protocol,
                acquisition_indices=acquisition_indices,
                f_eval=frequencies,
            )

        fixed = copy(parameter_values)
        fixed.update(inputs)
        simulator1 = simulator(fixed)
        assert simulator1.input_parameter_names == []
        expected = simulator1.solve()

        fitted = copy(parameter_values)
        fitted.update(
            {
                name: pybop.Parameter(pybop.Uniform(value / 2, value * 2))
                for name, value in inputs.items()
            }
        )
        simulator2 = simulator(fitted)
        assert set(simulator2.input_parameter_names) == set(inputs.keys())
        solution = simulator2.solve(inputs=inputs)

        if coupled:
            for name in solution.variable_names:
                np.testing.assert_allclose(
                    solution[name].data, expected[name].data, rtol=1e-10
                )
        else:
            np.testing.assert_allclose(
                solution["Impedance [Ohm]"].data,
                expected["Impedance [Ohm]"].data,
                rtol=1e-10,
            )

    def test_geometric_parameter_rebuilds(
        self, model, parameter_values, dataset, acquisitions, frequencies
    ):
        """
        A geometric parameter forces a rebuild on every evaluation, which discards the
        simulation, so the constant matrices must be set up after the time-domain solve.
        """
        inputs = {"Negative electrode thickness [m]": 8.0e-05}

        fixed = copy(parameter_values)
        fixed.update(inputs)
        expected = pybop.pybamm.EISSimulator(
            model,
            parameter_values=fixed,
            protocol=dataset,
            acquisition_indices=acquisitions,
            f_eval=frequencies,
        ).solve()

        fitted = copy(parameter_values)
        fitted.update(
            {
                name: pybop.Parameter(pybop.Uniform(value / 2, value * 2))
                for name, value in inputs.items()
            }
        )
        simulator = pybop.pybamm.EISSimulator(
            model,
            parameter_values=fitted,
            protocol=dataset,
            acquisition_indices=acquisitions,
            f_eval=frequencies,
            build_every_time=True,
        )
        assert simulator._simulator.requires_model_rebuild  # noqa: SLF001
        solution = simulator.solve(inputs)

        for name in solution.variable_names:
            np.testing.assert_allclose(
                solution[name].data, expected[name].data, rtol=1e-10
            )

    def test_builds_once(
        self, model, parameter_values, dataset, acquisitions, frequencies
    ):
        """The model and the constant matrices are set up once, not per evaluation."""
        parameter_values["Negative electrode active material volume fraction"] = (
            pybop.Parameter(pybop.Uniform(0.4, 0.75))
        )
        simulator = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            protocol=dataset,
            acquisition_indices=acquisitions,
            f_eval=frequencies,
        )

        calls = {"create": 0, "set_up": 0}
        original_create = simulator._simulator.create_simulation
        original_set_up = simulator._set_up_matrices

        def counted_create(*args, **kwargs):
            calls["create"] += 1
            return original_create(*args, **kwargs)

        def counted_set_up(*args, **kwargs):
            calls["set_up"] += 1
            return original_set_up(*args, **kwargs)

        simulator._simulator.create_simulation = counted_create
        simulator._set_up_matrices = counted_set_up

        inputs = {"Negative electrode active material volume fraction": 0.6}
        for _ in range(3):
            simulator.solve(inputs)

        assert calls["create"] == 0  # built during construction
        assert calls["set_up"] == 1

    def test_input_validation(self, model, dataset, acquisitions, frequencies):
        with pytest.raises(
            ValueError,
            match="A protocol is required when a list of acquisition_indices is passed.",
        ):
            pybop.pybamm.EISSimulator(
                model, acquisition_indices=acquisitions, f_eval=frequencies
            )

        with pytest.warns(
            UserWarning,
            match="A protocol was not provided so acquisition_indices will not be used.",
        ):
            pybop.pybamm.EISSimulator(model, protocol=dataset, f_eval=frequencies)

        with pytest.raises(
            ValueError,
            match="One or more acquisition_indices is greater than the length of protocol.",
        ):
            pybop.pybamm.EISSimulator(
                model,
                protocol=dataset,
                acquisition_indices=[len(dataset)],
                f_eval=frequencies,
            )


class TestMovingTrajectoryEISSimulator:
    """
    A class to test the moving-trajectory linearisation mode of pybamm.EISSimulator.
    """

    pytestmark = pytest.mark.unit

    @pytest.fixture
    def model(self):
        return pybamm.lithium_ion.SPM(options={"surface form": "differential"})

    @pytest.fixture
    def parameter_values(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.set_initial_state(0.9)
        return parameter_values

    @pytest.fixture
    def rest_dataset(self):
        time = np.arange(0, 601, 10.0)
        return pybop.Dataset(
            {
                "Time [s]": time,
                "Current [A]": np.zeros_like(time),
                "Voltage [V]": np.zeros_like(time),
            }
        )

    @pytest.fixture
    def discharge_dataset(self):
        time = np.arange(0, 601, 5.0)
        return pybop.Dataset(
            {
                "Time [s]": time,
                "Current [A]": np.full_like(time, 5.0),
                "Voltage [V]": np.zeros_like(time),
            }
        )

    def test_matches_stationary_on_resting_protocol(
        self, model, parameter_values, rest_dataset
    ):
        """
        Along a stationary resting trajectory, the moving-trajectory LTV DAE
        reduces to the LTI system and must converge to the frozen spectrum.
        """
        frequencies = np.array([0.1, 1.0, 10.0, 100.0])
        acquisitions = [0, 10]

        moving_sim = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            protocol=rest_dataset,
            acquisition_indices=acquisitions,
            f_eval=frequencies,
            moving_trajectory=True,
            n_cycles=8,
            steps_per_cycle=64,
        )
        assert moving_sim.moving_trajectory is True
        moving_sol = moving_sim.solve()

        stationary_sol = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            f_eval=frequencies,
        ).solve()

        z_moving = moving_sol["Impedance [Ohm]"].data
        assert z_moving.shape == (len(rest_dataset), len(frequencies))
        assert np.count_nonzero(~np.isnan(z_moving)) == len(acquisitions) * len(
            frequencies
        )
        for idx in acquisitions:
            np.testing.assert_allclose(
                z_moving[idx],
                stationary_sol["Impedance [Ohm]"].data,
                rtol=5e-3,
            )

    def test_moving_vs_frozen_under_discharge(
        self, model, parameter_values, discharge_dataset
    ):
        """
        During active discharge, high-frequency windows span milliseconds so
        moving and frozen spectra agree, whereas low-frequency windows span
        hundreds of seconds of SOC drift and diverge from the frozen t=0 state.
        """
        frequencies = np.array([0.01, 100.0])
        moving_sol = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            protocol=discharge_dataset,
            acquisition_indices=[10],
            f_eval=frequencies,
            moving_trajectory=True,
            n_cycles=4,
            steps_per_cycle=64,
        ).solve()

        with pytest.warns(UserWarning, match="non-stationary operating point"):
            frozen_sol = pybop.pybamm.EISSimulator(
                model,
                parameter_values=parameter_values,
                protocol=discharge_dataset,
                acquisition_indices=[10, 80],
                f_eval=frequencies,
                moving_trajectory=False,
            ).solve()

        z_mov = moving_sol["Impedance [Ohm]"].data[10]
        z_froz_start = frozen_sol["Impedance [Ohm]"].data[10]
        z_froz_later = frozen_sol["Impedance [Ohm]"].data[80]

        # High frequency (100 Hz): 4 cycles = 0.04 s, negligible state drift
        np.testing.assert_allclose(z_mov[1], z_froz_start[1], rtol=5e-3)

        # Low frequency (0.01 Hz): 4 cycles = 400 s starting at t=50 s, final cycle is
        # [350 s, 450 s] (~t = 400 s = index 80), so z_mov[0] shifts toward t=400 s
        assert not np.allclose(z_mov[0], z_froz_start[0], rtol=1e-3)
        assert abs(z_mov[0] - z_froz_later[0]) < abs(z_mov[0] - z_froz_start[0])

    def test_multisine_perturbation_and_algebraic_consistency(
        self, model, parameter_values, rest_dataset, discharge_dataset
    ):
        """
        Test continuous multisine excitation (with non-zero initial current to
        exercise consistent algebraic initialisation) and verify algebraic
        constraint satisfaction along a moving discharge trajectory.
        """
        frequencies = np.array([0.05, 0.2, 1.0])
        phases = np.array([0.4, 1.1, 2.3])

        def multisine(t):
            t_arr = np.asarray(t, dtype=float)
            angles = 2.0 * np.pi * frequencies[:, None] * t_arr + phases[:, None]
            val = 1e-3 * np.sum(np.sin(angles), axis=0)
            return float(val.item()) if np.ndim(t) == 0 else val

        # Stationary multisine impedance recovery
        sim_rest = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            protocol=rest_dataset,
            f_eval=frequencies,
            moving_trajectory=True,
            perturbation=multisine,
            n_cycles=6,
            steps_per_cycle=48,
            store_window_waveforms=True,
        )
        assert "Perturbation current [A]" in sim_rest.default_variables
        assert "Perturbation voltage [V]" in sim_rest.default_variables

        sol_rest = sim_rest.solve()
        assert 0 in sol_rest.window_waveforms
        t_win = sol_rest.window_waveforms[0]["Time [s]"]
        np.testing.assert_allclose(np.diff(t_win), t_win[1] - t_win[0], rtol=1e-10)
        t_rest = rest_dataset["Time [s]"]
        np.testing.assert_allclose(
            sol_rest["Perturbation current [A]"].data,
            multisine(t_rest),
            rtol=1e-10,
            atol=1e-14,
        )

        stationary_sol = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            f_eval=frequencies,
        ).solve()
        np.testing.assert_allclose(
            sol_rest["Impedance [Ohm]"].data[0],
            stationary_sol["Impedance [Ohm]"].data,
            rtol=5e-3,
        )

        # Direct check of algebraic constraint residuals along active discharge
        sim_disc = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            protocol=discharge_dataset,
            acquisition_indices=[0],
            f_eval=frequencies,
            moving_trajectory=True,
            perturbation=multisine,
        )
        proto_sol = sim_disc._simulator.solve({})
        t_traj = np.asarray(proto_sol.t, dtype=float).ravel()
        y_traj = np.hstack(
            [np.asarray(y_seg, dtype=float) for y_seg in proto_sol.all_ys]
        )
        sim_disc._model_rebuild({})

        t_check = np.linspace(0.0, 20.0, 81)
        dy_check = sim_disc._integrate_ltv_dae(t_check, t_traj, y_traj, multisine, {})
        alg = sim_disc._alg_indices
        b_scaled = sim_disc.b[:, 0] / sim_disc._i_scale
        for k, t_val in enumerate(t_check):
            y0_k = sim_disc._evaluate_trajectory_state(float(t_val), t_traj, y_traj)
            jac_k = sim_disc._jacobian(float(t_val), y0_k, {})
            residual = jac_k @ dy_check[:, k] + b_scaled * multisine(float(t_val))
            np.testing.assert_allclose(residual[alg], 0.0, atol=1e-12)

    def test_array_perturbation_and_linearity(self, model, parameter_values):
        time = np.arange(0.0, 20.05, 0.05)
        protocol = pybop.Dataset(
            {
                "Time [s]": time,
                "Current [A]": np.full_like(time, 2.0),
                "Voltage [V]": np.zeros_like(time),
            }
        )
        # 0.5 Hz is below Nyquist (10 Hz); 15 Hz is above Nyquist and must give NaN
        frequencies = np.array([0.5, 15.0])
        pert_1 = 1e-3 * np.sin(2.0 * np.pi * 0.5 * time)
        pert_5 = 5.0 * pert_1

        sol_1 = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            protocol=protocol,
            acquisition_indices=[0],
            f_eval=frequencies,
            moving_trajectory=True,
            perturbation=pert_1,
        ).solve()
        sol_5 = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            protocol=protocol,
            acquisition_indices=[0],
            f_eval=frequencies,
            moving_trajectory=True,
            perturbation=pert_5,
        ).solve()

        np.testing.assert_allclose(
            sol_5["Perturbation voltage [V]"].data,
            5.0 * sol_1["Perturbation voltage [V]"].data,
            rtol=1e-10,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            sol_5["Impedance [Ohm]"].data[0, 0],
            sol_1["Impedance [Ohm]"].data[0, 0],
            rtol=1e-10,
        )
        assert np.isnan(sol_1["Impedance [Ohm]"].data[0, 1])

    def test_input_parameters_and_geometric_rebuild(
        self, model, parameter_values, discharge_dataset
    ):
        frequencies = np.array([1.0, 50.0])
        acquisitions = [0, 20]
        inputs = {
            "Positive particle diffusivity [m2.s-1]": 4e-15,
            "Negative particle diffusivity [m2.s-1]": 3.0e-14,
        }

        fixed = copy(parameter_values)
        fixed.update(inputs)
        expected = pybop.pybamm.EISSimulator(
            model,
            parameter_values=fixed,
            protocol=discharge_dataset,
            acquisition_indices=acquisitions,
            f_eval=frequencies,
            moving_trajectory=True,
        ).solve()

        fitted = copy(parameter_values)
        fitted.update(
            {
                name: pybop.Parameter(pybop.Uniform(val / 2, val * 2))
                for name, val in inputs.items()
            }
        )
        actual = pybop.pybamm.EISSimulator(
            model,
            parameter_values=fitted,
            protocol=discharge_dataset,
            acquisition_indices=acquisitions,
            f_eval=frequencies,
            moving_trajectory=True,
            build_every_time=True,
        ).solve(inputs=inputs)

        for name in expected.variable_names:
            np.testing.assert_allclose(
                actual[name].data, expected[name].data, rtol=1e-10
            )

    def test_validation_and_window_warning(self, model, rest_dataset):
        frequencies = [0.1, 1.0]

        with pytest.raises(
            ValueError,
            match="A perturbation can only be passed when moving_trajectory is True.",
        ):
            pybop.pybamm.EISSimulator(
                model,
                protocol=rest_dataset,
                acquisition_indices=[0],
                f_eval=frequencies,
                perturbation=np.zeros(len(rest_dataset)),
            )

        with pytest.raises(
            ValueError,
            match="A protocol is required when moving_trajectory is True.",
        ):
            pybop.pybamm.EISSimulator(model, f_eval=frequencies, moving_trajectory=True)

        with pytest.raises(
            ValueError,
            match="Either acquisition_indices or a perturbation is required",
        ):
            pybop.pybamm.EISSimulator(
                model,
                protocol=rest_dataset,
                f_eval=frequencies,
                moving_trajectory=True,
            )

        with pytest.raises(ValueError, match="n_cycles must be at least 1."):
            pybop.pybamm.EISSimulator(
                model,
                protocol=rest_dataset,
                acquisition_indices=[0],
                f_eval=frequencies,
                moving_trajectory=True,
                n_cycles=0,
            )

        with pytest.raises(ValueError, match="steps_per_cycle must be at least 8."):
            pybop.pybamm.EISSimulator(
                model,
                protocol=rest_dataset,
                acquisition_indices=[0],
                f_eval=frequencies,
                moving_trajectory=True,
                steps_per_cycle=4,
            )

        with pytest.raises(
            ValueError, match="perturbation_amplitude must be positive."
        ):
            pybop.pybamm.EISSimulator(
                model,
                protocol=rest_dataset,
                acquisition_indices=[0],
                f_eval=frequencies,
                moving_trajectory=True,
                perturbation_amplitude=0.0,
            )

        with pytest.raises(
            ValueError,
            match="An array perturbation must be 1D with the same length as protocol.",
        ):
            pybop.pybamm.EISSimulator(
                model,
                protocol=rest_dataset,
                f_eval=frequencies,
                moving_trajectory=True,
                perturbation=np.zeros(5),
            )

        with pytest.warns(UserWarning, match="extends beyond the end of the protocol"):
            pybop.pybamm.EISSimulator(
                model,
                protocol=rest_dataset,
                acquisition_indices=[len(rest_dataset) - 1],
                f_eval=[0.1],
                moving_trajectory=True,
            ).solve()
