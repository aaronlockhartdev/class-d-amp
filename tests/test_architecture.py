import unittest
from unittest.mock import patch

import numpy as np

from socd.opt import Architecture, Plant, Problem


def frequency(x):
    return 2*np.pi*1e3*4000**x


def quad(s, x, q):
    t = s/frequency(x)
    return 1 + t/(.51*(16/.51)**q) + t*t


class ArchitectureTests(unittest.TestCase):
    def test_free_roots_and_properness(self):
        f = np.geomspace(20., 1e7, 128)
        s = 2j*np.pi*f
        plant = Plant()
        lc = 1+s*plant.inductance_h*(1/plant.load_ohm+s*plant.capacitance_f)
        x = np.array([.4, .62, .37, .1, .44, .01, .81])
        # Two reals and a complex pole pair; one RHP zero and a complex pair.
        space = Architecture('v-rrc-Rc')
        self.assertEqual((space.order, space.dimension), (6, 7))
        poles = (1+s/frequency(x[0]))*(1+s/frequency(x[1]))*quad(s, *x[2:4])
        zeros = (1-s/frequency(x[4]))*quad(s, *x[5:])
        expected = zeros/poles/lc*np.exp(-s*plant.delay_s)
        np.testing.assert_allclose(space.decode([x]).response(f)[0], expected, rtol=1e-9)
        np.testing.assert_allclose(space.amplifier(x).loop.response(f), expected, rtol=1e-9)
        for spec in ['v-r-c', 'v-r-r+i-0-r', 'v-0-0', 'v-cccccc-0', 'i-r-r', 'v-x-0', 'vii-c-c',
                     'v-r-', 'v-r-i', 'v-r-r+u-R-0']:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                Architecture(spec)
        with self.assertRaises(ValueError):
            space.decode([x[:-1]])

    def test_integrator_enumeration(self):
        for order in range(3, 13):
            full = Architecture.voltage_structures(order)
            n = order - 2
            poles = sum((k+1)*(k+2)//2 for k in range(n, -1, -2))
            zeros = sum(k//2+1 for k in range(n+1))
            self.assertEqual(len(set(full)), poles*zeros-1)
            self.assertTrue(all(s.order == order and s.dimension > 0 for s in full))
            self.assertTrue(set(Architecture.voltage_structures(order, integrators=False)) <= set(full))
        self.assertIn(Architecture("v-ilrc-rc"), Architecture.voltage_structures(7))

    def test_coupled_integrator_network(self):
        # Two independent voltage integrators with tunable self and cross feedback.
        dense = Architecture("v-i-0+v-i-0@all")
        sparse = Architecture("v-i-0+v-i-0@0:0,1:0,0:1,1:1")
        self.assertEqual((dense.order, dense.dimension), (4, 5))
        k = 2*np.pi*1e3
        rates = k*np.array([[-2., -3.], [4., -5.]])
        coords = .5 + np.arcsinh(rates*np.sinh(12)/(2*np.pi*4e6))/24
        f = np.geomspace(10., 1e6)
        s = 2j*np.pi*f
        lc = 1+s*30e-6*(.25+s*680e-9)
        expected = k*(3*s + 14*k)/(s*s + 7*k*s + 22*k*k)/lc*np.exp(-s*150e-9)
        for network, links in [(dense, coords.T), (sparse, coords)]:
            x = np.r_[1., links.ravel()]
            loop = network.decode([x])
            np.testing.assert_allclose(loop.response(f)[0], expected, rtol=1e-9)
            self.assertEqual(network.amplifier(x).minimality().dc_nullity, 0)
        neutral = dense.amplifier([1., .5, .5, .5, .5])
        self.assertEqual(neutral.minimality().free_offsets, 1)
        for suffix in ("", "0", "all@", "0:1,0:1", "2:0", "-1:0", "1:"):
            with self.assertRaises(ValueError):
                Architecture("v-ii-rr@" + suffix)

    def test_dc_constraints_change_with_load(self):
        parallel = Architecture("v-i-r+i-i-0")
        x = [.45, .85]
        nominal = parallel.amplifier(x)
        other = parallel.amplifier(x, Plant(8.))
        self.assertTrue(nominal.solve(.3).points)
        result = other.solve(.3)
        self.assertFalse(result.points)
        self.assertFalse(result.dc_compatible)
        self.assertFalse(result.unresolved)
        self.assertTrue(other.solve(0.).points)
        self.assertFalse(other.characterize(mode="screen").full_duty_coverage)

    def test_root_count_enumeration_and_realizations(self):
        for order in range(3, 13):
            structures = Architecture.voltage_structures(order, integrators=False)
            n = order - 2
            self.assertEqual(len(set(structures)), (n//2 + 1)*sum(i//2+1 for i in range(n+1)))
            for space in structures:
                self.assertEqual(space.order, order)
            for space in (structures[0], structures[-1]):
                x = np.linspace(.31, .68, space.dimension)
                f = [20, 1e3, 1e5, 5e5]
                np.testing.assert_allclose(space.decode([x]).response(f)[0], space.amplifier(x).loop.response(f),
                                           atol=1e-12, rtol=1e-6)

    def test_extreme_cancellation_is_not_a_switching_result(self):
        space = Architecture('v-ccccc-ccccc')
        point = [1.]*10 + [0.]*10
        np.testing.assert_allclose(space.decode([point]).response(0.), [1.])
        with self.assertRaises((ArithmeticError, np.linalg.LinAlgError)):
            space.amplifier(point)

    def test_independent_sensor_paths_and_parallel_correction(self):
        space = Architecture('v-r-r+i-c-r+u-r-0+v-r-0')
        self.assertEqual(space.order, 7)
        x = space.sobol(2, 45)
        f = np.geomspace(20., 1e6, 80)
        s = 2j*np.pi*f
        for plant in (Plant(2.), Plant(8.)):
            load = 1/plant.load_ohm + s*plant.capacitance_f
            lc = 1+s*plant.inductance_h*load
            for row, actual in zip(x, space.decode(x, plant).response(f), strict=True):
                p, z, a, q, b, gi, c, gu, v, gv = row
                weights = np.sinh(6*(2*np.array([gi, gu, gv])-1))/np.sinh(6.)
                voltage = (1+s/frequency(z))/(1+s/frequency(p)) + 2*weights[2]/(1+s/frequency(v))
                current = .1*weights[0]*(1+s/frequency(b))/quad(s, a, q)
                bridge = .01*weights[1]/(1+s/frequency(c))
                expected = ((voltage+current*load)/lc + bridge)*np.exp(-s*plant.delay_s)
                np.testing.assert_allclose(actual, expected, rtol=1e-8)
                np.testing.assert_allclose(space.amplifier(row, plant).loop.response(f), expected, rtol=1e-8)

    def test_shared_state_sensor_injection(self):
        space = Architecture('viu-r-r')
        self.assertEqual((space.order, space.dimension), (3, 6))
        # Both extra sensors drive the single shared low-pass state and the output independently.
        x = [[.7, .4, 1., .5, .5, 1.]]
        p, z = frequency(.7), frequency(.4)
        s = 2j*np.pi*np.array([20., 1e3, 2e4, 1e6])
        y = 1/4 + s*680e-9
        expected = ((1+s/z + .1*y*(1-p/z))/(1+s/p)/(1+s*30e-6*y) + .01*p/z)
        np.testing.assert_allclose(space.decode(x).response(s.imag/(2*np.pi))[0],
                                   expected*np.exp(-s*150e-9), rtol=1e-9)

    def test_unresolved_pencil_only_rejects_affected_rows(self):
        from socd.sim import Loop

        space = Architecture("v-r-r+i-r-r")
        points = space.sobol(2, 111)
        expected = Problem(space).evaluate(points)
        # Both driven and feedback-only models build their pencil here.
        actual = Loop._set_systems

        def fail_on_second(loop, systems, batch, delay):
            if batch and len(systems) == len(points) and systems[1].c.any():
                raise np.linalg.LinAlgError("bad pencil")
            if not batch and systems[0].a[2, 2] == -frequency(points[1, 0]):
                raise np.linalg.LinAlgError("bad pencil")
            actual(loop, systems, batch, delay)

        with patch.object(Loop, "_set_systems", fail_on_second):
            result = Problem(space).evaluate(points)
        np.testing.assert_array_equal(result.constraints["unresolved_realization"], [False, True, False, False])
        self.assertFalse(result.feasible[1])
        self.assertFalse(result.stable[1])
        for k, v in expected.objectives.items():
            np.testing.assert_allclose(result.objectives[k][[0, 2, 3]], v[[0, 2, 3]])

    def test_integrator_is_not_a_leaky_pole(self):
        ideal = Architecture('v-i-r')
        leaky = Architecture('v-l-r')
        self.assertIn(0., ideal.decode([[.4]]).poles)
        self.assertTrue((leaky.decode([[.4, .4]]).poles.real < 0).all())
        # A PI alone falls below the frequency window, not the DC check.
        result = Problem(ideal).evaluate([[.4]])
        self.assertFalse(result.constraints["missing_mode"].item())
        self.assertGreater(result.constraints["idle_low"].item(), 0)

    def test_matrix_sweep_matches_independent_duties(self):
        from socd.sim._backends.cpu.stability import stability_arrays

        amp = Architecture('v-ir-rr').amplifier([.73926814, .40395066, .56412666])
        sweep = amp.characterize(mode='screen').sweep
        # Idle uses the bridge alone; other duties include the reference input.
        def timing(index):
            return stability_arrays(amp._circuits, sweep.duties[None, index], sweep.frequency_hz[None, index],
                                    sweep.status[None, index], True, 96)

        batch = timing(slice(None))
        for i in range(sweep.duties.size):
            for combined, single in zip(batch, timing(slice(i, i+1)), strict=True):
                np.testing.assert_array_equal(combined[:, i:i+1], single)

    def test_driven_integrator_search_and_replay(self):
        space = Architecture("v-ir-rr")
        x = [.73926814, .40395066, .56412666]
        amp = space.amplifier(x)
        self.assertFalse(amp.loop.characterize(mode="screen").full_duty_coverage)
        for mode in ("screen", "adaptive"):
            result = Problem(space).evaluate([x], mode=mode)
            self.assertTrue(result.feasible.item())
            self.assertAlmostEqual(result.diagnostics["idle_hz"][0], 544800., delta=1.)
        sweep = amp.characterize(include_duties=[.35, .65]).sweep
        for voltage in [-.3, .3]:
            point, = amp.solve(voltage).points
            self.assertAlmostEqual(point.duty, (1+voltage)/2)
            j = np.argmin(abs(sweep.duties - point.duty))
            np.testing.assert_allclose(sweep.refined_frequency_hz[j], point.frequency_hz, rtol=1e-8)
            np.testing.assert_allclose(sweep.spectral_radius[j], point.spectral_radius, rtol=1e-8)
            trace = amp.transient(12/point.frequency_hz, initial=point)
            self.assertGreater(len(trace.duty), 8)
            np.testing.assert_allclose(trace.duty, point.duty, atol=1e-9)

    def test_integrator_sensor_scaling_is_fixed_across_loads(self):
        for sensor in "viu":
            space = Architecture(f"v-r-r+{sensor}-i-0")
            for load in (4., 8.):
                amp = space.amplifier([.7, .45, .85], Plant(load))
                # The current target is r/4 A even under an 8 ohm load.
                ratio = load/4 if sensor == "i" else 1.
                self.assertAlmostEqual(amp.response(0., target_frequency_hz=5e5).real, ratio)
                self.assertTrue(amp.solve(1/ratio).unresolved)
                self.assertFalse(amp.solve(1.1/ratio).unresolved)
                point, = amp.solve(.3).points
                self.assertAlmostEqual(point.duty, .5*(1 + .3*ratio))

    def test_cascaded_and_independent_integrators(self):
        cascade = Architecture("v-iir-rrr")
        x = [.65163149, .27775891, .50771472, .33415739]
        point, = cascade.amplifier(x).solve(.3).points
        self.assertAlmostEqual(point.duty, .65)
        self.assertTrue(Problem(cascade).evaluate([x]).feasible.item())
        # Two parallel ideal integrators have an unconstrained relative offset.
        parallel = Architecture("v-i-r+u-i-0")
        solution = parallel.amplifier([.45, .85]).solve(.3)
        self.assertFalse(solution.unresolved)
        family, = solution.points
        self.assertEqual(family.free_directions.shape, (4, 1))
        self.assertAlmostEqual(family.spectral_radius, 1.)
        self.assertFalse(family.stable)
        self.assertFalse(Problem(parallel).evaluate([[.45, .85]]).feasible.item())

    def test_leaky_integrator_uses_the_same_error_signal(self):
        s = Architecture("v-lr-rr")
        x = [.62676782, .99284535, .81771157, .12068829]
        amp = s.amplifier(x)
        f = np.array([1e3, 6e3])
        jw = 2j*np.pi*f
        controller = ((1+jw/frequency(x[2]))*(1+jw/frequency(x[3]))
                      / ((1+jw/(2*np.pi*1000**x[0]))*(1+jw/frequency(x[1]))))
        idle, = amp.loop.solve().branches
        expected = controller*np.exp(-jw*150e-9) / (amp.loop.response(f) + 1/idle.dc_gain.item())
        np.testing.assert_allclose(amp.response(f), expected, rtol=1e-9)
