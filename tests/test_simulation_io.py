"""Saved simulations (ray_trace_utils.simulation_data_io): open again without tracing."""
import os
import gzip
import pickle
import tempfile
import unittest
from unittest import mock

import numpy as N

from ray_trace_utils.simulation_data_io import save_simulation, load_simulation, Simulation
from tracer.surface import Surface
from tracer.flat_surface import RectPlateGM
from tracer.object import AssembledObject
from tracer.assembly import Assembly
from tracer.tracer_engine import TracerEngine
from tracer.ray_bundle import RayBundle, RayBundleView
import tracer.optics_callables as oc

def traced():
	N.random.seed(6)
	plate = Surface(RectPlateGM(2., 2.), oc.LambertianDirectionalSpectralReceiver(.7), name='plate')
	mirror = Surface(RectPlateGM(4., 4.), oc.ReflectiveReceiver(.1), location=N.r_[0., 0., 3.], name='mirror')
	obj = AssembledObject(surfs=[plate, mirror], name='box')
	engine = TracerEngine(Assembly(objects=[obj]))
	n = 2000
	b = RayBundle(N.vstack((N.random.uniform(-1, 1, n), N.random.uniform(-1, 1, n), N.ones(n))),
		N.tile([[0.], [0.], [-1.]], (1, n)), energy=N.ones(n)/n, ref_index=N.ones(n),
		wavelengths=N.random.uniform(400e-9, 800e-9, n))
	engine.ray_tracer(b, reps=5, min_energy=1e-12, tree=True)
	return engine, obj, plate

class TestSimulationIO(unittest.TestCase):
	def setUp(self):
		self.tmp = tempfile.TemporaryDirectory()
		self.path = os.path.join(self.tmp.name, 'run.tracer')

	def tearDown(self):
		self.tmp.cleanup()

	def test_round_trip(self):
		engine, obj, plate = traced()
		save_simulation(self.path, engine, groups={'box': [obj], 'plate': [plate]}, info=dict(note='test'))
		sim = load_simulation(self.path)
		self.assertIsInstance(sim, Simulation)
		self.assertEqual(sim.info, dict(note='test'))
		e2 = sim.engine
		s2 = e2._asm.get_surfaces()
		for a, b in zip(engine._asm.get_surfaces(), s2):
			for x, y in zip(a.get_optics_manager().get_all_hits(), b.get_optics_manager().get_all_hits()):
				N.testing.assert_array_equal(x, y)
		# Groups are the loaded objects.
		self.assertIs(sim.groups['plate'][0], s2[0])
		self.assertIs(sim.groups['box'][0], e2._asm.get_objects()[0])
		self.assertEqual(len(e2.tree._bunds), len(engine.tree._bunds))
		N.testing.assert_array_equal(e2.tree._bunds[1].get_vertices(), engine.tree._bunds[1].get_vertices())
		self.assertEqual(s2[0].name, 'plate')

	def test_without_rays(self):
		engine, obj, plate = traced()
		levels = len(engine.tree._bunds)
		save_simulation(self.path, engine, rays=False)
		self.assertEqual(len(engine.tree._bunds), levels) # the engine keeps its rays
		sim = load_simulation(self.path)
		self.assertEqual(len(sim.engine.tree._bunds), 0)
		full = os.path.join(self.tmp.name, 'full.tracer')
		save_simulation(full, engine)
		self.assertLess(os.path.getsize(self.path), os.path.getsize(full))

	def test_not_a_simulation(self):
		with gzip.open(self.path, 'wb') as f:
			pickle.dump([1, 2], f)
		with self.assertRaises(ValueError):
			load_simulation(self.path)

	def test_bundles_pickle(self):
		b = RayBundle(N.random.rand(3, 5), N.random.rand(3, 5), energy=N.ones(5), wavelengths=N.arange(5.))
		b2 = pickle.loads(pickle.dumps(b))
		N.testing.assert_array_equal(b2.get_wavelengths(N.r_[1, 3]), [1., 3.])
		self.assertEqual(sorted(b2._check_attr), sorted(b._check_attr))
		v = RayBundleView(b, N.r_[4, 0])
		v2 = pickle.loads(pickle.dumps(v))
		self.assertIs(type(v2), RayBundle)
		N.testing.assert_array_equal(v2.get_wavelengths(), [4., 0.])

	def test_command_line(self):
		from tracer.CoIn_rendering import explore
		engine, obj, plate = traced()
		save_simulation(self.path, engine, groups={'plate': [plate]})
		with mock.patch.object(Simulation, 'explore', autospec=True, return_value='opened') as ex:
			self.assertEqual(explore.main([self.path, '--resolution', '8', '--rays']), 'opened')
		sim, = ex.call_args[0]
		kw = ex.call_args[1]
		self.assertEqual((kw['resolution'], kw['rays'], kw['max_rays']), (8, True, 300))
		self.assertEqual(list(sim.groups), ['plate'])

	def test_explorer_of_loaded(self):
		from tracer.CoIn_rendering.rendering import Renderer
		engine, obj, plate = traced()
		save_simulation(self.path, engine, groups={'plate': [plate]})
		sim = load_simulation(self.path)
		exs = [Renderer(e, axes=False).explorer(resolution=4, groups=g) for e, g in ((engine, {'plate': [plate]}),
			(sim.engine, sim.groups))]
		for a, b in zip(*[ex.registry for ex in exs]):
			for m, n in zip(a.meshes, b.meshes):
				if m.flux is not None:
					N.testing.assert_array_equal(m.flux, n.flux)
		exs[1].select_group(0)
		self.assertEqual(exs[1].selection[0].surface.name, 'plate')
		g = [ex.selection_directions() for ex in exs if ex.click(ex.registry[0]) or True]
		N.testing.assert_array_equal(g[0]['energy'], g[1]['energy'])

if __name__ == '__main__':
	unittest.main()
