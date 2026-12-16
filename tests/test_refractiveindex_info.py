import io
import os
import shutil
import tempfile
import unittest
import urllib.error
from unittest import mock

import numpy as N

try:
	import yaml
except ImportError:
	yaml = None

from ray_trace_utils import refractiveindex_info as rii
from ray_trace_utils.refractiveindex_info import dispersion_formula, RefractiveIndexInfoMaterial

MALITSON = '''
REFERENCES: "I. H. Malitson, J. Opt. Soc. Am. 55, 1205-1208 (1965)"
DATA:
  - type: formula 1
    wavelength_range: 0.21 6.7
    coefficients: 0 0.6961663 0.0684043 0.4079426 0.1162414 0.8974794 9.896161
'''

TABULATED_NK = '''
DATA:
  - type: tabulated nk
    data: |
        0.4 1.0 2.0
        0.8 2.0 4.0
'''

FORMULA_AND_K = '''
DATA:
  - type: formula 5
    wavelength_range: 0.3 2.0
    coefficients: 1.5 0.01 -2
  - type: tabulated k
    data: |
        0.5 0.1
        1.0 0.3
        3.0 0.7
'''

CATALOG = '''
- SHELF: main
  content:
    - BOOK: X
      content:
        - PAGE: Odd
          data: main/X/elsewhere/Odd.yml
'''


class TestDispersionFormulas(unittest.TestCase):
	'''Formulas as defined in database/doc/Dispersion formulas.pdf of refractiveindex.info.'''

	@unittest.skipIf(yaml is None, 'PyYAML not installed')
	def test_sellmeier_matches_SiO2(self):
		from ray_trace_utils.optical_constants import SiO2
		l = N.array([0.4e-6, 1e-6, 2e-6])
		mat = RefractiveIndexInfoMaterial(yaml.safe_load(MALITSON))
		N.testing.assert_allclose(mat.m(l), SiO2(None).m(l), rtol=1e-12)
		self.assertAlmostEqual(mat.l_min, 0.21e-6)
		self.assertAlmostEqual(mat.l_max, 6.7e-6)
		self.assertIn('Malitson', mat.references)

	def test_sellmeier2_equals_sellmeier(self):
		l = N.linspace(0.3, 2., 5)
		N.testing.assert_allclose(dispersion_formula(2, [0.1, 0.7, 0.0684043**2], l),
			dispersion_formula(1, [0.1, 0.7, 0.0684043], l))

	def test_formula4_poles_equal_sellmeier(self):
		l = N.linspace(0.3, 2., 5)
		N.testing.assert_allclose(dispersion_formula(4, [1., 0.7, 2., 0.1, 2.], l),
			dispersion_formula(1, [0., 0.7, 0.1], l))
		# tail terms C10 l^C11
		N.testing.assert_allclose(dispersion_formula(4, [1., 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 2.], l),
			N.sqrt(1.+0.5*l**2))

	def test_closed_forms(self):
		l = N.array([0.5, 1., 2.])
		N.testing.assert_allclose(dispersion_formula(3, [2., 0.5, 2.], l), N.sqrt(2.+0.5*l**2))
		N.testing.assert_allclose(dispersion_formula(5, [1.5, 0.01, -2.], l), 1.5+0.01/l**2)
		N.testing.assert_allclose(dispersion_formula(6, [0., 1e-3, 100.], l), 1.+1e-3/(100.-l**-2))
		N.testing.assert_allclose(dispersion_formula(7, [1.5, 0.01, 0, 0, 0, 0], l), 1.5+0.01/(l**2-0.028))
		N.testing.assert_allclose(dispersion_formula(8, [0.2, 0, 0, 0], l), N.sqrt(1.4/0.8)*N.ones(3))
		N.testing.assert_allclose(dispersion_formula(9, [2.25, 0, 0, 0, 0, 0], l), 1.5*N.ones(3))

	def test_unknown_formula(self):
		with self.assertRaises(ValueError):
			dispersion_formula(10, [1.], N.array([1.]))


@unittest.skipIf(yaml is None, 'PyYAML not installed')
class TestPages(unittest.TestCase):

	def test_tabulated_nk(self):
		mat = RefractiveIndexInfoMaterial(yaml.safe_load(TABULATED_NK))
		N.testing.assert_allclose(mat.m(N.array([0.4e-6, 0.6e-6, 0.8e-6])), [1+2j, 1.5+3j, 2+4j])

	def test_formula_with_tabulated_k(self):
		mat = RefractiveIndexInfoMaterial(yaml.safe_load(FORMULA_AND_K))
		# common range: formula 0.3-2.0 um, k table 0.5-3.0 um
		self.assertAlmostEqual(mat.l_min, 0.5e-6)
		self.assertAlmostEqual(mat.l_max, 2.0e-6)
		m = mat.m(N.array([1e-6]))
		N.testing.assert_allclose(m, [1.51+0.3j])

	def test_out_of_range_is_nan(self):
		mat = RefractiveIndexInfoMaterial(yaml.safe_load(TABULATED_NK))
		m = mat.m(N.array([0.6e-6, 1e-6]))
		self.assertFalse(N.isnan(m[0]))
		self.assertTrue(N.isnan(m[1]))

	def test_out_of_range_keeps_k(self):
		mat = RefractiveIndexInfoMaterial(yaml.safe_load(TABULATED_NK))
		N.testing.assert_allclose(mat.m(N.array([0.6e-6, 1e-6]))[0], 1.5+3j)


@unittest.skipIf(yaml is None, 'PyYAML not installed')
class TestDownloadAndCache(unittest.TestCase):

	def setUp(self):
		self.cache = tempfile.mkdtemp()
		self.requested = []

	def tearDown(self):
		shutil.rmtree(self.cache)

	def fake_urlopen(self, files):
		def urlopen(url, timeout=None):
			rel = url[len(rii.DATABASE_URL)+1:]
			self.requested.append(rel)
			if rel not in files:
				raise urllib.error.HTTPError(url, 404, 'Not Found', None, None)
			return io.BytesIO(files[rel].encode('utf-8'))
		return urlopen

	def test_download_once_then_cache(self):
		files = {'data/main/SiO2/nk/Malitson.yml': MALITSON}
		with mock.patch.object(rii.urllib.request, 'urlopen', self.fake_urlopen(files)):
			a = rii.get_from_refractiveindex('main', 'SiO2', 'Malitson', cache_dir=self.cache)
			b = rii.get_from_refractiveindex('main', 'SiO2', 'Malitson', cache_dir=self.cache)
		self.assertEqual(self.requested, ['data/main/SiO2/nk/Malitson.yml'])
		self.assertTrue(os.path.isfile(os.path.join(self.cache, 'data', 'main', 'SiO2', 'nk', 'Malitson.yml')))
		l = N.array([1e-6])
		N.testing.assert_allclose(a.m(l), b.m(l))
		self.assertEqual(a.name, 'main/SiO2/Malitson')

	def test_catalog_fallback(self):
		files = {'catalog-nk.yml': CATALOG, 'data/main/X/elsewhere/Odd.yml': TABULATED_NK}
		with mock.patch.object(rii.urllib.request, 'urlopen', self.fake_urlopen(files)):
			mat = rii.get_from_refractiveindex('main', 'X', 'Odd', cache_dir=self.cache)
			self.assertEqual(rii.list_pages('main', cache_dir=self.cache), [('main', 'X', 'Odd')])
			with self.assertRaises(KeyError):
				rii.get_from_refractiveindex('main', 'X', 'Missing', cache_dir=self.cache)
		N.testing.assert_allclose(mat.m(N.array([0.4e-6])), [1+2j])

	def test_local_file(self):
		path = os.path.join(self.cache, 'page.yml')
		with open(path, 'w') as f:
			f.write(TABULATED_NK)
		mat = rii.material_from_yaml_file(path)
		self.assertEqual(mat.name, 'page.yml')


@unittest.skipUnless(os.environ.get('TRACER_NETWORK_TESTS') and yaml is not None,
	'set TRACER_NETWORK_TESTS=1 to query refractiveindex.info')
class TestLiveDatabase(unittest.TestCase):

	def test_live_pages(self):
		cache = tempfile.mkdtemp()
		try:
			from ray_trace_utils.optical_constants import SiO2
			sio2 = rii.get_from_refractiveindex('main', 'SiO2', 'Malitson', cache_dir=cache)
			l = N.array([0.5e-6, 1e-6])
			N.testing.assert_allclose(sio2.m(l), SiO2(None).m(l), rtol=1e-12)
			ag = rii.get_from_refractiveindex('main', 'Ag', 'Johnson', cache_dir=cache)
			m = ag.m(N.array([0.6e-6]))
			self.assertTrue(0. < m.real[0] < 0.3 and 3. < m.imag[0] < 5.)
		finally:
			shutil.rmtree(cache)


if __name__ == '__main__':
	unittest.main()
