'''
Import optical constants from the refractiveindex.info database.

The database (https://refractiveindex.info, M. N. Polyanskiy) is in the public
domain (CC0 1.0). Cite it as: M. N. Polyanskiy, "Refractiveindex.info database
of optical constants", Sci. Data 11, 94 (2024), and cite the original
measurement listed in the REFERENCES of each page (material.references).

Usage:
	from ray_trace_utils.refractiveindex_info import get_from_refractiveindex
	sio2 = get_from_refractiveindex('main', 'SiO2', 'Malitson')
	m = sio2.m(lambdas) # lambdas in m, m = n + ik

Pages are read from the database's GitHub repository and cached locally (by
default in $XDG_CACHE_HOME/tracer/refractiveindex, or ~/.cache/...), so a page
is downloaded only once. A local .yml file can be loaded with
material_from_yaml_file(). Requires PyYAML (pip install "Tracer[materials]").
'''
import os
import urllib.request
import urllib.error

import numpy as N
from scipy.interpolate import interp1d

from ray_trace_utils.optical_constants import optical_material

DATABASE_URL = 'https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database'


def _yaml():
	try:
		import yaml
	except ImportError:
		raise ImportError('The refractiveindex.info importer needs PyYAML: pip install pyyaml (or pip install "Tracer[materials]")')
	return yaml


def default_cache_dir():
	base = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
	return os.path.join(base, 'tracer', 'refractiveindex')


def _fetch(relpath, cache_dir, refresh=False):
	'''
	Return the text of database/<relpath>, from the cache if present, else downloaded and cached.
	'''
	if cache_dir is None:
		cache_dir = default_cache_dir()
	local = os.path.join(cache_dir, *relpath.split('/'))
	if refresh or not os.path.isfile(local):
		url = DATABASE_URL+'/'+urllib.request.quote(relpath)
		with urllib.request.urlopen(url, timeout=60) as response:
			text = response.read().decode('utf-8')
		os.makedirs(os.path.dirname(local), exist_ok=True)
		tmp = local+'.part'
		with open(tmp, 'w', encoding='utf-8') as f:
			f.write(text)
		os.replace(tmp, local)
	with open(local, encoding='utf-8') as f:
		return f.read()


def _walk_catalog(entries, shelf=None, book=None):
	for e in entries:
		if 'SHELF' in e:
			yield from _walk_catalog(e.get('content', []), e['SHELF'], book)
		elif 'BOOK' in e:
			yield from _walk_catalog(e.get('content', []), shelf, e['BOOK'])
		elif 'PAGE' in e and 'data' in e:
			yield shelf, book, e['PAGE'], e['data']


def find_page(shelf, book, page, cache_dir=None):
	'''
	Path of a page's data file relative to database/data, looked up in the catalog (catalog-nk.yml).
	'''
	catalog = _yaml().safe_load(_fetch('catalog-nk.yml', cache_dir))
	for s, b, p, data in _walk_catalog(catalog):
		if (s, b, p) == (shelf, book, page):
			return data
	raise KeyError('No page %s/%s/%s in the refractiveindex.info catalog'%(shelf, book, page))


def list_pages(shelf=None, book=None, cache_dir=None):
	'''
	(shelf, book, page) of the catalog, optionally restricted to a shelf and/or book.
	'''
	catalog = _yaml().safe_load(_fetch('catalog-nk.yml', cache_dir))
	return [(s, b, p) for s, b, p, d in _walk_catalog(catalog)
		if (shelf is None or s == shelf) and (book is None or b == book)]


def get_from_refractiveindex(shelf, book, page, cache_dir=None, refresh=False):
	'''
	Material from a refractiveindex.info page, given as on the website's URL:
	https://refractiveindex.info/?shelf=<shelf>&book=<book>&page=<page>
	Returns an optical_material with m(lambdas), lambdas in m.
	'''
	relpath = '%s/%s/nk/%s.yml'%(shelf, book, page)
	try:
		text = _fetch('data/'+relpath, cache_dir, refresh)
	except urllib.error.HTTPError as err:
		if err.code != 404:
			raise
		relpath = find_page(shelf, book, page, cache_dir)
		text = _fetch('data/'+relpath, cache_dir, refresh)
	return RefractiveIndexInfoMaterial(_yaml().safe_load(text), name='%s/%s/%s'%(shelf, book, page))


def material_from_yaml_file(filename):
	'''
	Material from a local refractiveindex.info .yml file.
	'''
	with open(filename, encoding='utf-8') as f:
		return RefractiveIndexInfoMaterial(_yaml().safe_load(f), name=os.path.basename(filename))


def dispersion_formula(number, c, l):
	'''
	refractiveindex.info dispersion formulas 1 to 9: n at wavelengths l (um) from coefficients c (c[0] is C1).
	'''
	c = N.asarray(c, dtype=float)
	l = N.asarray(l, dtype=float)
	l2 = l**2
	pairs = lambda start: zip(c[start::2], c[start+1::2])
	if number == 1: # Sellmeier
		n2 = 1.+c[0]
		for b, s in pairs(1):
			n2 = n2+b*l2/(l2-s**2)
		return N.sqrt(n2)
	if number == 2: # Sellmeier-2
		n2 = 1.+c[0]
		for b, s in pairs(1):
			n2 = n2+b*l2/(l2-s)
		return N.sqrt(n2)
	if number == 3: # Polynomial
		n2 = c[0]+0.*l
		for b, e in pairs(1):
			n2 = n2+b*l**e
		return N.sqrt(n2)
	if number == 4: # RefractiveIndex.INFO
		c = N.concatenate((c, N.zeros(max(0, 9-len(c)))))
		n2 = c[0]+0.*l
		for a in (1, 5): # pole terms, skipped when their coefficient is 0
			if c[a] != 0.:
				n2 = n2+c[a]*l**c[a+1]/(l2-c[a+2]**c[a+3])
		for b, e in pairs(9):
			n2 = n2+b*l**e
		return N.sqrt(n2)
	if number == 5: # Cauchy
		n = c[0]+0.*l
		for b, e in pairs(1):
			n = n+b*l**e
		return n
	if number == 6: # Gases
		n = 1.+c[0]+0.*l
		for b, s in pairs(1):
			n = n+b/(s-l**-2)
		return n
	if number == 7: # Herzberger
		c = N.concatenate((c, N.zeros(max(0, 6-len(c)))))
		L = 1./(l2-0.028)
		return c[0]+c[1]*L+c[2]*L**2+c[3]*l2+c[4]*l2**2+c[5]*l2**3
	if number == 8: # Retro
		c = N.concatenate((c, N.zeros(max(0, 4-len(c)))))
		r = c[0]+c[1]*l2/(l2-c[2])+c[3]*l2
		return N.sqrt((1.+2.*r)/(1.-r))
	if number == 9: # Exotic
		c = N.concatenate((c, N.zeros(max(0, 6-len(c)))))
		return N.sqrt(c[0]+c[1]/(l2-c[2])+c[3]*(l-c[4])/((l-c[4])**2+c[5]))
	raise ValueError('Unknown refractiveindex.info formula %s'%number)


class RefractiveIndexInfoMaterial(optical_material):
	'''
	Optical material from a parsed refractiveindex.info page (dict). Combines the DATA entries
	(tabulated nk/n/k or formulas for n, tabulated k) over their common wavelength range.
	m = n + ik, wavelengths in m (the database uses um: tables are converted once, formulas at evaluation).
	'''
	def __init__(self, page, name=None):
		self.name = name
		self.references = page.get('REFERENCES', '')
		self.comments = page.get('COMMENTS', '')
		self.conditions = page.get('CONDITIONS', {})
		self._n, self._k = None, None
		l_min, l_max = 0., N.inf
		for entry in page['DATA']:
			kind = entry['type']
			if kind.startswith('tabulated'):
				table = N.array([row.split() for row in entry['data'].strip().splitlines()], dtype=float)
				l = table[:,0]*1e-6 # um to m
				if kind == 'tabulated nk':
					self._n = interp1d(l, table[:,1])
					self._k = interp1d(l, table[:,2])
				elif kind == 'tabulated n':
					self._n = interp1d(l, table[:,1])
				elif kind == 'tabulated k':
					self._k = interp1d(l, table[:,1])
				else:
					raise ValueError('Unsupported data type: %s'%kind)
				lo, hi = l.min(), l.max()
			elif kind.startswith('formula'):
				number = int(kind.split()[1])
				coefs = [float(v) for v in str(entry['coefficients']).split()]
				self._n = lambda l, number=number, coefs=coefs: dispersion_formula(number, coefs, l*1e6)
				lo, hi = [float(v)*1e-6 for v in str(entry['wavelength_range']).split()]
			else:
				raise ValueError('Unsupported data type: %s'%kind)
			l_min, l_max = max(l_min, lo), min(l_max, hi)
		if self._n is None:
			raise ValueError('No refractive index (n) data in %s'%name)
		if l_min > l_max:
			raise ValueError('The DATA entries of %s have no common wavelength range'%name)
		optical_material.__init__(self, l_min, l_max)

	@optical_material.check_valid
	def m(self, lambdas):
		'''
		Optical constants used by the optical manager in tracer
		'''
		l = N.asarray(lambdas)
		n = self._n(l)
		k = self._k(l) if self._k is not None else 0.
		return n+1j*k
