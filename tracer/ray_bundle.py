# -*- coding: utf-8 -*-

import numpy as N
import types
from tracer import spectral

class RayBundle:
	"""
	Contains information about a ray bundle, using equal-length arrays, the
	length of which correspond to the number of rays in a bundle. Each array
	represents one trait of the ray. Of those, at least the vertices and
	directions should be set; for most of the optics managers (see 
	tracer.optics_callables) that come with Tracer, the energy should also be
	set, and for the refractive ones, the current refractive index of the
	volume in which the ray is traveling.
	
	The ray bundle also has a concept of its parent rays - an array where for
	each ray, an index into another bundle of rays is stored. This is used by
	optics managers and the tracer engine to keep track of progression of the
	source rays through reflections and refractions.
	
	For examples on how to create ray bundles, see examples/, tracer.sources, 
	and most of the test-suite.
	"""
	
	# Private attributes:
	# let n be the number of rays, then for each attribute, .shape[-1] == n.
	# _vertices - a 2D array whose each column is the (x,y,z) coordinate of a ray 
	#	 vertex.
	# _direct - a 2D array whose each column is the unit vector composed of the 
	#	 direction cosines of each ray.
	# _energy - 1D array with the energy carried by each ray.
	# _parent - 1D array with the index of the parent ray within the previous ray bundle
	# _ref_index - a 1D array with the refraction index of the material a ray is traveling through
	# spectral_grid - (hyperspectral bundles only, see tracer.spectral) 1D wavelength grid shared by
	#	 all rays, on which the per-ray property spectra, shape (len(spectral_grid), n), is given.
	
	def __init__(self, vertices=None, directions=None, energy=None,
		parents=None, ref_index=None, spectral_grid=None, **kwds):
		"""
		Initialize the ray bundle as empty or using the given arrays. Let n be
		the number of rays, then for each of the arguments, .shape[-1] == n.
		
		Arguments:
		vertices - each column is the (x,y,z) coordinets of a ray's vertex.
		directions - each column is the unit vector composed of the direction
			cosines of each ray.
		energy - each cell has the energy carried by the corresponding ray.
		parents - (not for source rays, for use in optics managers etc.) the 
			index of the parent ray within the ray bundle used to create this
			bundle.
		ref_index - each cell has the refractive index of the medium in which
			the corresponding ray travels.
		spectral_grid - for hyperspectral bundles, the 1D wavelength grid of the
			spectra property (see tracer.spectral). Not a per-ray property.
		kwds - more ray properties, each property named by the keyword, with a
			value whose shape[-1] == n.
		"""
		self.spectral_grid = None if spectral_grid is None else N.asarray(spectral_grid, dtype=float)
		base_vals = {
			'vertices': vertices,
			'directions': directions,
			'energy': energy,
			'parents': parents,
			'ref_index': ref_index}
		base_vals.update(kwds)
		self._check_attr = [] # Attrs to look for when concatenating bundles
		for n, v in base_vals.items():
			self._create_property(n, v)
	
	def _create_property(self, propname, init_val):
		"""
		Add a property of a ray, expected to be an array whose shape[-1] ==
		self.get_num_rays(). The property will be considered for all 
		ray-munging activities (add, inherit, etc.).
		
		Creates the method get_<propname>(self, selector=None). If selector is
		given, it will return only the rays whose index is selected. Also
		creates set_<propname>(self, value, selector=None) which sets either
		the value for all rays or just for the selected rays.
		
		Arguments:
		propname - a string, should be a valid Python identifier.
		init_val - the initial value for the property.
		"""
		attr = '_' + propname
		self._check_attr.append(attr)
		
		def getter(self, selector=None):
			if selector is None:
				return self.__dict__[attr]
			else:
				return self.__dict__[attr][...,selector]
		
		def setter(self, new_val, selector=None):
			if selector is None:
				if attr == '_spectra':
					new_val = _keep_dtype(self.__dict__.get(attr), new_val)
				self.__dict__[attr] = new_val
			else:
				self.__dict__[attr][...,selector] = new_val
		
		self.__dict__['get_' + propname] = \
			types.MethodType(getter, self)
		self.__dict__['set_' + propname] = \
			types.MethodType(setter, self)
		
		if init_val is not None:
			self.__dict__['set_' + propname](init_val)

	def __getstate__(self):
		"""
		Pickled as its properties (names, and the values of those set) only: the get_/set_
		methods are rebuilt on loading.
		"""
		return dict(properties=list(self._check_attr),
			values=dict((attr, self.__dict__[attr]) for attr in self._check_attr if attr in self.__dict__))

	def __setstate__(self, state):
		self.__dict__['_check_attr'] = []
		for attr in state['properties']:
			self._create_property(attr[1:], state['values'].get(attr))

	def has_property(self, propname):
		"""
		Checks whether the looked-after property ``propname`` exists for this
		bundle.
		"""
		return ('_' + propname in self._check_attr)
	
	def get_num_rays(self):
		"""
		Returns the number of rays in the bundle. Assumes that the mandatory
		attributes were set (vertices, directions).
		"""
		return self.get_vertices().shape[1]

	def set_medium(self, medium, selector=None):
		"""
		Put the rays (all, or selector) in a medium (tracer.media.Medium; a number is taken as
		Medium(number)): their medium tag, and the ref_index (and scat_coeff if the medium scatters or
		the rays have one) consistent with it.
		"""
		from tracer.media import Medium, UNTAGGED
		if not isinstance(medium, Medium):
			medium = Medium(medium)
		n = self.get_num_rays()
		from tracer.array_module import xp_of
		xp = xp_of(self.get_vertices()) # rays on the GPU: their properties there
		sel = xp.arange(n) if selector is None else xp.arange(n)[selector]
		from tracer.media import prop
		if prop(self, 'medium_tag') is None:
			if not self.has_property('medium_tag'):
				self._create_property('medium_tag', None)
			self.set_medium_tag(xp.full(n, UNTAGGED, dtype=int))
		self.set_medium_tag(medium.tag, sel)
		ref = medium.ref_index(self, sel)
		if prop(self, 'ref_index') is None:
			self.set_ref_index(xp.zeros(n, dtype=N.result_type(ref, float)))
		elif N.iscomplexobj(ref) and not N.iscomplexobj(self.get_ref_index()):
			self.set_ref_index(self.get_ref_index().astype(complex))
		self.set_ref_index(ref, sel)
		if medium.scattering is not None or prop(self, 'scat_coeff') is not None:
			if prop(self, 'scat_coeff') is None:
				if not self.has_property('scat_coeff'):
					self._create_property('scat_coeff', None)
				self.set_scat_coeff(xp.zeros(n))
			self.set_scat_coeff(medium.scat_coeff, sel)

	def to_single(self):
		"""
		Its double-precision per-ray arrays in single precision, in place (rendering), but the
		vertices: rays start on the surfaces they leave (single-precision vertices sit up to |v|*6e-8
		off them, and rays leaving at grazing angles hit them again). Returns self.
		"""
		for attr in self._check_attr:
			if attr == '_vertices':
				continue
			v = self.__dict__.get(attr)
			if getattr(v, 'dtype', None) == N.float64:
				self.__dict__[attr] = v.astype(N.float32)
		return self

	def on(self, xp):
		"""
		A copy of this bundle with its per-ray arrays on the array module xp: numpy (host) or cupy
		(GPU, see TracerEngine.ray_tracer: bundles kept on the GPU between bounces). The spectral
		grid stays on the host.
		"""
		from tracer.array_module import to_numpy
		move = to_numpy if xp is N else xp.asarray
		vals = {}
		for attr in self._check_attr:
			v = getattr(self, attr, None)
			vals[attr[1:]] = None if v is None else move(v)
		return RayBundle(spectral_grid=self.spectral_grid, **vals)

	def get_media(self, selector=None):
		"""The media (tracer.media.Medium) of the rays, None for untagged rays (a list)."""
		from tracer.media import Medium, tags_of
		n = self.get_num_rays()
		tags = tags_of(self, N.arange(n) if selector is None else N.arange(n)[selector])
		return [None if t < 0 else Medium.of(t) for t in tags]
	
	def inherit(self, selector=N.s_[:], vertices=None, direction=None, energy=None,
		parents=None, ref_index=None, spectral_grid=None, **kwds):
		"""
		Create a bundle with some ray properties given, and  unspecified
		properties copied from this bundle, at the places noted by `selector`.
		
		Arguments:
		selector - array of ray indices in the current bundle to use, must be
			the same length as the number of rays in the given properties
		vertices, direction, energy, parents, ref_index - set the corresponding
			properties instead of using this bundle.
		kwds - the same for properties that were created during ray bundle
			construction in addition to the basic set of properties.
		spectral_grid - the grid of the new bundle (default: this bundle's). Give it
			when giving spectra on another grid.
		"""
		if spectral_grid is None:
			spectral_grid = self.spectral_grid
		base_vals = dict((attr[1:], None) for attr in self._check_attr)
		base_vals.update({
			'vertices': vertices,
			'directions': direction,
			'energy': energy,
			'parents': parents,
			'ref_index': ref_index})
		base_vals.update(kwds)
		
		for p, v in base_vals.items():
			if base_vals[p] is None and hasattr(self, '_' + p):
				base_vals[p] = self.__dict__['get_' + p](selector)
		if base_vals.get('spectra') is not None: # new spectra keep this bundle's precision
			base_vals['spectra'] = _keep_dtype(getattr(self, '_spectra', None), base_vals['spectra'])
		return RayBundle(spectral_grid=spectral_grid, **base_vals)

	def __add__(self,  added):
		"""
		Merge two ray bundles. return a new bundle with the rays from the
		two bundles appearing in the order of addition.
		
		Arguments:
		added - a RayBundle instance to concatenate with this one.
		"""
		# An empty bundle (e.g. from an optics hit by no ray) may lack extra properties such
		# as spectra: joining it must not drop them from the other bundle.
		if _num_rays(added) == 0 and _num_rays(self) > 0:
			return self.inherit()
		if _num_rays(self) == 0 and _num_rays(added) > 0:
			return added.inherit()
		newbund = RayBundle()
		grid = spectral.common_grid([self, added])
		newbund.spectral_grid = grid

		_default_properties([self, added])
		for attr in self._check_attr:
			if hasattr(self, attr) and hasattr(added, attr):
				# Create the property if its not in the base set:
				if not newbund.has_property(attr):
					newbund._create_property(attr[1:], None)

				# Do addition.
				newbund.__dict__['set' + attr](_stack([self, added], attr, grid))
		return newbund

	@staticmethod
	def empty_bund():
		"""
		Create an empty ray bundle - that is, a ray whose attributes are fully
		set, but to empty arrays of correct size.
		"""
		empty = RayBundle()
		empty_array = N.array([[],[],[]])

		empty.set_directions(empty_array)
		empty.set_vertices(empty_array)
		empty.set_energy(N.array([]))
		empty.set_parents(N.array([], dtype=int))
		empty.set_ref_index(N.array([]))

		return empty

	def delete_rays(self, selector):
		"""
		Create a new ray bundle which copies this bundle, except in that rays
		denoted by ``selector`` are not copied. Basically equivalent to using
		``inherit()``, with an inverted selector and no other arguments.
		"""
		if selector is None:
			selector = N.arange(self.get_num_rays())
		inherit_select = N.delete(N.arange(self.get_num_rays()), selector)
		outg = self.inherit(inherit_select)
		 
		return outg 

class RayBundleView(RayBundle):
	"""
	The rays rel (indices) of a parent bundle, copied from it only when asked for: a property
	read in full is copied once (and kept); read for some of the rays, only those are copied
	(rel[selector] of the parent); inherit() copies each property once, for the rays it
	selects. The engine tests each surface with the rays relevant to it: the geometry reads
	vertices and directions, the optics only the rays that hit it, so large properties
	(spectra) are not copied for every surface.
	"""
	def __init__(self, parent, rel):
		while isinstance(parent, RayBundleView): # a view of a view: of the original rays
			rel = parent._rel[rel]
			parent = parent._parent
		self.__dict__['_parent'] = parent
		self.__dict__['_rel'] = N.asarray(rel)
		self.__dict__['spectral_grid'] = getattr(parent, 'spectral_grid', None) # hyperspectral rays: their grid
		self.__dict__['_check_attr'] = list(parent._check_attr)
		self.__dict__['_copied'] = {}
		# get_/set_ of the other properties: built on first use (__getattr__), as most views
		# are only asked for vertices and directions.

	def __reduce__(self):
		"""Pickled as a plain RayBundle of its rays."""
		return (_bundle_from_state, (self.inherit().__getstate__(),))

	def _get(self, attr, selector=None):
		copied = self._copied
		if attr in copied:
			return copied[attr] if selector is None else copied[attr][..., selector]
		parent = self._parent
		if attr not in parent.__dict__:
			raise AttributeError(attr)
		if selector is None:
			copied[attr] = parent.__dict__[attr][..., self._rel]
			return copied[attr]
		return parent.__dict__[attr][..., self._rel[selector]]

	def _set(self, attr, new_val, selector=None):
		if selector is None:
			self._copied[attr] = new_val
		else:
			self._get(attr)
			self._copied[attr][..., selector] = new_val

	# Accessors of the properties every bundle has, as plain methods: nothing is allocated
	# per view (many views live at once, and per-view objects make the garbage collector
	# run often, costly in large scenes). Other properties: __getattr__.
	def get_vertices(self, selector=None):
		return self._get('_vertices', selector)

	def get_directions(self, selector=None):
		return self._get('_directions', selector)

	def set_vertices(self, new_val, selector=None):
		self._set('_vertices', new_val, selector)

	def set_directions(self, new_val, selector=None):
		self._set('_directions', new_val, selector)

	def _view_property(self, attr):
		# Closures over the parent, rel and copies, not the view: no reference cycle, so a
		# view and its copies are freed as soon as it is released.
		parent, rel, copied = self._parent, self._rel, self._copied
		def getter(selector=None):
			if attr in copied:
				return copied[attr] if selector is None else copied[attr][..., selector]
			if attr not in parent.__dict__:
				raise AttributeError(attr)
			if selector is None:
				copied[attr] = parent.__dict__[attr][..., rel]
				return copied[attr]
			return parent.__dict__[attr][..., rel[selector]]
		def setter(new_val, selector=None):
			if selector is None:
				copied[attr] = new_val
			else:
				getter()
				copied[attr][..., selector] = new_val
		self.__dict__['get' + attr] = getter
		self.__dict__['set' + attr] = setter

	def __getattr__(self, name):
		# Only reached for names not in the instance or class.
		check = self.__dict__.get('_check_attr', ())
		if name[:4] in ('get_', 'set_') and name[3:] in check: # accessor built on first use
			self._view_property(name[3:])
			return self.__dict__[name]
		# _vertices etc. read directly: the full copy.
		if name.startswith('_') and name in check:
			return getattr(self, 'get' + name)()
		raise AttributeError(name)

	def _create_property(self, propname, init_val):
		attr = '_' + propname
		if attr not in self._check_attr:
			self._check_attr.append(attr)
		if init_val is not None:
			getattr(self, 'set' + attr)(init_val)

	def _has_values(self, attr):
		return attr in self._copied or attr in self._parent.__dict__

	def get_num_rays(self):
		return len(self._rel)

	def inherit(self, selector=N.s_[:], vertices=None, direction=None, energy=None,
		parents=None, ref_index=None, spectral_grid=None, **kwds):
		if spectral_grid is None:
			spectral_grid = self.spectral_grid
		base_vals = dict((attr[1:], None) for attr in self._check_attr)
		base_vals.update({
			'vertices': vertices,
			'directions': direction,
			'energy': energy,
			'parents': parents,
			'ref_index': ref_index})
		base_vals.update(kwds)
		for p, v in base_vals.items():
			if v is None and self._has_values('_' + p):
				base_vals[p] = getattr(self, 'get_' + p)(selector)
		return RayBundle(spectral_grid=spectral_grid, **base_vals)

def _bundle_from_state(state):
	b = RayBundle.__new__(RayBundle)
	b.__setstate__(state)
	return b

def concatenate_rays(bundles):
	"""
	Take a list of bundles and merge them into one bundle.
	
	Arguments:
	bundles - a list of RayBundle objects, all with the same set of attributes
		set.

	Returns:
	A RayBundle object with all attributes that are set in the first bundle.
	"""
	if len(bundles) == 0:
		return RayBundle.empty_bund()
	
	# Empty bundles may lack extra properties (e.g. spectra): leave them out if others have rays.
	full = [b for b in bundles if _num_rays(b) > 0]
	if full:
		bundles = full
	newbund = RayBundle()
	grid = spectral.common_grid(bundles)
	newbund.spectral_grid = grid
	_default_properties(bundles)
	for attr in bundles[0]._check_attr:
		if hasattr(bundles[0], attr):
			# The new bundle only starts with the basic set, here we equalize:
			if not newbund.has_property(attr):
				newbund._create_property(attr[1:], None)
			
			# This is the actual concatenation:
			getter = 'get' + attr
			newbund.__dict__['set' + attr](_stack(bundles, attr, grid))
	
	return newbund

def _stack(bundles, attr, grid):
	"""Property attr of the bundles side by side; single-precision spectra stay so if any is."""
	single = attr == '_spectra' and any(getattr(b.__dict__.get(attr), 'dtype', None) == N.float32 for b in bundles)
	values = [_on_grid(b, attr, grid) for b in bundles] # resampled spectra are in double precision
	from tracer.array_module import xp_of
	xp = xp_of(*values)
	if single:
		values = [xp.asarray(v, dtype=N.float32) for v in values]
	return xp.hstack(values)

def _keep_dtype(old, new):
	"""
	Spectra in single precision (float32, see tracer.sources.make_hyperspectral) stay so when
	replaced or inherited (optics compute their factors in double precision).
	"""
	if new is not None and getattr(old, 'dtype', None) == N.float32 and getattr(new, 'dtype', None) != N.float32:
		from tracer.array_module import xp_of
		return xp_of(new).asarray(new, dtype=N.float32)
	return new

# Properties with a value for rays that lack them: kept when bundles with and without them are joined.
DEFAULTS = {'medium_tag': -1} # untagged (tracer.media)

def _default_properties(bundles):
	"""Give the bundles lacking a property of DEFAULTS that another has the default value (in place)."""
	for prop, value in DEFAULTS.items():
		attr = '_' + prop
		if any(getattr(b, attr, None) is not None for b in bundles):
			for b in bundles:
				if getattr(b, attr, None) is None and _num_rays(b) > 0:
					if not b.has_property(prop):
						b._create_property(prop, None)
					from tracer.array_module import xp_of
					b.__dict__[attr] = xp_of(b._vertices).full(_num_rays(b), value, dtype=int)

def _num_rays(bundle):
	v = getattr(bundle, '_vertices', None)
	return 0 if v is None else N.shape(v)[-1]

def _on_grid(bundle, attr, grid):
	"""Value of a ray property; spectra are resampled on grid (lossless) if the bundle's differs."""
	value = getattr(bundle, 'get' + attr)()
	if attr == '_spectra' and grid is not None and bundle.spectral_grid is not None:
		value = spectral.resample(value, bundle.spectral_grid, grid)
	return value
# vim: ts=4
