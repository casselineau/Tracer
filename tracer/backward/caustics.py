"""
Caustics by light tracing (the caustic split).

Backward paths reach a lamp through specular or refractive surfaces (lamp -> specular chain ->
diffuse surface -> camera) only when a BSDF-sampled direction happens to hit it: next-event
estimation cannot aim through delta surfaces, and these paths show as speckles. Light tracing
samples them from the lamp instead: rays from the emitters (forward_bundle) followed through one or
more delta interactions to a first vertex with a non-delta part (as seen by the optics' backward
adapter, tracer.backward.bsdf), then on through any interactions. At that vertex and every later
one with a non-delta part, the light is connected to the camera (shadow ray, pixel of the
projection). The later connections give the light the caustic sends on (a caustic spot lighting
the walls), which shows as speckles too.

The backward trace then drops the same paths, and only those: emission reached when the camera
saw the first vertex of the path through its non-delta part (no delta interaction before), and the
path's last non-delta vertex was followed by one or more delta interactions before the
light-traced emitter. Both use the same classification of each interaction (the adapters'
sampled_delta), so that every path is counted once.

Caustics seen through delta surfaces (in a mirror, through glass) cannot be connected to the
camera. With photons=k, the light tracer also stores photons where it connects, and backward rays
whose first non-delta vertex comes after one or more delta interactions take the radiance of the
photons there (on the same surface, L = sum of f*power over the k-1 nearest/(pi r_k^2), r_k the
distance to the k-th); those backward
paths then drop their caustic-ending emission too. Photon density estimation is biased (blur
over r_k), consistent as k/(number of photons) goes to 0; without photons these paths stay with
the backward trace (unbiased, noisy).

Light-traced emitters: SurfaceEmitter, and PointEmitter (whose caustics backward paths never
find). Cameras only (PinholeCamera, OrthographicCamera), grey or spectral (spectral_grid; not
monochromatic).
"""
import numpy as N
from tracer.optics_callables import BiFacial
from tracer.backward.bsdf import adapter_for
from tracer.backward.emitters import SurfaceEmitter, PointEmitter
from tracer.backward.nee import NEE
from tracer.backward.tally import _ref_index
from tracer import spectral, dispersion
from tracer.optics_callables import scale_spectra

# Path states of backward rays (property caustic_state). START: no interaction yet. PRE: delta
# interactions only so far. Once a non-delta vertex is passed, *_C if the camera saw the first one
# directly, *_M if through delta interactions (mirror, glass); DIRECT_*: the last interaction was
# non-delta; CAUSTIC_*: delta interactions since the last non-delta one (emission reached then is
# light traced: dropped, always for _C, with photons for _M).
START, PRE, DIRECT_C, CAUSTIC_C, DIRECT_M, CAUSTIC_M = 0, 1, 2, 3, 5, 6
CAUSTIC, DIRECT = CAUSTIC_C, DIRECT_C # former names

def light_traced(emitter):
	return isinstance(emitter, (SurfaceEmitter, PointEmitter))

def next_state(state, delta):
	"""Path state after an interaction (delta: the sampled direction came from a delta part)."""
	out = N.empty(state.shape, dtype=int)
	pre = (state == START) | (state == PRE)
	cam = (state == DIRECT_C) | (state == CAUSTIC_C)
	out[pre] = N.where(delta[pre], PRE, N.where(state[pre] == START, DIRECT_C, DIRECT_M))
	out[cam] = N.where(delta[cam], CAUSTIC_C, DIRECT_C)
	mir = ~(pre | cam)
	out[mir] = N.where(delta[mir], CAUSTIC_M, DIRECT_M)
	return out

class Split(object):
	"""What a backward trace needs to know of the light tracing: which emission to drop, photons."""
	def __init__(self, photon_map=None):
		self.photon_map = photon_map

	def dropped(self, state):
		"""Emission of light-traced emitters reached in these states is counted by light tracing."""
		if self.photon_map is None:
			return state == CAUSTIC_C
		return (state == CAUSTIC_C) | (state == CAUSTIC_M)

class PhotonMap(object):
	"""
	Photons of the light tracer per surface: positions, incoming directions and powers (energy, or
	spectral density on the camera's grid), with a KD-tree per surface; k nearest photons per
	query. xp - array module of the trees: numpy (scipy.spatial.cKDTree) or cupy
	(cupyx.scipy.spatial.KDTree: built and queried on the GPU).
	"""
	def __init__(self, k, grid=None, xp=N):
		self.k = int(k)
		self.grid = grid
		self.xp = xp
		self._parts = {} # surface key -> lists
		self.trees = None

	def add(self, key, points, directions, power):
		self._parts.setdefault(key, []).append((points, directions, power))

	def build(self):
		if self.xp is N:
			from scipy.spatial import cKDTree
		else:
			from cupyx.scipy.spatial import KDTree
			# contiguous arrays: cupyx's KDTree (CuPy 14) returns wrong neighbours for transposed views
			cKDTree = lambda pts: KDTree(self.xp.ascontiguousarray(self.xp.asarray(pts)))
		self.trees = {}
		for key, parts in self._parts.items():
			pts = N.hstack([p[0] for p in parts])
			dirs = N.hstack([p[1] for p in parts])
			power = N.concatenate([p[2] for p in parts], axis=-1)
			self.trees[key] = (cKDTree(pts.T), pts, dirs, power)
		self._parts = None

	def radiance(self, key, points, d, normals, adapter, rays_grid=None):
		"""
		Radiance towards -d at the points (hits of backward rays with directions d) from the photons
		of surface key, through the adapter's non-delta part: (n,), or (len(rays_grid), n) spectral
		densities for spectral photons. None if the surface has no photons.
		"""
		entry = None if self.trees is None else self.trees.get(key)
		if entry is None:
			return None
		tree, pts, dirs, power = entry
		n = points.shape[1]
		k = min(self.k, pts.shape[1])
		if k < 2:
			return None
		if self.xp is N:
			dist, idx = tree.query(points.T, k=k)
		else: # on the GPU, the neighbours brought back
			dist, idx = (a.get() for a in tree.query(self.xp.ascontiguousarray(self.xp.asarray(points.T)), k=k))
		dist, idx = dist.reshape(n, k), idx.reshape(n, k)
		r2 = N.maximum(dist[:,-1]**2, 1e-300)
		side = N.sign(N.sum(d*normals, axis=0))
		spectral_power = power.ndim == 2
		if spectral_power and rays_grid is not None and not (len(rays_grid) == len(self.grid) and N.array_equal(rays_grid, self.grid)):
			from tracer import spectral
			power = spectral.resample(power, self.grid, rays_grid)
		total = 0.
		# the k-1 nearest photons in the disc reaching the k-th: (k-1)/(pi r_k^2) estimates the
		# density without bias for a uniform one (k/(pi r_k^2) overestimates it by k/(k-1))
		for j in range(k - 1):
			p = idx[:,j]
			w = -dirs[:,p] # towards the light
			same_side = N.sign(N.sum(dirs[:,p]*normals, axis=0)) == side
			cos = N.abs(N.sum(w*normals, axis=0))
			fc = adapter.f_cos(d, w, normals)
			f = fc/N.where(cos > 0., cos, 1.)*(same_side & (cos > 0.))
			total = total + f*power[...,p]
		return total/(N.pi*r2)

class _LightOptics(object):
	"""Optics of a surface during light tracing: connections to the camera, delta continuations."""
	def __init__(self, optics, tracer, key=None):
		from tracer.backward.wrappers import bare_optics
		self.original = optics
		self.tracer = tracer
		self.key = key
		if isinstance(optics, BiFacial):
			self._opt = BiFacial(_LightOptics(optics.OpticsCallable_front, tracer, key),
				_LightOptics(optics.OpticsCallable_back, tracer, key))
			self.adapter = None
		else:
			self._opt = bare_optics(optics)
			self.adapter = adapter_for(self._opt, adjoint=False)

	def __call__(self, geometry, rays, selector):
		a = self.adapter
		n = len(selector)
		if a is None or not n:
			return self._opt(geometry, rays, selector)
		# caustic_k: number of delta interactions before the first non-delta one, -1 after it
		k = rays.get_caustic_k(selector)
		a.prepare(rays, selector, geometry)
		d = rays.get_directions(selector)
		normals = geometry.get_normals()
		if a.nee and (k != 0).any():
			points = geometry.get_intersection_points_global()
			self.tracer.connect(rays, selector, k != 0, points, d, normals, a)
			self.tracer.store_photons(self.key, rays, selector, k != 0, points, d)
		outg = self._opt(geometry, rays, selector)
		n_out = outg.get_num_rays()
		if not n_out:
			return outg
		parents = outg.get_parents()
		if n_out == n:
			delta = N.asarray(a.sampled_delta(d, outg.get_directions(), normals), dtype=bool)
		else:
			delta = N.ones(n_out, dtype=bool)
		kp = rays.get_caustic_k(parents)
		# without a delta interaction first, the light path is the backward trace's: it ends here
		keep = ((kp != 0) | delta).astype(float)
		outg.set_energy(outg.get_energy()*keep)
		scale_spectra(outg, keep)
		outg.set_caustic_k(N.where(kp < 0, -1, N.where(delta, kp + 1, -1)))
		return outg

class CausticTracer(object):
	"""
	Light tracing of caustics into a camera's tally.

	n_rays - rays per light-traced emitter.
	"""
	def __init__(self, engine, camera, emitters, tally, n_rays, reps=100, min_energy=1e-10, accel=False,
			Kd_Tree=None, photon_map=None, scattering=False, backend='numpy', device=None):
		self.engine, self.camera, self.tally = engine, camera, tally
		self.scattering = scattering # the scene has scattering media: the rays need scat_coeff
		self.photon_map = photon_map
		self.emitters = [e for e in emitters if light_traced(e)]
		self.n_rays = int(n_rays)
		self.reps, self.min_energy, self.accel, self.Kd_Tree = reps, min_energy, accel, Kd_Tree
		self.backend, self.device = backend, device
		surfaces = engine._asm.get_surfaces()
		kd = (lambda: Kd_Tree if Kd_Tree is not None else getattr(engine, 'Kd_Tree', None)) if accel else None
		self.shadow = NEE(surfaces, [], {}, None, kd, lambda: getattr(engine, 'compiled_hit', None))
		cam = camera
		W, H = cam.resolution
		self.f, self.r, self.u = cam._frame()
		if cam.orthographic:
			self.hh = cam.height/2.
			self.hw = self.hh*W/H
		else:
			self.hw, self.hh = cam._image_plane()
		self.pixel_area = (2.*self.hw/W)*(2.*self.hh/H)

	def run(self):
		surfaces = self.engine._asm.get_surfaces()
		originals = [s._opt for s in surfaces]
		try:
			for s in surfaces:
				s._opt = _LightOptics(s._opt, self, id(s))
			for e in self.emitters:
				bundle = e.forward_bundle(self.n_rays, spectral_grid=self.camera.spectral_grid)
				n = bundle.get_num_rays()
				medium = e.ref_index if e.ref_index is not None else self.camera.ref_index
				if medium is None and e.medium is not None:
					medium = e.medium.index
				if medium is not None:
					grid = bundle.spectral_grid if spectral.is_hyperspectral(bundle) else None
					bundle.set_ref_index(N.full(n, dispersion.start_tag(medium, grid)))
				s_c = e.scat_coeff if e.scat_coeff is not None else getattr(self.camera, 'scat_coeff', None)
				if s_c is not None or self.scattering:
					bundle._create_property('scat_coeff', N.full(n, 0. if s_c is None else float(s_c)))
				m = e.medium if e.medium is not None else getattr(self.camera, 'medium', None)
				if m is not None:
					bundle.set_medium(m)
				bundle._create_property('caustic_k', N.zeros(n, dtype=int))
				self.engine.ray_tracer(bundle, reps=self.reps, min_energy=self.min_energy, tree=False,
					accel=self.accel, Kd_Tree=self.Kd_Tree, keep_last=False, backend=self.backend, device=self.device)
		finally:
			for s, o in zip(surfaces, originals):
				s._opt = o
		if self.photon_map is not None:
			self.photon_map.build()

	def store_photons(self, key, rays, selector, mask, points, d):
		"""Photons at the hits mask: power arriving (energy, or spectra on the camera grid)."""
		if self.photon_map is None or not mask.any():
			return
		sel = selector[mask]
		grid = self.camera.spectral_grid
		if grid is not None and rays.has_property('spectra') and rays.get_spectra() is not None:
			from tracer import spectral
			power = rays.get_spectra(sel)
			if not (len(rays.spectral_grid) == len(grid) and N.array_equal(rays.spectral_grid, grid)):
				power = spectral.resample(power, rays.spectral_grid, grid)
			power = N.array(power, dtype=float)
		else:
			power = N.array(rays.get_energy(sel), dtype=float)
		# per emitted ray: the map's powers are divided by nothing else (each light ray is one sample)
		self.photon_map.add(key, points[:,mask].copy(), d[:,mask].copy(), power)

	def connect(self, rays, selector, mask, points, d, normals, adapter):
		"""Score the light of the hits mask (after delta interactions) seen by the camera."""
		cam = self.camera
		W, H = cam.resolution
		n = len(selector)
		if cam.orthographic:
			w = N.tile(-self.f[:,None], (1, n))
			rel = points - cam.position[:,None]
			dist = N.dot(self.f, rel)
			x = N.dot(self.r, rel)/self.hw
			y = N.dot(self.u, rel)/self.hh
			ok = mask & (dist > 0.)
			geom = N.full(n, 1./self.pixel_area)
		else:
			v = cam.position[:,None] - points
			dist = N.sqrt(N.sum(v**2, axis=0))
			w = v/N.where(dist > 0., dist, 1.)
			c = -N.dot(self.f, w) # cosine to the camera axis
			ok = mask & (c > 0.) & (dist > 0.)
			cs = N.where(ok, c, 1.)
			x = -N.dot(self.r, w)/cs/self.hw
			y = -N.dot(self.u, w)/cs/self.hh
			geom = 1./(N.where(ok, dist, 1.)**2*self.pixel_area*cs**3)
		ok &= (N.abs(x) < 1.) & (N.abs(y) < 1.)
		j = N.clip(((x + 1.)/2.*W).astype(int), 0, W - 1)
		i = N.clip(((1. - y)/2.*H).astype(int), 0, H - 1)
		if cam.rows is not None:
			ok &= (i >= cam.rows[0]) & (i < cam.rows[1])
		if not ok.any():
			return
		fc = adapter.f_cos(d, w, normals)
		fc = fc*N.ones(n) if N.ndim(fc) < 2 else fc
		pos = N.any(fc > 0., axis=0) if fc.ndim == 2 else fc > 0.
		idx = N.flatnonzero(ok & pos)
		if not len(idx):
			return
		hit, t = self.shadow.first_hits(points[:,idx], w[:,idx])
		visible = (hit == -1) | (t >= dist[idx]*(1. - 1e-9))
		idx = idx[visible]
		if not len(idx):
			return
		g = geom[idx]
		gi = self.tally.index_factor(rays, selector[idx]) # (n_camera/n)**2, per node in dispersive media
		if gi is not None:
			g = g*gi
		bins = i[idx]*W + j[idx]
		sel = selector[idx]
		if rays.has_property('spectra') and rays.get_spectra() is not None and rays.spectral_grid is not None:
			grid = rays.spectral_grid
			spectra = rays.get_spectra(sel)*(fc[:,idx] if fc.ndim == 2 else fc[idx])*g
			from tracer import spectral
			self.tally.score_bins(bins, spectral.integrate(spectra, grid), spectra, grid)
		else:
			self.tally.score_bins(bins, rays.get_energy(sel)*fc[idx]*g)
