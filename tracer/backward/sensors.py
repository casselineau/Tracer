"""
Sensors: where backward rays start. A sensor samples the quantity it measures (importance):
positions uniform on its area A, directions cosine-weighted over the sensed hemisphere, so that
each of the N rays starts with the weight A*pi/N and the scores are fluxes in W.
"""
import numpy as N
from tracer.ray_bundle import RayBundle
from tracer.flat_surface import RectPlateGM, RoundPlateGM
from tracer.cylinder import FiniteCylinder
from tracer.backward._vectors import cosine_hemisphere
from tracer.backward.tally import Tally
from tracer.backward.wrappers import bare_optics

def _bins(geometry, bins):
	"""
	Built-in bin layouts (local coordinates), as the geometries' fluxmaps:
	RectPlateGM (nx, ny) on x, y; RoundPlateGM (nr, nphi) on the radius and the angle from +x;
	FiniteCylinder (nz, nphi) on z and the angle from +x.
	Returns a function of the local points giving their bin index, the bin areas and the shape.
	"""
	n1, n2 = bins
	if type(geometry) is RectPlateGM:
		w, h = geometry.width, geometry.height
		def index(p):
			i = N.clip(((p[0] + w/2.)/w*n1).astype(int), 0, n1 - 1)
			j = N.clip(((p[1] + h/2.)/h*n2).astype(int), 0, n2 - 1)
			return i*n2 + j
		return index, N.full(n1*n2, w*h/(n1*n2)), (n1, n2)
	if type(geometry) is RoundPlateGM:
		Ri = 0. if geometry._Ri is None else geometry._Ri
		Re = geometry._Re
		r_edges = N.linspace(Ri, Re, n1 + 1)
		def index(p):
			r = N.sqrt(p[0]**2 + p[1]**2)
			phi = N.arctan2(p[1], p[0]) % (2.*N.pi)
			i = N.clip(N.searchsorted(r_edges, r, side='right') - 1, 0, n1 - 1)
			j = N.clip((phi/(2.*N.pi)*n2).astype(int), 0, n2 - 1)
			return i*n2 + j
		areas = N.repeat(N.pi*(r_edges[1:]**2 - r_edges[:-1]**2)/n2, n2)
		return index, areas, (n1, n2)
	if type(geometry) is FiniteCylinder:
		hh = geometry._half_h
		a0, a1 = geometry._ang_range
		def index(p):
			i = N.clip(((p[2] + hh)/(2.*hh)*n1).astype(int), 0, n1 - 1)
			phi = N.arctan2(p[1], p[0]) % (2.*N.pi)
			j = N.clip(((phi - a0)/(a1 - a0)*n2).astype(int), 0, n2 - 1)
			return i*n2 + j
		area = geometry.area()
		return index, N.full(n1*n2, area/(n1*n2)), (n1, n2)
	raise ValueError('No built-in bins for %s: give bins as a function (see SurfaceSensor)' % type(geometry).__name__)

class SurfaceSensor(object):
	"""
	Measures the flux reaching a surface (or crossing it, for a virtual surface not in the
	scene), on one side, binned on the surface.

	Arguments:
	surface - a Surface; it may be part of the traced scene (e.g. a receiver) or not (a virtual
		aperture; give its location/rotation as for any surface).
	n_rays - number of backward rays per trace (batch).
	bins - None: one bin (the whole surface); (n1, n2): built-in layout for RectPlateGM,
		RoundPlateGM and FiniteCylinder (see _bins); or a function of the local sample points
		(3 by n) returning (bin index array, bin areas array, shape).
	side - 'front': light arriving on the side of the surface normal (local +z for flat
		surfaces, away from the axis or centre for quadrics), 'back': on the other side.
	absorbed - weight the rays with the absorptance of the surface's optics at their direction
		(optics with the AngularVariation interface): the result is the absorbed flux instead of
		the incident flux.
	ref_index - refractive index of the medium the rays start in (needed by refractive optics).
	"""
	def __init__(self, surface, n_rays, bins=None, side='front', absorbed=False, ref_index=None):
		if side not in ('front', 'back'):
			raise ValueError("side must be 'front' or 'back'")
		self.surface = surface
		self.n_rays = int(n_rays)
		self.bins = bins
		self.side = side
		self.absorbed = absorbed
		self.ref_index = ref_index

	def generate(self):
		"""
		Returns the backward RayBundle (with a sample_id property), its Tally, the bin areas
		and the bins shape.
		"""
		n = self.n_rays
		g = self.surface.get_geometry_manager()
		local, normals_local, area = g.sample(n)
		if self.bins is None:
			index, areas, shape = (lambda p: N.zeros(p.shape[1], dtype=int)), N.array([area]), (1,)
		elif callable(self.bins):
			index = lambda p: self.bins(p)[0]
			_, areas, shape = self.bins(local)
		else:
			index, areas, shape = _bins(g, self.bins)
		bin_of_sample = index(local)
		# Sort samples by bin, so sample ids follow the bins.
		order = N.argsort(bin_of_sample, kind='stable')
		local, normals_local, bin_of_sample = local[:,order], normals_local[:,order], bin_of_sample[order]

		frame = self.surface._temp_frame
		R, t = frame[:3,:3], frame[:3,3]
		points = N.dot(R, local) + t[:,None]
		normals = N.dot(R, normals_local)
		if self.side == 'back':
			normals = -normals
		dirs = cosine_hemisphere(normals)
		energy = N.full(n, area*N.pi/n)
		if self.absorbed:
			opt = bare_optics(self.surface.get_optics_manager())
			if not hasattr(opt, 'reflected_fraction'):
				raise ValueError('absorbed=True needs optics with a reflected_fraction() (AngularVariation)')
			energy *= 1. - opt.reflected_fraction(-dirs, normals)
		bundle = RayBundle(vertices=points, directions=dirs, energy=energy, sample_id=N.arange(n),
			ref_index=None if self.ref_index is None else N.full(n, float(self.ref_index)))
		return bundle, Tally(bin_of_sample, N.size(areas)), N.asarray(areas, dtype=float), shape
