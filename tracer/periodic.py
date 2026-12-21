"""
Periodic boundary: a surface of a unit cell whose rays are carried to the opposite face, at a
distance period along the surface normal (periodic repetition of the cell).

	Periodic(period, medium=None)

Each hitting ray gives two outgoing rays: a stopped copy at the hit, with no energy (so that a
rendering draws no path across the cell), and the translated ray, with the same direction and
energy. With a medium (tracer.media), the volume acts on the path to the boundary: rays may
scatter on the way (the scattered ray then replaces both copies), and the path is attenuated. The
path left before the next scattering is carried by the translated rays (imaginary part of their
scattering coefficient), so that crossing the boundary does not change the distance travelled
between scattering events. Outgoing rays are in hit order.
"""
import numpy as N
from tracer import spectral
from tracer.ray_bundle import RayBundle
from tracer.media import Medium, RaysMedium, resolve, scatter, attenuate, prop, tag

class Periodic(object):
	"""
	period - distance of repetition (scene units) along the surface normal.
	medium - None (no volume: rays carrying a scattering coefficient raise), a tracer.media.Medium
		(rays must be in it, or untagged), or a RaysMedium (the rays' own medium, with the given
		attenuation and scattering: the former periodic optics).
	"""
	def __init__(self, period, medium=None):
		self.period = period
		self.medium = medium
		self.attenuations = self.spectral_attenuations = None

	def on_device_rays(self, hyperspectral=False):
		"""Rays kept on the GPU (TracerEngine.ray_tracer) are processed there."""
		return True

	def __call__(self, geometry, rays, selector):
		n = len(selector)
		if n == 0:
			return RayBundle().empty_bund()
		from tracer.array_module import xp_of
		xp = xp_of(selector) # CuPy for rays kept on the GPU: everything there
		m = self.medium
		inters = geometry.get_intersection_points_global()
		directions = rays.get_directions(selector)
		energy = rays.get_energy(selector)
		s_c = prop(rays, 'scat_coeff', selector)
		keep = m is not None and m.scattering is not None
		if m is None:
			if s_c is not None and bool(xp.any(s_c.real != 0.)):
				raise ValueError('Rays in a scattering medium reach a periodic boundary without a medium: '
					'give it the medium (Periodic(period, medium))')
			scat, to_scatter = xp.zeros(n, dtype=bool), None
		else:
			side = resolve((m,), rays, selector)
			# on the GPU for rays kept there (scatter follows them), on the CPU otherwise
			scat, points, dirs, to_scatter = scatter((m,), side, rays, selector, inters, keep_path_lengths=keep)
		hs = xp.flatnonzero(scat)
		ns = xp.flatnonzero(~scat)
		# parts: scattered (key 0), stopped (1) and translated (2) copies
		loc = xp.concatenate((hs, ns, ns))
		keys = xp.concatenate((xp.zeros(len(hs), dtype=int), xp.ones(len(ns), dtype=int), xp.full(len(ns), 2)))
		order = xp.lexsort(xp.stack((keys, loc)))
		loc = loc[order]
		cat = lambda a, b, c: xp.concatenate((a, b, c), axis=-1)[..., order]
		none = xp.zeros((3, 0))
		vertices = cat(points if len(hs) else none, inters[:,ns], inters[:,ns] + self.period*geometry.get_normals()[:,ns])
		ends = cat(points if len(hs) else none, inters[:,ns], inters[:,ns]) # of the paths in the medium
		props = dict(vertices=vertices, direction=cat(dirs if len(hs) else none, directions[:,ns], directions[:,ns]),
			energy=cat(energy[hs], xp.zeros(len(ns)), energy[ns]), parents=selector[loc])
		S = prop(rays, 'spectra', selector)
		if S is not None:
			props['spectra'] = cat(S[:,hs], xp.zeros((S.shape[0], len(ns)), dtype=S.dtype), S[:,ns])
		if keep:
			left = s_c[ns].real + 1j*to_scatter[~scat] if s_c is not None else N.real(m.scat_coeff) + 1j*to_scatter[~scat]
			real = s_c[hs].real if s_c is not None else xp.full(len(hs), m.scat_coeff)
			props['scat_coeff'] = cat(real.astype(complex), left, left)
		outg = rays.inherit(selector[loc], **props)
		if m is not None:
			if m.attenuates:
				self.attenuations, self.spectral_attenuations = attenuate((m,), xp.zeros(len(loc), dtype=int), rays, outg,
					path_ends=ends, xp=getattr(geometry, 'xp', N))
			else:
				self.attenuations = xp.zeros(len(loc))
				self.spectral_attenuations = xp.zeros(props['spectra'].shape) \
					if S is not None and spectral.is_hyperspectral(rays) else None
			tag(outg, m)
		return outg
