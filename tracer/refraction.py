"""
Refraction: the optics of a surface between two media (tracer.media), composed of parts as
optics_callables.Reflector is:

	Refractor(media=(Medium(1.), Medium(1.5, attenuation=200.)), interface=Smooth())

At each hit, the medium the ray came through is resolved (media.resolve), its volume acts on the
path to the surface (scattering may stop the ray on the way, media.scatter), the rays reaching the
surface go through the interface law, and every outgoing ray is attenuated along the path it
travelled in that medium (media.attenuate). The outgoing rays are in hit order, tagged with their
medium (and its ref_index and scat_coeff).

Interface laws (Fresnel reflection or refraction about a normal; the normal model is the law):
- Smooth(): the geometric normal.
- SlopeError(sigma, bi_var=False): Gaussian tilts of the normal, sampled (no density: no next-event
  estimation in backward tracing).
- Rough(alpha=.1, G='separable', normals=None): GGX microfacets (Walter et al. 2007,
  brdf.RoughDielectricBSDF), with an exact density; normals: an optional SlopeError of the
  macro-surface.

Smooth and SlopeError draw one outgoing ray per hit (reflected with the Fresnel probability), or
with single_ray=False both, weighted by R and 1 - R (CPU only, not grouped). Hyperspectral rays
crossing a dispersive interface are collapsed to one wavelength (smooth) or sampled with a
wavelength mixture (rough), see tracer.dispersion.
"""
import numpy as N
from tracer.array_module import to_numpy, xp_of
from tracer import optics, spectral, dispersion, brdf
from tracer import reflectance as rf
from tracer.ray_bundle import RayBundle
from tracer.media import Medium, resolve, scatter, attenuate, prop

class Smooth(object):
	"""Fresnel reflection or refraction about the geometric normal."""
	def perturb(self, normals):
		return normals

class SlopeError(Smooth):
	"""Fresnel reflection or refraction about normals tilted by Gaussian slope errors (radians)."""
	def __init__(self, sigma, bi_var=False):
		self.sigma = sigma
		self.bi_var = bi_var

	def perturb(self, normals):
		return rf.SlopeError(self.sigma, self.bi_var).perturb(normals)

class Rough(object):
	"""
	GGX microfacet reflection and refraction: alpha - roughness (number, or function of the
	incidence angle); G - Smith masking-shadowing form; normals - optional rf.SlopeError of the
	macro-surface.
	"""
	def __init__(self, alpha=0.1, G='separable', normals=None):
		self.alpha = alpha
		self.G = G
		self.normals = normals

def _medium(m):
	return m if isinstance(m, Medium) else Medium(m)

def _chunks(n, size):
	return [slice(i, min(i + size, n)) for i in range(0, n, size)]

def _fresnel_nodes(cos_i, n1, n2):
	"""Unpolarised Fresnel reflectance (1 for total internal reflection), broadcast over the arguments."""
	from tracer.optics_callables import _fresnel_nodes as f
	return f(cos_i, n1, n2)

class _Out(object):
	"""Outgoing rays of a call, gathered piece by piece and put in hit order."""
	def __init__(self):
		self.parts = []

	def add(self, loc, key, vertices, directions, energy, side, spectra=None):
		if len(loc):
			self.parts.append((loc, key, vertices, directions, energy, side, spectra))

class Refractor(object):
	"""
	media - the two media the surface separates (tracer.media.Medium; numbers are taken as
		Medium(number)); their order does not matter.
	interface - Smooth(), SlopeError(sigma) or Rough(alpha, G).
	single_ray - Smooth and SlopeError: one outgoing ray per hit (default), else the reflected and
		the refracted ones, weighted.
	"""
	CHUNK = 8192 # rays per evaluation of per-node quantities (memory)

	def __init__(self, media, interface=None, single_ray=True):
		self.media = tuple(_medium(m) for m in media)
		if len(self.media) != 2:
			raise ValueError('A Refractor separates two media')
		self.interface = Smooth() if interface is None else interface
		self.single_ray = bool(single_ray)
		if isinstance(self.interface, Rough):
			a, b = self.media
			n = (1., 1.5) if a.dispersive or b.dispersive else (N.real(complex(a.index)), N.real(complex(b.index)))
			self.model = brdf.RoughDielectricBSDF(n[0], n[1], self.interface.alpha, self.interface.G)
			self.normals = self.interface.normals
		# Attenuation along the paths (accountants read attenuations and spectral_attenuations). The
		# presets of the former non-absorbing classes turn it off: they ignored the media's k.
		self.attenuating = any(m.attenuates for m in self.media)
		self.attenuations = self.spectral_attenuations = None

	@property
	def dispersive(self):
		return any(m.dispersive for m in self.media)

	def on_device(self, rays):
		"""
		True if a call can run on a GPU (see TracerEngine.ray_tracer(optics_device=...)): one outgoing
		ray per hit. The indices of dispersive media are evaluated on the CPU; the scattering, Fresnel
		choice or microfacet sampling and the directions on the GPU (its own random numbers:
		statistical agreement with the CPU). Hyperspectral rays: the Fresnel reflectances at the
		wavelength nodes and the transmittances on the GPU, the spectra on the host (rough interfaces
		between dispersive media on the CPU).
		"""
		return self.single_ray

	def on_device_rays(self, hyperspectral=False):
		"""
		True if this optics can take rays kept on the GPU (TracerEngine.ray_tracer) and give its
		outgoing rays there: one ray per hit (indices of dispersive media evaluated on the host).
		"""
		return self.single_ray

	# Indices ------------------------------------------------------------------------------------

	def indices(self, rays, selector, side=None):
		"""
		Real indices of the incident and the other media: (n_wl, n) at the grid nodes for hyperspectral
		rays at a dispersive interface, (n,) otherwise; and the incident sides (0 or 1).
		"""
		if side is None:
			side = resolve(self.media, rays, selector)
		a, b = self.media
		if self.dispersive and spectral.is_hyperspectral(rays):
			grid = rays.spectral_grid
			m = xp_of(side).asarray(N.array([N.real(a.m(grid)), N.real(b.m(grid))])) # (2, n_wl)
			return m[side].T, m[1 - side].T, side
		xp = xp_of(side) # rays kept on the GPU: there
		if self.dispersive:
			wl = to_numpy(rays.get_wavelengths(selector))
			ma, mb = xp.asarray(N.real(a.m(wl))), xp.asarray(N.real(b.m(wl)))
		else:
			ma, mb = xp.full(len(selector), N.real(complex(a.index))), xp.full(len(selector), N.real(complex(b.index)))
		return xp.where(side == 0, ma, mb), xp.where(side == 0, mb, ma), side

	def mixture_pdf(self, theta_i, o, eta_i, eta_o, c):
		"""Rough, hyperspectral: density of the sampled directions o, sum over the nodes of c_k pdf_k."""
		xp = xp_of(o, c)
		out = xp.empty(o.shape[1])
		for s in _chunks(o.shape[1], self.CHUNK if xp is N else 8*self.CHUNK):
			out[s] = xp.sum(c[:,s]*self.model.pdf(theta_i[None,s], o[:,None,s], eta_i[:,s], eta_o[:,s]), axis=0)
		return out

	def node_values(self, theta_i, o, eta_i, eta_o):
		"""Rough, hyperspectral: BSDF values (n_wl, n) at the directions o with each node's indices."""
		xp = xp_of(o, eta_i)
		out = xp.empty(eta_i.shape)
		for s in _chunks(o.shape[1], self.CHUNK if xp is N else 8*self.CHUNK):
			out[:,s] = self.model.value(theta_i[None,s], o[:,None,s], eta_i[:,s], eta_o[:,s])
		return out

	def _complex_indices(self, rays, selector, side):
		"""Complex indices of the incident and the other media at the rays' wavelengths (one per ray)."""
		a, b = self.media
		xp = xp_of(side) # rays kept on the GPU: there
		if self.dispersive:
			wl = to_numpy(rays.get_wavelengths(selector))
			ma, mb = xp.asarray(a.m(wl)), xp.asarray(b.m(wl))
		else:
			ma, mb = xp.full(len(selector), a.index), xp.full(len(selector), b.index)
		return xp.where(side == 0, ma, mb), xp.where(side == 0, mb, ma)

	# Call ---------------------------------------------------------------------------------------

	def __call__(self, geometry, rays, selector):
		n = len(selector)
		if n == 0:
			return RayBundle().empty_bund()
		media = self.media
		side = resolve(media, rays, selector)
		inters = geometry.get_intersection_points_global()
		normals = geometry.get_normals()
		directions = rays.get_directions(selector)
		out = _Out()
		xp = getattr(geometry, 'xp', N) # CuPy for grouped hits with the engine's optics_device
		if xp is not N and not self.on_device(rays):
			xp = N
		self._xp = xp
		scat, points, dirs, _ = scatter(media, side, rays, selector, inters, xp=xp)
		rx = xp_of(side) # the rays' module (CuPy for rays kept on the GPU)
		if scat.any():
			loc = rx.flatnonzero(scat)
			out.add(loc, 0, points, dirs, rays.get_energy(selector[loc]), side[loc])
		reach = rx.flatnonzero(~scat)
		if len(reach):
			sub = selector[reach]
			args = (out, reach, rays, sub, directions[:,reach], normals[:,reach], inters[:,reach], side[reach])
			if isinstance(self.interface, Rough):
				self._rough(*args)
			elif self.dispersive and spectral.is_hyperspectral(rays):
				self._smooth_hyperspectral(*args)
			else:
				self._smooth(*args)
		outg = self._bundle(out, rays, selector)
		if self.attenuating:
			parent_side = side[self._loc]
			self.attenuations, self.spectral_attenuations = attenuate(media, parent_side, rays, outg, xp=xp)
		return outg

	def _bundle(self, out, rays, selector):
		"""The outgoing bundle in hit order (reflected before refracted for the same hit)."""
		parts = out.parts
		xp = xp_of(*[p[0] for p in parts]) # rays kept on the GPU: there
		loc = xp.concatenate([p[0] for p in parts])
		key = xp.concatenate([xp.full(len(p[0]), p[1]) for p in parts])
		order = xp.lexsort(xp.stack((key, loc)))
		loc = loc[order]
		self._loc = loc
		cat = lambda i: xp.concatenate([p[i] for p in parts], axis=-1)[..., order]
		vertices, dirs, energy, side = cat(2), cat(3), cat(4), cat(5)
		props = {}
		if spectral.is_hyperspectral(rays):
			S = [p[6] if p[6] is not None else rays.get_spectra(selector[p[0]]) for p in parts]
			dtype = rays.get_spectra().dtype
			props['spectra'] = xp.concatenate([xp.asarray(s, dtype=dtype) for s in S], axis=-1)[:, order]
		elif prop(rays, 'spectra') is not None: # spectra without a grid: kept with the energy
			props['spectra'] = rays.get_spectra(selector[loc])*N.where(rays.get_energy(selector[loc]) != 0.,
				energy/N.where(rays.get_energy(selector[loc]) != 0., rays.get_energy(selector[loc]), 1.), 0.)
		sel = selector[loc]
		ref = xp.empty(len(loc), dtype=complex if any(N.iscomplexobj(N.asarray(m.index)) or m.dispersive for m in self.media)
			else float)
		tags = xp.empty(len(loc), dtype=int)
		for k, m in enumerate(self.media):
			these = xp.flatnonzero(side == k)
			if len(these):
				ref[these] = self._entering(m, rays, sel[these], props.get('spectra', None), these)
				tags[these] = m.tag
		props['ref_index'] = ref
		props['medium_tag'] = tags
		if any(m.scattering is not None for m in self.media): # else the rays keep theirs, as before
			props['scat_coeff'] = xp.asarray(N.array([m.scat_coeff for m in self.media]))[side]
		return rays.inherit(sel, vertices=vertices, direction=dirs, energy=energy, parents=sel, **props)

	@staticmethod
	def _entering(medium, rays, sel, spectra, these):
		"""ref_index of outgoing rays in medium (sel: their parents), per the convention of tracer.dispersion."""
		xp = xp_of(sel)
		if not medium.dispersive:
			return xp.full(len(sel), medium.index)
		if spectra is not None and spectral.is_hyperspectral(rays):
			lam = dispersion.tag_wavelengths(spectra[:, these], rays.spectral_grid)
			return xp.asarray(medium.m(to_numpy(lam))) # materials on the host
		return xp.asarray(medium.m(to_numpy(rays.get_wavelengths(sel)))) # materials on the host

	# Smooth -------------------------------------------------------------------------------------

	def _smooth(self, out, loc, rays, sel, directions, normals, inters, side):
		"""Fresnel choice, one wavelength per ray (or wavelength-independent indices)."""
		m1, m2 = self._complex_indices(rays, sel, side)
		xp = getattr(self, '_xp', N)
		if xp is not N: # on the GPU: the Fresnel choice and the directions
			self._smooth_on_device(xp, out, loc, rays, sel, directions, normals, inters, side, m1, m2)
			return
		normals = self.interface.perturb(normals)
		refr, out_dirs = optics.refractions(N.real(m1), N.real(m2), directions, normals)
		R = N.ones(len(sel))
		R[refr] = optics.fresnel(directions[:,refr], normals[:,refr], m1[refr], m2[refr])
		energy = rays.get_energy(sel)
		poly = spectral.is_hyperspectral(rays)
		if self.single_ray:
			refl = N.random.uniform(size=R.shape) <= R
			dirs_refr = N.zeros((3, len(sel)))
			dirs_refr[:,refr] = out_dirs
			t = ~refl
			out.add(loc[refl], 0, inters[:,refl], optics.reflections(directions[:,refl], normals[:,refl]),
				energy[refl], side[refl])
			out.add(loc[t], 1, inters[:,t], dirs_refr[:,t], energy[t], 1 - side[t])
			return
		S = rays.get_spectra(sel) if poly else None
		out.add(loc, 0, inters, optics.reflections(directions, normals), energy*R, side,
			None if S is None else S*R)
		out.add(loc[refr], 1, inters[:,refr], out_dirs, energy[refr]*(1. - R[refr]), 1 - side[refr],
			None if S is None else S[:,refr]*(1. - R[refr]))

	def _smooth_on_device(self, xp, out, loc, rays, sel, directions, normals, inters, side, m1, m2):
		"""_smooth (one ray per hit) with the arithmetic and draws on the array module xp."""
		from tracer.array_module import to_numpy
		d = xp.asarray(directions)
		nn = self.interface.perturb(xp.asarray(normals))
		m1, m2 = xp.asarray(m1), xp.asarray(m2)
		refr, out_dirs = optics.refractions(xp.real(m1), xp.real(m2), d, nn)
		R = xp.ones(len(sel))
		R[refr] = xp.real(optics.fresnel(d[:,refr], nn[:,refr], m1[refr], m2[refr]))
		refl = xp.random.uniform(size=len(sel)) <= R
		dirs = xp.zeros((3, len(sel)))
		dirs[:,refr] = out_dirs
		dirs = xp.where(refl[None,:], optics.reflections(d, nn), dirs)
		if xp_of(side) is N: # rays on the host: results there
			refl, dirs = to_numpy(refl), to_numpy(dirs)
		energy = rays.get_energy(sel)
		t = ~refl
		out.add(loc[refl], 0, inters[:,refl], dirs[:,refl], energy[refl], side[refl])
		out.add(loc[t], 1, inters[:,t], dirs[:,t], energy[t], 1 - side[t])

	def _smooth_hyperspectral(self, out, loc, rays, sel, directions, normals, inters, side):
		"""
		Hyperspectral rays at a dispersive interface (unbiased, see tracer.dispersion): Fresnel R_k at
		every node; reflected rays keep their spectrum (reweighted), refracted ones are collapsed to
		one node.
		"""
		grid = rays.spectral_grid
		S = rays.get_spectra(sel)
		rx = xp_of(S) # the rays' module: CuPy for rays kept on the GPU (everything there)
		n, K = len(sel), len(grid)
		mk = [m.m(grid) for m in self.media] # materials on the host
		mk_r = [rx.asarray(m) for m in mk]
		def indices(nodes, rays_):
			s0 = side[rays_] == 0
			return rx.where(s0, mk_r[0][nodes], mk_r[1][nodes]), rx.where(s0, mk_r[1][nodes], mk_r[0][nodes])
		normals = self.interface.perturb(normals)
		cos_i = rx.abs(rx.sum(directions*normals, axis=0))
		j1 = dispersion.single_node(S)
		one, many = rx.flatnonzero(j1 >= 0), rx.flatnonzero(j1 < 0)
		P = rx.ones(n)
		R1 = rx.ones(len(one))
		if len(one):
			R1 = _fresnel_nodes(cos_i[one], *indices(j1[one], one))
			P[one] = R1
		Rm = rx.ones((K, len(many)))
		w = rx.asarray(dispersion.trapezoid(grid))[:,None]
		xp = getattr(self, '_xp', N)
		if rx is N and xp is not N and len(many): # host rays, optics on the GPU: the reflectances there
			mk_d = [xp.asarray(m) for m in mk]
			for c0 in range(0, len(many), 65536):
				c = many[c0:c0 + 65536]
				s0 = xp.asarray(side[c] == 0)[None,:]
				n1, n2 = xp.where(s0, mk_d[0][:,None], mk_d[1][:,None]), xp.where(s0, mk_d[1][:,None], mk_d[0][:,None])
				Rm[:, c0:c0 + len(c)] = to_numpy(_fresnel_nodes(xp.asarray(cos_i[c]), n1, n2))
		else:
			chunk = 8192 if rx is N else 65536
			for c0 in range(0, len(many), chunk):
				c = many[c0:c0 + chunk]
				Rm[:, c0:c0 + len(c)] = _fresnel_nodes(cos_i[c], *indices(rx.arange(K)[:,None], c[None,:]))
		if len(many):
			Sm = S[:, many]
			E = rx.sum(w*Sm, axis=0)
			P[many] = rx.where(E > 0., rx.sum(w*Sm*Rm, axis=0)/rx.where(E > 0., E, 1.), 1.)
		u = dispersion.strata(rays, sel)
		f_refl, f_refr = rx.ones((K, n)), rx.ones((K, n))
		if self.single_ray:
			refl = rx.random.uniform(size=n) < P
			if len(many):
				Pm = P[many]
				f_refl[:, many] = Rm/rx.where(Pm > 0., Pm, 1.)
				f_refr[:, many] = (1. - Rm)/rx.where(Pm < 1., 1. - Pm, 1.)
			trans = ~refl
		else:
			refl = rx.ones(n, dtype=bool)
			f_refl[:, one] = R1; f_refr[:, one] = 1. - R1
			f_refl[:, many] = Rm; f_refr[:, many] = 1. - Rm
			trans = rx.any(f_refr*S > 0., axis=0)
		if refl.any():
			S_refl = (S[:, refl]*f_refl[:, refl]).astype(S.dtype, copy=False)
			out.add(loc[refl], 0, inters[:, refl], optics.reflections(directions[:, refl], normals[:, refl]),
				spectral.integrate(S_refl, grid), side[refl], S_refl)
		if trans.any():
			S_refr = S[:, trans]*f_refr[:, trans]
			j, S_col = dispersion.collapse(S_refr.astype(S.dtype, copy=False), grid, None if u is None else u[trans])
			n1, n2 = indices(j, rx.flatnonzero(trans))
			refr, dirs = optics.refractions(n1.real, n2.real, directions[:, trans], normals[:, trans])
			assert bool(refr.all()) # the drawn node has 1 - R > 0: it refracts
			out.add(loc[trans], 1, inters[:, trans], dirs, spectral.integrate(S_col, grid), 1 - side[trans], S_col)

	# Rough --------------------------------------------------------------------------------------

	def _rough(self, out, loc, rays, sel, directions, normals, inters, side):
		"""GGX microfacets: one direction per hit; per node weights for hyperspectral dispersive rays."""
		eta_i, eta_o, _ = self.indices(rays, sel, side)
		poly = spectral.is_hyperspectral(rays)
		# CuPy on the GPU: the sampling (indices from the CPU); rays kept on the GPU: everything there
		rx = xp_of(side)
		xp = rx if rx is not N else (N if poly and self.dispersive else getattr(self, '_xp', N))
		if xp is not N:
			directions, normals, eta_i, eta_o = (xp.asarray(a) for a in (directions, normals, eta_i, eta_o))
		if self.normals is not None:
			normals = self.normals.perturb(normals)
		t, b, nn, cos_i = rf.local_frames(directions, normals)
		w_i = xp.array([xp.sqrt(xp.clip(1. - cos_i**2, 0., 1.)), xp.zeros(len(sel)), cos_i])
		energy = rays.get_energy(sel)
		poly = spectral.is_hyperspectral(rays)
		if not (poly and self.dispersive):
			w_o, weight, trans = self.model.sample_local(w_i, eta_i, eta_o)
			back = to_numpy if xp_of(side) is N else (lambda a: a) # results on the rays' module
			dirs, weight, trans = (back(a) for a in (rf.to_global(t, b, nn, w_o), weight, trans))
			S = rays.get_spectra(sel)*weight if poly else None
			out.add(loc, 0, inters, dirs, energy*weight, xp_of(side).where(trans, 1 - side, side), S)
			return
		grid = rays.spectral_grid
		S = rays.get_spectra(sel)
		ray = xp.arange(len(sel))
		c = dispersion.node_probabilities(S, grid)
		k = dispersion.draw_nodes(c)
		w_o, g, trans = self.model.sample_local(w_i, eta_i[k, ray], eta_o[k, ray])
		theta_i = xp.arccos(xp.clip(cos_i, -1., 1.))
		f = self.node_values(theta_i, w_o, eta_i, eta_o)
		p = self.mixture_pdf(theta_i, w_o, eta_i, eta_o, c)
		ok = (g > 0.) & (p > 0.) # samples on the wrong side of the macro-surface are absorbed
		weight = xp.where(ok[None,:], f*xp.abs(w_o[2])[None,:]/xp.where(ok, p, 1.)[None,:], 0.)
		spectra = S*weight
		out.add(loc, 0, inters, rf.to_global(t, b, nn, w_o), spectral.integrate(spectra, grid),
			xp.where(trans, 1 - side, side), spectra)
