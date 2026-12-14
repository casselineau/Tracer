"""
Export of a Tracer scene, with its results, to shareable 3D files (see mesh_io for the formats).

Every drawn surface becomes a mesh in global coordinates, named after the surface and grouped
by the assemblies and objects that hold it. Its faces are the fluxmap cells, with per-face data:

- cell: index of the cell in the surface's fluxmap (row-major over its mesh);
- flux: absorbed flux (W/m2) and power: absorbed power (W), on surfaces with a fluxmap;
- area: cell area (m2), exact where the geometry gives it;
- band_flux: flux in each wavelength band (W/m2, one component per band), when bands are
  given and the surface has spectral hits;
- spectrum: the exact spectral flux (W/m2/nm) at the wavelength nodes of polychromatic
  results, one component per node (repeated wavelengths: the values just below and above a
  jump), with spectra=True;
- shown: from the explorer, when its fluxmap shows a spectral view (a band, a wavelength,
  a weighted average, the mean wavelength), the values shown (field data 'shown': what).

and metadata: surface name, place in the scene, geometry and optics classes, absorbed power,
the bands and wavelength nodes. Face colours are the fluxmap colours (or the surface colour);
from the interactive explorer, the colours shown on screen.

	from ray_trace_utils.scene_export import export_scene
	export_scene('scene.vtm', engine, resolution=20) # ParaView, all data
	export_scene('scene.glb', engine)                 # browsers, Blender, PowerPoint
	Renderer(engine).explorer_state.export_scene('view.glb') # what the explorer shows

TO CHECK: the exported files have not yet been opened by another program (ParaView,
Blender, a glTF viewer...); see mesh_io.
"""
import numpy as N

from ray_trace_utils import mesh_io

def _containers(scene):
	"""The top assembly or object of a scene: a TracerEngine, Renderer, Assembly, AssembledObject or Surface."""
	if hasattr(scene, 'sim'):
		scene = scene.sim
	if hasattr(scene, '_asm'):
		scene = scene._asm
	return scene

def surfaces_of(scene):
	"""[(surface, parents, index)] of a scene, parents as (container, index in its parent), outermost first."""
	from tracer.surface import Surface
	top = _containers(scene)
	out = []
	def walk(c, parents):
		if isinstance(c, Surface):
			out.append((c, parents, None))
			return
		for k, a in enumerate(getattr(c, '_assemblies', [])):
			walk(a, parents + ((a, k),))
		for k, o in enumerate(getattr(c, '_objects', [])):
			walk(o, parents + ((o, k),))
		for k, s in enumerate(getattr(c, 'surfaces', None) or []):
			out.append((s, parents, k))
	walk(top, ((top, None),) if not isinstance(top, Surface) else ())
	return out

def _label(c, k):
	name = getattr(c, 'name', None)
	kind = {'Assembly': 'assembly', 'AssembledObject': 'object'}.get(type(c).__name__, type(c).__name__)
	if name:
		return str(name)
	return kind if k is None else '%s %i' % (kind, k)

def _surface_name(surface, index):
	return getattr(surface, 'name', None) or '%s %s' % (type(surface.get_geometry_manager()).__name__,
		'' if index is None else index)

def _place(parents, surface, index):
	parts = [_label(c, k) for c, k in parents]
	return ' / '.join(parts + [_surface_name(surface, index).strip()])

def _frame(surface, parents):
	f = getattr(surface, '_temp_frame', None)
	if f is not None:
		return f
	M = N.eye(4)
	for c, k in parents:
		M = N.dot(M, c.get_transform())
	return N.dot(M, surface.get_transform())

def _resolution(surface, resolution):
	return resolution if getattr(surface, 'resolution', None) is None else surface.resolution

def surface_meshes(surface, resolution=None, parents=(), index=None, bands=None, spectra=True,
		infinite_size=None):
	"""
	mesh_io.Mesh list of one surface (one per mesh of its geometry), in global coordinates,
	with the per-face data and metadata described in the module docstring. Faces get no colour
	here (see scene_meshes()); face_flux keeps the flux per face (None: no fluxmap).
	"""
	from tracer.CoIn_rendering import spectral
	g = surface.get_geometry_manager()
	arrays = g.get_scene_graph(resolution, frame=getattr(surface, '_temp_frame', None))
	if not len(arrays) and infinite_size is not None and hasattr(g, 'infinite_mesh'):
		arrays = g.infinite_mesh(infinite_size)
	arrays = [N.asarray(a, dtype=float) for a in arrays]
	grids = [arrays[k:k+3] for k in range(0, len(arrays) - 2, 3)]
	if not grids:
		return []
	face_counts = [(X.shape[0] - 1)*(X.shape[1] - 1) for X, Y, Z in grids]
	flux = surface._render_flux(resolution, face_counts)
	areas = spectral.cell_areas(surface, resolution)
	hits = spectral.spectral_hits(surface) if (bands is not None or spectra) else None
	band_cells = spectral.cell_spectra(surface, bands, resolution, hits) if bands is not None and hits is not None else None
	nodes = spectral.cell_node_spectra(surface, resolution, hits) if spectra and hits is not None \
		and hits['kind'] == 'polychromatic' else None
	o = surface.get_optics_manager()
	absorbed = None
	if hasattr(o, 'get_all_hits'):
		try:
			absorbed = float(N.sum(o.get_all_hits()[0]))
		except Exception:
			absorbed = None
	F = _frame(surface, parents)
	name = _surface_name(surface, index).strip()
	path = tuple(_label(c, k) for c, k in parents)
	meshes = []
	for mi, (X, Y, Z) in enumerate(grids):
		nr, nc = X.shape
		valid = N.isfinite(X) & N.isfinite(Y) & N.isfinite(Z)
		face_ok = (valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]).ravel()
		if not face_ok.any():
			continue
		cells = N.flatnonzero(face_ok)
		i, j = N.divmod(cells, nc - 1)
		quads = N.c_[i*nc + j, i*nc + j + 1, (i + 1)*nc + j + 1, (i + 1)*nc + j]
		used, inv = N.unique(quads, return_inverse=True)
		P = N.c_[X.ravel(), Y.ravel(), Z.ravel()][used]
		P = (N.dot(F[:3, :3], P.T) + F[:3, 3:4]).T
		cd = dict(cell=cells.astype(N.int64))
		quad_area = spectral.quad_areas(N.where(valid, X, 0.), N.where(valid, Y, 0.), N.where(valid, Z, 0.))[face_ok]
		area = areas[mi][cells] if areas is not None and mi < len(areas) and len(areas[mi]) == face_counts[mi] else quad_area
		cd['area'] = area
		face_flux = None
		if flux is not None:
			face_flux = flux[mi][cells]
			cd['flux'] = face_flux
			cd['power'] = face_flux*area
		fd = dict(surface=name, place=_place(parents, surface, index), geometry=type(g).__name__,
			optics=type(o).__name__, mesh_index=float(mi))
		if absorbed is not None:
			fd['absorbed_W'] = absorbed
		if band_cells is not None and mi < len(band_cells) and len(band_cells[mi]) == face_counts[mi]:
			cd['band_flux'] = N.asarray(band_cells[mi])[cells]
			fd['band_lo_m'], fd['band_hi_m'] = N.asarray(bands.lo, float), N.asarray(bands.hi, float)
		if nodes is not None:
			(x, sides), cs = nodes
			if mi < len(cs) and len(cs[mi]) == face_counts[mi]:
				cd['spectrum'] = N.asarray(cs[mi])[cells]*1e-9 # W/m2/m -> W/m2/nm
				fd['wavelengths_nm'] = N.asarray(x)*1e9
				fd['wavelength_sides'] = N.asarray(sides, float)
		m = mesh_io.Mesh(P, inv.reshape(quads.shape), name if len(grids) == 1 else '%s %i' % (name, mi),
			cd, None, fd, path)
		m.face_flux, m.mesh_index, m.base_color = face_flux, mi, surface._render_material().get('diffuseColor')
		meshes.append(m)
	return meshes

def scene_meshes(scene, resolution=None, bands=None, spectra=True, cmap='viridis', vmin=None, vmax=None,
		infinite_size=None):
	"""
	mesh_io.Mesh list of every surface of scene (a TracerEngine, Renderer, Assembly,
	AssembledObject or Surface), coloured by their flux over [vmin, vmax] (None: the scene's
	range) with cmap; surfaces without a fluxmap get their own colour.
	"""
	from tracer.surface import face_colors
	meshes = []
	for s, parents, k in surfaces_of(scene):
		meshes += surface_meshes(s, _resolution(s, resolution), parents, k, bands, spectra, infinite_size)
	fl = [m.face_flux for m in meshes if m.face_flux is not None and len(m.face_flux)]
	lo = vmin if vmin is not None else (min(f.min() for f in fl) if fl else 0.)
	hi = vmax if vmax is not None else (max(f.max() for f in fl) if fl else 1.)
	for m in meshes:
		if m.face_flux is not None:
			m.colors = face_colors(m.face_flux, lo, hi, False, cmap)[0]
		else:
			m.colors = N.tile(N.asarray(m.base_color if m.base_color is not None else (.7, .7, .7), float).ravel()[:3],
				(len(m.faces), 1))
	return meshes

def explorer_meshes(explorer, entries=None, spectra=True):
	"""
	mesh_io.Mesh list of the surfaces of an interactive explorer (all, or entries) at their
	current resolutions, with the colours shown, and the band fluxes of its bands.
	"""
	from pivy import coin
	bands = explorer.ensure_bands() if explorer.has_spectra() else None
	meshes = []
	for e in (explorer.registry if entries is None else entries):
		if explorer.is_stored(e): # exported results opened again: their meshes, as stored
			for me in e.meshes:
				m = me.stored
				out = mesh_io.Mesh(m.vertices, m.faces, m.name, m.cell_data, explorer.face_rgb(me)[:len(m.faces)]
					if me.binding.value.getValue() == coin.SoMaterialBinding.PER_FACE else
					N.tile(explorer.face_rgb(me)[0], (len(m.faces), 1)), m.field_data, m.path)
				view = getattr(explorer, 'flux_view', dict(kind='total'))
				if view['kind'] not in ('total', 'exported') and me.flux is not None and len(me.flux) == len(m.faces):
					out.cell_data['shown'] = N.asarray(me.flux, dtype=float)
					out.field_data['shown'] = explorer.label
				meshes.append(out)
			continue
		ms = surface_meshes(e.surface, explorer.resolution_of(e), e.parents, e.index, bands, spectra)
		shown = dict((m.mesh_index, m) for m in e.meshes)
		for m in ms:
			me = shown.get(m.mesh_index)
			rgb = None
			if me is not None:
				shown_rgb = explorer.face_rgb(me) # face-on colours, whatever the lighting
				if len(shown_rgb) >= len(m.faces) and me.binding.value.getValue() == coin.SoMaterialBinding.PER_FACE:
					rgb = shown_rgb[:len(m.faces)]
				else:
					rgb = N.tile(shown_rgb[0], (len(m.faces), 1))
			m.colors = rgb if rgb is not None and len(rgb) == len(m.faces) else \
				N.tile(N.asarray(m.base_color, float).ravel()[:3], (len(m.faces), 1))
			view = getattr(explorer, 'flux_view', dict(kind='total'))
			if view['kind'] != 'total' and me is not None and me.flux is not None and len(me.flux) == len(m.faces):
				m.cell_data['shown'] = N.asarray(me.flux, dtype=float) # what the fluxmap shows
				m.field_data['shown'] = explorer.label
		meshes += ms
	return meshes

def export_scene(path, scene, resolution=None, **kw):
	"""
	Write scene (a TracerEngine, Renderer, Assembly, AssembledObject or Surface) with its
	results to path, in the format of its extension (.vtm, .vtp, .glb, .ply, .obj, .stl; see
	mesh_io.FORMATS). Keywords as in scene_meshes(). Returns the meshes written.
	"""
	meshes = scene_meshes(scene, resolution, **kw)
	mesh_io.write(path, meshes)
	return meshes
