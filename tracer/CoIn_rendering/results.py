"""
Results only: exported scenes (ray_trace_utils.scene_export, the explorer's Export 3D...)
opened again in the interactive explorer, without the simulation.

	from tracer.CoIn_rendering.results import load_results
	load_results('scene.vtm').explore()
	# or: python -m tracer.CoIn_rendering.explore scene.vtm

An exported file holds the fluxmap cells of each surface with their values (flux, area, the
flux in each band, the exact spectra at the wavelength nodes of polychromatic results, the
spectral view shown at export) and metadata (names, place in the scene, geometry and optics
classes). From these the explorer shows the fluxmaps with their colour scale, selects
surfaces and cells, and plots the spectra of the selection (in the exported bands; in any
bands, and at any wavelength, when the exact spectra were exported). What needs the hits
themselves is not available, and greyed out in the panel: other resolutions, directions,
rays, boundary boxes and Kd-tree cells, saving the simulation.

The .vtm format keeps everything. The others keep less: .vtp (one block, split back into
surfaces), .ply (the values every surface has), .glb (at most 8 values per surface, so
partial band and spectrum arrays are left out), .obj and .stl (geometry only).

Unlike saved simulations (pickles), these files are data only: opening them runs no code,
and does not depend on the version of Tracer that wrote them.
"""
import os

import numpy as N

from tracer.surface import MeshEntry, SurfaceEntry

_CLASSES = {}

def _named(base, name):
	"""A subclass of base called name (the class of the exported geometry or optics, for the displays)."""
	key = (base, name)
	if key not in _CLASSES:
		_CLASSES[key] = type(str(name), (base,), dict(__doc__=base.__doc__))
	return _CLASSES[key]

class StoredGeometry(object):
	"""Stand-in for the exported geometry manager: only its class name is known."""

class StoredOptics(object):
	"""Stand-in for the exported optics: only its class name and the power absorbed are known."""
	def __init__(self, absorbed=None):
		if absorbed is not None:
			self.absorbed_W = float(absorbed)

class StoredContainer(object):
	"""An assembly or object of the exported scene (from the meshes' paths): its name and kind."""
	def __init__(self, name, kind, parent=None):
		self.name, self.kind, self.parent = name, kind, parent
		self.surfaces, self.children = [], []

	def get_transform(self):
		return N.eye(4) # stored meshes are in global coordinates

	def get_boundaries(self):
		return []

	def __repr__(self):
		return '<%s %r>' % (self.kind, self.name)

def is_object(c):
	"""True for an AssembledObject or the object of an exported scene."""
	from tracer.object import AssembledObject
	return isinstance(c, AssembledObject) or getattr(c, 'kind', None) == 'object'

class StoredSurface(object):
	"""
	A surface of an exported scene: its meshes (mesh_io.Mesh, global coordinates) with their
	per-face values. stored: what the explorer reads instead of hits (see Explorer).
	"""
	resolution = None
	_temp_frame = None

	def __init__(self, name, meshes, place=None):
		self.name, self.meshes, self.place = name, meshes, place
		for m in meshes: # merged files (.vtp, .ply) fill the values a surface does not have with NaN
			for k in [k for k, v in m.cell_data.items() if N.asarray(v).dtype.kind == 'f' and N.all(N.isnan(v))]:
				del m.cell_data[k]
		fd = meshes[0].field_data
		self._geom = _named(StoredGeometry, fd.get('geometry') or 'ExportedMesh')()
		self._opt = _named(StoredOptics, fd.get('optics') or 'ExportedResults')(fd.get('absorbed_W'))
		self.fields = fd

	def get_geometry_manager(self):
		return self._geom

	def get_optics_manager(self):
		return self._opt

	def get_transform(self):
		return N.eye(4)

	def global_to_local(self, points):
		return N.vstack((points, N.ones(N.shape(points)[1])))

	def _render_material(self):
		return dict(diffuseColor=(.6, .6, .6), specularColor=(.2, .2, .2))

	def get_scene_graph(self, resolution, fluxmap, trans, vmin, vmax, infinite_size=None, registry=None,
			parents=(), index=None):
		"""Scene graph of the stored meshes (faces as stored, up to quads), registered as Surface.get_scene_graph()."""
		from pivy import coin
		n0 = coin.SoSeparator()
		entries = []
		for mi, m in enumerate(self.meshes):
			if not len(m.faces):
				continue
			F = m.faces
			if F.shape[1] < 4:
				F = N.c_[F, N.repeat(F[:, -1:], 4 - F.shape[1], axis=1)]
			elif F.shape[1] > 4: # fans of more corners: quads of the first four (exports have quads at most)
				F = F[:, :4]
			n = coin.SoSeparator()
			coor = coin.SoCoordinate3()
			coor.point.setValues(0, len(m.vertices), m.vertices.tolist())
			n.addChild(coor)
			sh = coin.SoShapeHints()
			sh.shapeType = coin.SoShapeHintsElement.UNKNOWN_SHAPE_TYPE
			sh.vertexOrdering = coin.SoShapeHintsElement.COUNTERCLOCKWISE
			sh.faceType = coin.SoShapeHintsElement.UNKNOWN_FACE_TYPE
			n.addChild(sh)
			base = self._render_material()
			mat = coin.SoMaterial()
			for key, value in base.items():
				setattr(mat, key, value)
			bind = coin.SoMaterialBinding()
			bind.value = coin.SoMaterialBinding.OVERALL
			flux = m.cell_data.get('flux')
			flux = None if flux is None else N.asarray(flux, dtype=float).ravel()
			plain = None
			if flux is None and m.colors is not None: # the colours exported (e.g. of surfaces without fluxmap)
				plain = m.colors
				mat.diffuseColor.setValues(0, len(plain), plain.tolist())
				bind.value = coin.SoMaterialBinding.PER_FACE
			n.addChild(mat)
			n.addChild(bind)
			idx = N.c_[F, N.full(len(F), coin.SO_END_FACE_INDEX)].ravel().tolist()
			ifs = coin.SoIndexedFaceSet()
			ifs.coordIndex.setValues(0, len(idx), idx)
			n.addChild(ifs)
			n0.addChild(n)
			C = m.vertices[m.faces].mean(axis=1)
			cells = m.cell_data.get('cell')
			cells = N.asarray(cells, dtype=int).ravel() if cells is not None else N.arange(len(F))
			me = MeshEntry(n, mat, bind, idx, flux, base, plain, None, shape=None,
				bounds=(m.vertices.min(axis=0), m.vertices.max(axis=0)), mesh_index=int(m.field_data.get('mesh_index', mi)),
				cells=cells, centers=C)
			area = m.cell_data.get('area')
			me.face_areas = N.asarray(area, dtype=float).ravel() if area is not None else _polygon_areas(m)
			me.stored = m
			entries.append(me)
		if registry is not None and entries:
			n0.setName('tracer_sfc_%i' % len(registry))
			registry.append(SurfaceEntry(self, tuple(parents), n0, entries, index))
		return n0

	# What the explorer reads instead of hits

	def stored_bands(self, unit='nm'):
		"""The exported bands (spectral.Bands) or None."""
		from tracer.CoIn_rendering.spectral import Bands
		fd = self.fields
		if 'band_lo_m' not in fd or 'band_hi_m' not in fd:
			return None
		lo, hi = N.atleast_1d(fd['band_lo_m']).astype(float), N.atleast_1d(fd['band_hi_m']).astype(float)
		contiguous = len(lo) > 1 and N.allclose(lo[1:], hi[:-1])
		return Bands(lo, hi, 'bands' if contiguous else 'values', '', unit)

	def stored_nodes(self):
		"""(x in metres, sides) of the exported exact spectra, or None."""
		fd = self.fields
		if 'wavelengths_nm' not in fd:
			return None
		x = N.atleast_1d(fd['wavelengths_nm']).astype(float)*1e-9
		sides = N.atleast_1d(fd.get('wavelength_sides', N.zeros(len(x)))).astype(int)
		return x, sides

	def stored_band_flux(self, m):
		"""(faces, bands) W/m2 per band of a mesh, or None (missing or partial)."""
		b = self.stored_bands()
		v = m.cell_data.get('band_flux')
		if b is None or v is None:
			return None
		v = N.asarray(v, dtype=float).reshape(len(m.faces), -1)
		return v if v.shape[1] == len(b) else None

	def stored_spectra(self, m):
		"""(faces, nodes) W/m2 per metre of wavelength of a mesh, or None (missing or partial)."""
		g = self.stored_nodes()
		v = m.cell_data.get('spectrum')
		if g is None or v is None:
			return None
		v = N.asarray(v, dtype=float).reshape(len(m.faces), -1)
		return v*1e9 if v.shape[1] == len(g[0]) else None # W/m2/nm -> W/m2/m

	def stored_kind(self):
		"""'polychromatic' (exact spectra), 'spectral' (band values) or None."""
		if any(self.stored_spectra(m) is not None for m in self.meshes):
			return 'polychromatic'
		if any(self.stored_band_flux(m) is not None for m in self.meshes):
			return 'spectral'
		return None

	def info_lines(self):
		fd = self.fields
		lines = ['  exported results (no simulation): %s' % (self.place or self.name)]
		if 'absorbed_W' in fd:
			lines.append('  absorbed = %.6g W' % float(N.ravel(fd['absorbed_W'])[0]))
		keys = sorted(set(k for m in self.meshes for k in m.cell_data))
		lines.append('  values per cell: %s' % (', '.join(keys) or 'none'))
		if 'shown' in fd:
			lines.append("  view at export: %s" % fd['shown'])
		return lines

def _polygon_areas(m):
	V = m.vertices[m.faces]
	W = N.roll(V, -1, axis=1)
	return .5*N.linalg.norm(N.cross(V, W).sum(axis=1), axis=1)

class StoredAssembly(StoredContainer):
	"""The top of an exported scene: draws its surfaces as Assembly.get_scene_graph() does."""
	def __init__(self, name='scene'):
		StoredContainer.__init__(self, name, 'assembly')

	def get_scene_graph(self, resolution, fluxmap, trans, vmin, vmax, bounding_boxes=None, infinite_size=None,
			registry=None):
		from pivy import coin
		root = coin.SoSeparator()
		def walk(c, parents):
			for k, s in enumerate(c.surfaces):
				root.addChild(s.get_scene_graph(resolution, fluxmap, trans, vmin, vmax, infinite_size, registry,
					parents, k))
			for k, child in enumerate(c.children):
				walk(child, parents + ((child, k),))
		walk(self, ((self, None),))
		return root

	def get_surfaces(self):
		out = []
		def walk(c):
			out.extend(c.surfaces)
			for child in c.children:
				walk(child)
		walk(self)
		return out

	def get_objects(self):
		out = []
		def walk(c):
			for child in c.children:
				if child.kind == 'object':
					out.append(child)
				walk(child)
		walk(self)
		return out

class StoredScene(object):
	"""
	An exported scene opened again: in place of a TracerEngine for Renderer (no ray tree, no
	acceleration tree). results_only: the explorer greys out what needs the simulation.
	"""
	results_only = True
	tree = None
	Kd_Tree = None

	def __init__(self, asm, path=None):
		self._asm, self.path = asm, path

	def explore(self, **kw):
		"""Open it in the interactive explorer (Renderer.explore(); rays and resolution are not available)."""
		from tracer.CoIn_rendering.rendering import Renderer
		kw.setdefault('title', 'Tracer results: %s' % os.path.basename(self.path or 'scene'))
		kw.pop('rays', None)
		kw.pop('max_rays', None)
		label = self.flux_label()
		if label:
			kw.setdefault('label', label)
		return Renderer(self, axes=kw.pop('axes', True)).explore(**kw)

	def flux_label(self):
		return 'Flux (W/m²)' if any('flux' in m.cell_data for s in self._asm.get_surfaces() for m in s.meshes) else None

def scene_of(meshes, path=None):
	"""StoredScene of mesh_io meshes: surfaces grouped by name and place, containers from their paths."""
	top_name = None
	for m in meshes:
		if m.path:
			top_name = m.path[0]
			break
	asm = StoredAssembly(top_name or 'scene')
	containers = {(): asm}
	surfaces = {}
	for m in meshes:
		p = tuple(m.path)
		if p and p[0] == asm.name:
			p = p[1:]
		parent = asm
		for depth in range(len(p)):
			key = p[:depth + 1]
			if key not in containers:
				label = p[depth]
				kind = 'object' if label.startswith('object') or depth == len(p) - 1 else 'assembly'
				c = StoredContainer(label, kind, parent)
				parent.children.append(c)
				containers[key] = c
			parent = containers[key]
		name = str(m.field_data.get('surface') or m.name)
		key = (p, name, str(m.field_data.get('place', '')))
		if key not in surfaces:
			surfaces[key] = []
			parent.surfaces.append(key)
		surfaces[key].append(m)
	for c in containers.values():
		c.surfaces = [StoredSurface(key[1], surfaces[key], key[2] or None) for key in c.surfaces]
	return StoredScene(asm, path)

def load_results(path):
	"""
	An exported scene (ray_trace_utils.scene_export.export_scene(), or Export 3D... in the
	explorer) as a StoredScene, to open with .explore() or Renderer(...).explore().
	"""
	from ray_trace_utils.mesh_io import read_meshes
	meshes = read_meshes(path)
	if not meshes:
		raise ValueError('%s: no meshes' % path)
	return scene_of(meshes, path)
