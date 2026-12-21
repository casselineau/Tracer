"""
Polygon meshes in shareable 3D file formats, with numpy only (no mesh library needed).

A Mesh holds vertices, polygonal faces (triangles or quads), per-face data arrays and
metadata. Writers:

- write_vtm(): ParaView/VTK multiblock (.vtm, one .vtp per mesh in a folder next to it),
  keeping a hierarchy of blocks; every per-face array (several components allowed), the
  face colours and the metadata (field data) are kept. The most complete format.
- write_vtp(): one VTK XML PolyData file (.vtp).
- write_glb(): binary glTF 2.0 (.glb), for browsers, Blender, PowerPoint, three.js...:
  one node per mesh (named), flat face colours, per-face scalar data as application
  attributes (_NAME, one value per vertex of the face) and metadata in the nodes' extras.
  Tracer's z-up scenes are turned y-up (glTF's convention) by the root node.
- write_ply(): one binary PLY file (.ply), per-face colours and scalars (a 'surface' index
  says which mesh a face belongs to, the mesh names are in the header comments).
- write_stl(): binary STL, geometry only (triangles).
- write_obj(): Wavefront OBJ, geometry and one named group per mesh.
- write(): any of these, from the file extension.

Readers (read_stl(), read_ply(), read_obj(), read_triangles()) return the geometry, e.g. to
build Tracer surfaces from triangles (see ray_trace_utils.stl_utils); read_meshes() reads the
meshes of any of these files back with their names, paths, data and metadata (as far as the
format keeps them), e.g. to open exported results in the explorer
(tracer.CoIn_rendering.results).

TO CHECK: the files written here have only been read back by this module's own readers
(tests/test_mesh_io.py, written to the formats' specifications). They have not yet been
opened by another program: check each format in ParaView (.vtm, .vtp, .ply, .stl, .obj),
Blender or a glTF viewer (.glb), MeshLab (.ply) before relying on them.
"""
import base64
import json
import os
import struct
import xml.etree.ElementTree as ET

import numpy as N

class Mesh(object):
	"""
	A polygon mesh.

	vertices - (n, 3) points.
	faces - (m, k) vertex indices of m faces with k corners each (3: triangles, 4: quads,
		counter-clockwise seen from the front side).
	name - its name (a node or block name in the files).
	cell_data - dict name: (m,) or (m, c) array of per-face values.
	colors - None or (m, 3) RGB face colours in [0, 1].
	field_data - dict name: metadata (a string, a number or a 1D array of numbers).
	path - names of the groups the mesh is in, outermost first (the block hierarchy in .vtm).
	"""
	def __init__(self, vertices, faces, name='mesh', cell_data=None, colors=None, field_data=None, path=()):
		self.vertices = N.asarray(vertices, dtype=float).reshape(-1, 3)
		self.faces = N.asarray(faces, dtype=N.int64).reshape(len(faces), -1) if len(faces) else N.zeros((0, 3), dtype=N.int64)
		self.name = str(name)
		self.cell_data = dict(cell_data or {})
		for k, v in self.cell_data.items():
			v = N.asarray(v)
			if len(v) != len(self.faces):
				raise ValueError('cell data %r: %i values for %i faces' % (k, len(v), len(self.faces)))
			self.cell_data[k] = v
		self.colors = None if colors is None else N.clip(N.asarray(colors, dtype=float).reshape(-1, 3), 0., 1.)
		if self.colors is not None and len(self.colors) != len(self.faces):
			raise ValueError('%i colours for %i faces' % (len(self.colors), len(self.faces)))
		self.field_data = dict(field_data or {})
		self.path = tuple(str(p) for p in path)

	def triangles(self):
		"""(t, 3) triangle vertex indices (faces fanned from their first corner) and the face of each."""
		k = self.faces.shape[1]
		tris = N.concatenate([self.faces[:, [0, i, i + 1]] for i in range(1, k - 1)]) if k >= 3 \
			else N.zeros((0, 3), dtype=N.int64)
		face = N.tile(N.arange(len(self.faces)), max(k - 2, 0))
		order = N.argsort(face, kind='stable')
		tris, face = tris[order], face[order]
		keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
		return tris[keep], face[keep]

	def face_normals(self):
		"""Unit normals of the faces (Newell's method, robust for quads); 0 for degenerate faces."""
		V = self.vertices[self.faces]
		W = N.roll(V, -1, axis=1)
		n = N.stack([N.sum((V[..., 1] - W[..., 1])*(V[..., 2] + W[..., 2]), axis=1),
			N.sum((V[..., 2] - W[..., 2])*(V[..., 0] + W[..., 0]), axis=1),
			N.sum((V[..., 0] - W[..., 0])*(V[..., 1] + W[..., 1]), axis=1)], axis=1)
		L = N.linalg.norm(n, axis=1)
		return N.divide(n, L[:, None], out=N.zeros_like(n), where=L[:, None] > 0.)

def _meshes(meshes):
	return [meshes] if isinstance(meshes, Mesh) else list(meshes)

def _safe(name):
	keep = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in name)
	return keep.strip('_') or 'mesh'

# ---------------------------------------------------------------- STL

def write_stl(path, meshes, header='Tracer mesh'):
	"""Binary STL of the triangles of meshes (a Mesh or a list): geometry only."""
	T, Nn = [], []
	for m in _meshes(meshes):
		tris, face = m.triangles()
		T.append(m.vertices[tris])
		Nn.append(m.face_normals()[face])
	T = N.concatenate(T) if T else N.zeros((0, 3, 3))
	Nn = N.concatenate(Nn) if Nn else N.zeros((0, 3))
	rec = N.zeros(len(T), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
	rec['n'], rec['v'] = Nn, T
	with open(path, 'wb') as f:
		f.write(header.encode('ascii', 'replace')[:80].ljust(80, b' '))
		f.write(struct.pack('<I', len(T)))
		f.write(rec.tobytes())

def read_stl(path):
	"""Triangles (t, 3, 3) of a binary or ASCII STL file (corners on axis 1)."""
	with open(path, 'rb') as f:
		data = f.read()
	if len(data) >= 84:
		n = struct.unpack('<I', data[80:84])[0]
		if 84 + 50*n == len(data):
			rec = N.frombuffer(data, dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')], count=n, offset=84)
			return rec['v'].astype(float)
	words = data.decode('ascii', 'replace').split()
	pts = []
	i = 0
	while i < len(words):
		if words[i] == 'vertex':
			pts.append([float(w) for w in words[i + 1:i + 4]])
			i += 4
		else:
			i += 1
	return N.array(pts, dtype=float).reshape(-1, 3, 3)

# ---------------------------------------------------------------- OBJ

def write_obj(path, meshes):
	"""Wavefront OBJ: vertices and faces, one group ('o') per mesh, named by its path and name."""
	with open(path, 'w') as f:
		f.write('# Tracer scene\n')
		offset = 1
		for m in _meshes(meshes):
			f.write('o %s\n' % _safe('/'.join(m.path + (m.name,))))
			N.savetxt(f, m.vertices, fmt='v %.9g %.9g %.9g')
			N.savetxt(f, m.faces + offset, fmt='f' + ' %i'*m.faces.shape[1])
			offset += len(m.vertices)

def read_obj(path):
	"""Meshes of an OBJ file: a list of Mesh, one per group ('o' or 'g'), polygons as triangles."""
	verts, groups, name, faces = [], [], 'mesh', []
	def close():
		if faces:
			groups.append((name, faces[:]))
	with open(path) as f:
		for line in f:
			w = line.split()
			if not w:
				continue
			if w[0] == 'v':
				verts.append([float(x) for x in w[1:4]])
			elif w[0] in ('o', 'g'):
				close()
				faces.clear()
				name = ' '.join(w[1:]) or 'mesh'
			elif w[0] == 'f':
				idx = [int(x.split('/')[0]) for x in w[1:]]
				idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
				faces.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1))
	close()
	V = N.array(verts, dtype=float).reshape(-1, 3)
	out = []
	for name, F in groups:
		F = N.array(F)
		used, inv = N.unique(F, return_inverse=True)
		out.append(Mesh(V[used], inv.reshape(F.shape), name=name))
	return out

# ---------------------------------------------------------------- PLY

def _scalar_columns(m):
	"""Per-face scalar columns of a mesh: (name, values), multi-component arrays split as name_0..."""
	cols = []
	for k, v in m.cell_data.items():
		v = N.asarray(v, dtype=float)
		if v.ndim == 1:
			cols.append((k, v))
		else:
			cols += [('%s_%i' % (k, c), v[:, c]) for c in range(v.shape[1])]
	return cols

def write_ply(path, meshes, comments=()):
	"""
	Binary PLY of meshes (polygons kept): per-face red, green, blue (if every mesh has
	colours), 'surface' (index of the mesh, named in the header comments) and the per-face
	scalars of the meshes (NaN on the faces of meshes without them; multi-component arrays
	as name_0, name_1...); the field data all the meshes share as 'field' comments (JSON).
	"""
	ms = _meshes(meshes)
	names = []
	for m in ms: # every column of any mesh (NaN on the faces of meshes without it)
		names += [k for k, v in _scalar_columns(m) if k not in names]
	colors = all(m.colors is not None for m in ms) and ms
	k = max(m.faces.shape[1] for m in ms) if ms else 3
	V = N.concatenate([m.vertices for m in ms]) if ms else N.zeros((0, 3))
	fdt = [('n', 'u1'), ('i', '<i4', k)]
	if colors:
		fdt += [('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
	fdt += [('surface', '<i4')] + [(_safe(n), '<f8') for n in names]
	F, offset = [], 0
	for s, m in enumerate(ms):
		rec = N.zeros(len(m.faces), dtype=fdt)
		rec['n'] = k
		idx = m.faces + offset
		if m.faces.shape[1] < k: # repeat the last corner (degenerate) to keep one face size
			idx = N.c_[idx, N.repeat(idx[:, -1:], k - m.faces.shape[1], axis=1)]
		rec['i'] = idx
		if colors:
			c = N.round(m.colors*255.).astype(N.uint8)
			rec['red'], rec['green'], rec['blue'] = c.T
		rec['surface'] = s
		cols = dict(_scalar_columns(m))
		for n in names:
			rec[_safe(n)] = cols[n] if n in cols else N.nan
		F.append(rec)
		offset += len(m.vertices)
	F = N.concatenate(F) if F else N.zeros(0, dtype=fdt)
	head = ['ply', 'format binary_little_endian 1.0', 'comment Tracer scene']
	head += ['comment %s' % c for c in comments]
	head += ['comment field %s %s' % (k, json.dumps(_gltf_value(v))) for k, v in _common_fields(ms).items()]
	head += ['comment surface %i: %s' % (s, '/'.join(m.path + (m.name,))) for s, m in enumerate(ms)]
	head += ['element vertex %i' % len(V), 'property double x', 'property double y', 'property double z',
		'element face %i' % len(F), 'property list uchar int vertex_indices']
	if colors:
		head += ['property uchar red', 'property uchar green', 'property uchar blue']
	head += ['property int surface'] + ['property double %s' % _safe(n) for n in names] + ['end_header']
	with open(path, 'wb') as f:
		f.write(('\n'.join(head) + '\n').encode('ascii', 'replace'))
		f.write(N.ascontiguousarray(V, dtype='<f8').tobytes())
		f.write(F.tobytes())

def _common_fields(meshes):
	"""Field data equal in every mesh that has it (e.g. the bands, the wavelength nodes)."""
	out, differ = {}, set()
	for m in meshes:
		for k, w in m.field_data.items():
			if k in differ:
				continue
			if k not in out:
				out[k] = w
				continue
			v = out[k]
			if (isinstance(v, str) != isinstance(w, str)) or (isinstance(v, str) and v != w) or \
					(not isinstance(v, str) and not (N.shape(v) == N.shape(w) and N.array_equal(v, w))):
				differ.add(k)
				del out[k]
	return out

_PLY_TYPES = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1', 'short': 'i2', 'int16': 'i2',
	'ushort': 'u2', 'uint16': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
	'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8'}

def ply_comments(path):
	"""The comment lines of a PLY header."""
	with open(path, 'rb') as f:
		data = f.read(1 << 20)
	end = data.index(b'end_header')
	return [l[8:] for l in data[:end].decode('ascii', 'replace').splitlines() if l.startswith('comment ')]

def read_ply(path):
	"""
	(vertices (n, 3), faces: list of index arrays, face properties: dict name: array) of a PLY
	file (ASCII or binary).
	"""
	with open(path, 'rb') as f:
		data = f.read()
	if data.split(b'\n', 1)[0].strip() != b'ply' or b'end_header' not in data:
		raise ValueError('%s: not a PLY file' % path)
	end = data.index(b'end_header') + len('end_header')
	end = data.index(b'\n', end) + 1
	header = data[:end].decode('ascii', 'replace').splitlines()
	fmt = header[1].split()[1]
	elements = []
	for line in header:
		w = line.split()
		if w[0] == 'element':
			elements.append((w[1], int(w[2]), []))
		elif w[0] == 'property':
			elements[-1][2].append(w[1:])
	body = data[end:]
	out = {}
	if fmt == 'ascii':
		tokens = body.split()
		pos = 0
		for name, count, props in elements:
			rows = []
			for _ in range(count):
				row = {}
				for p in props:
					if p[0] == 'list':
						n = int(tokens[pos]); pos += 1
						row[p[3]] = [float(t) for t in tokens[pos:pos + n]]; pos += n
					else:
						row[p[1]] = float(tokens[pos]); pos += 1
				rows.append(row)
			out[name] = rows
	else:
		end_char = '<' if fmt == 'binary_little_endian' else '>'
		pos = 0
		for name, count, props in elements:
			if all(p[0] != 'list' for p in props):
				dt = N.dtype([(p[1], end_char + _PLY_TYPES[p[0]]) for p in props])
				arr = N.frombuffer(body, dtype=dt, count=count, offset=pos)
				pos += dt.itemsize*count
				out[name] = [dict(zip(dt.names, r)) for r in arr]
				continue
			rows = []
			for _ in range(count):
				row = {}
				for p in props:
					if p[0] == 'list':
						ct, it = N.dtype(end_char + _PLY_TYPES[p[1]]), N.dtype(end_char + _PLY_TYPES[p[2]])
						n = int(N.frombuffer(body, dtype=ct, count=1, offset=pos)[0]); pos += ct.itemsize
						row[p[3]] = N.frombuffer(body, dtype=it, count=n, offset=pos).tolist(); pos += it.itemsize*n
					else:
						t = N.dtype(end_char + _PLY_TYPES[p[0]])
						row[p[1]] = N.frombuffer(body, dtype=t, count=1, offset=pos)[0]; pos += t.itemsize
				rows.append(row)
			out[name] = rows
	V = N.array([[r['x'], r['y'], r['z']] for r in out.get('vertex', [])], dtype=float).reshape(-1, 3)
	faces, props = [], {}
	for r in out.get('face', []):
		key = 'vertex_indices' if 'vertex_indices' in r else 'vertex_index'
		faces.append(N.asarray(r[key], dtype=int))
		for k, v in r.items():
			if k != key:
				props.setdefault(k, []).append(v)
	return V, faces, dict((k, N.array(v)) for k, v in props.items())

# ---------------------------------------------------------------- triangles of any file

def read_triangles(path):
	"""Triangles (t, 3, 3) of a STL, PLY or OBJ file (polygons fanned)."""
	ext = os.path.splitext(path)[1].lower()
	if ext == '.stl':
		return read_stl(path)
	if ext == '.ply':
		V, faces, _ = read_ply(path)
		tris = [V[[f[0], f[i], f[i + 1]]] for f in faces for i in range(1, len(f) - 1)
			if len({f[0], f[i], f[i + 1]}) == 3]
		return N.array(tris, dtype=float).reshape(-1, 3, 3)
	if ext == '.obj':
		tris = [m.vertices[m.faces] for m in read_obj(path)]
		return N.concatenate(tris) if tris else N.zeros((0, 3, 3))
	raise ValueError('cannot read triangles from %s files' % ext)

# ---------------------------------------------------------------- VTK XML

_VTK_TYPES = {N.dtype('float64'): 'Float64', N.dtype('float32'): 'Float32', N.dtype('int64'): 'Int64',
	N.dtype('int32'): 'Int32', N.dtype('uint8'): 'UInt8'}

def _vtk_array(parent, name, values, binary=True):
	"""A DataArray element: base64 binary (a UInt64 byte count first) or ASCII."""
	a = N.ascontiguousarray(values)
	if a.dtype.kind == 'b':
		a = a.astype(N.uint8)
	elif a.dtype.kind in 'iu' and a.dtype != N.uint8:
		a = a.astype(N.int64)
	elif a.dtype.kind == 'f' and a.dtype not in _VTK_TYPES:
		a = a.astype(float)
	el = ET.SubElement(parent, 'DataArray', type=_VTK_TYPES[a.dtype], Name=name,
		NumberOfComponents=str(1 if a.ndim == 1 else a.shape[1]), format='binary' if binary else 'ascii')
	if binary:
		raw = a.astype(a.dtype.newbyteorder('<')).tobytes()
		el.text = base64.b64encode(struct.pack('<Q', len(raw)) + raw).decode('ascii')
	else:
		el.text = ' '.join(repr(float(x)) if a.dtype.kind == 'f' else str(int(x)) for x in a.ravel())
	return el

def _vtk_field(parent, field_data, binary):
	if not field_data:
		return
	fd = ET.SubElement(parent, 'FieldData')
	for k, v in field_data.items():
		# Strings as null-terminated UInt8 arrays, numbers as Float64.
		a = N.frombuffer(v.encode('utf-8') + b'\0', dtype=N.uint8) if isinstance(v, str) \
			else N.atleast_1d(N.asarray(v, dtype=float)).ravel()
		_vtk_array(fd, k, a, binary).set('NumberOfTuples', str(len(a)))

def write_vtp(path, mesh, binary=True):
	"""VTK XML PolyData (.vtp) of one mesh: faces as polygons, its cell data, colours (RGB) and field data."""
	m = mesh
	root = ET.Element('VTKFile', type='PolyData', version='1.0', byte_order='LittleEndian',
		header_type='UInt64')
	pd = ET.SubElement(root, 'PolyData')
	_vtk_field(pd, dict(m.field_data, name=m.name, path='/'.join(m.path)), binary)
	piece = ET.SubElement(pd, 'Piece', NumberOfPoints=str(len(m.vertices)), NumberOfVerts='0',
		NumberOfLines='0', NumberOfStrips='0', NumberOfPolys=str(len(m.faces)))
	_vtk_array(ET.SubElement(piece, 'Points'), 'Points', m.vertices, binary)
	polys = ET.SubElement(piece, 'Polys')
	_vtk_array(polys, 'connectivity', m.faces.ravel(), binary)
	_vtk_array(polys, 'offsets', N.arange(1, len(m.faces) + 1)*m.faces.shape[1], binary)
	scalars = next((k for k, v in m.cell_data.items() if N.ndim(v) == 1), None)
	cd = ET.SubElement(piece, 'CellData', **({'Scalars': scalars} if scalars else {}))
	for k, v in m.cell_data.items():
		_vtk_array(cd, k, v, binary)
	if m.colors is not None:
		_vtk_array(cd, 'RGB', N.round(m.colors*255.).astype(N.uint8), binary)
	ET.ElementTree(root).write(path, xml_declaration=True, encoding='utf-8')

def write_vtm(path, meshes, binary=True):
	"""
	VTK multiblock (.vtm) of meshes, nested by their path; each mesh is a .vtp file in the
	folder <name>/ next to the .vtm file (the .vtm and the folder go together).
	"""
	base = os.path.splitext(path)[0]
	folder = os.path.basename(base)
	os.makedirs(base, exist_ok=True)
	root = ET.Element('VTKFile', type='vtkMultiBlockDataSet', version='1.0', byte_order='LittleEndian',
		header_type='UInt64')
	tree = ET.SubElement(root, 'vtkMultiBlockDataSet')
	blocks = {(): tree}
	counts = {}
	used = set()
	for i, m in enumerate(_meshes(meshes)):
		parent = ()
		for p in m.path:
			key = parent + (p,)
			if key not in blocks:
				k = counts.get(parent, 0)
				counts[parent] = k + 1
				blocks[key] = ET.SubElement(blocks[parent], 'Block', index=str(k), name=p)
			parent = key
		k = counts.get(parent, 0)
		counts[parent] = k + 1
		fname = '%04i_%s.vtp' % (i, _safe(m.name))[:120]
		while fname in used:
			fname = '_' + fname
		used.add(fname)
		write_vtp(os.path.join(base, fname), m, binary)
		ET.SubElement(blocks[parent], 'DataSet', index=str(k), name=m.name, file=folder + '/' + fname)
	ET.ElementTree(root).write(path, xml_declaration=True, encoding='utf-8')

def read_vtp(path):
	"""(vertices, faces (m, k), cell data dict, field data dict) of a .vtp file written by write_vtp()."""
	root = ET.parse(path).getroot()
	def arr(el):
		dt = {v: k for k, v in _VTK_TYPES.items()}[el.get('type')]
		nc = int(el.get('NumberOfComponents', '1'))
		if el.get('format') == 'binary':
			raw = base64.b64decode(el.text)
			n = struct.unpack('<Q', raw[:8])[0]
			a = N.frombuffer(raw[8:8 + n], dtype=dt.newbyteorder('<')).astype(dt)
		else:
			a = N.array(el.text.split(), dtype=dt)
		return a if nc == 1 else a.reshape(-1, nc)
	pd = root.find('PolyData')
	fields = {}
	for el in pd.findall('FieldData/DataArray'):
		a = arr(el)
		fields[el.get('Name')] = bytes(a[:-1]).decode('utf-8') if el.get('type') == 'UInt8' else a
	piece = pd.find('Piece')
	V = arr(piece.find('Points/DataArray')).reshape(-1, 3)
	conn = arr(piece.find("Polys/DataArray[@Name='connectivity']"))
	offs = arr(piece.find("Polys/DataArray[@Name='offsets']"))
	k = int(offs[0]) if len(offs) else 3
	cells = dict((el.get('Name'), arr(el)) for el in piece.findall('CellData/DataArray'))
	return V, conn.reshape(-1, k), cells, fields

# ---------------------------------------------------------------- glTF

def _gltf_value(v):
	if isinstance(v, str):
		return v
	v = N.asarray(v)
	return v.item() if v.ndim == 0 else v.tolist()

def write_glb(path, meshes, z_up=True, double_sided=True, max_attributes=8):
	"""
	Binary glTF 2.0 of meshes: one node per mesh, under group nodes following their path.
	Faces are flat (each triangle has its own vertices) and coloured (COLOR_0; grey without
	colours); per-face scalars (up to max_attributes per mesh) are kept as attributes
	_<NAME> (glTF application attributes: one float per vertex, the face's value); metadata
	(field data) in the nodes' extras. z_up: the root node turns z-up scenes y-up.
	"""
	buf = bytearray()
	views, accessors, gmeshes, nodes = [], [], [], []
	def add(a, target=None, minmax=False):
		a = N.ascontiguousarray(a)
		while len(buf) % 4:
			buf.append(0)
		view = dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes)
		if target:
			view['target'] = target
		views.append(view)
		buf.extend(a.tobytes())
		acc = dict(bufferView=len(views) - 1, componentType=5126 if a.dtype == N.float32 else 5125,
			count=len(a), type={1: 'SCALAR', 3: 'VEC3', 4: 'VEC4'}[1 if a.ndim == 1 else a.shape[1]])
		if minmax:
			acc['min'] = a.min(axis=0).tolist() if len(a) else [0.]*3
			acc['max'] = a.max(axis=0).tolist() if len(a) else [0.]*3
		accessors.append(acc)
		return len(accessors) - 1
	material = dict(name='face colours', doubleSided=bool(double_sided),
		pbrMetallicRoughness=dict(baseColorFactor=[1., 1., 1., 1.], metallicFactor=0., roughnessFactor=1.))
	root = dict(name='Tracer scene', children=[])
	if z_up:
		root['rotation'] = [-N.sqrt(.5), 0., 0., N.sqrt(.5)] # -90 deg about x: z up -> y up
	nodes.append(root)
	groups = {(): 0}
	for m in _meshes(meshes):
		tris, face = m.triangles()
		if not len(tris):
			continue
		P = m.vertices[tris].reshape(-1, 3).astype(N.float32)
		nrm = N.repeat(m.face_normals()[face], 3, axis=0).astype(N.float32)
		col = m.colors[face] if m.colors is not None else N.full((len(face), 3), .7)
		col = N.repeat(N.c_[col, N.ones(len(face))], 3, axis=0).astype(N.float32)
		attrs = dict(POSITION=add(P, 34962, True), NORMAL=add(nrm, 34962), COLOR_0=add(col, 34962))
		names = {}
		for k, v in _scalar_columns(m)[:max_attributes]:
			key = '_' + _safe(k).upper()
			names[key] = k
			attrs[key] = add(N.repeat(v[face], 3).astype(N.float32), 34962)
		gmeshes.append(dict(name=m.name, primitives=[dict(attributes=attrs, mode=4, material=0)]))
		parent = ()
		for p in m.path:
			key = parent + (p,)
			if key not in groups:
				nodes.append(dict(name=p, children=[]))
				groups[key] = len(nodes) - 1
				nodes[groups[parent]]['children'].append(groups[key])
			parent = key
		extras = dict((k, _gltf_value(v)) for k, v in m.field_data.items())
		if names:
			extras['attributes'] = names
		nodes.append(dict(name=m.name, mesh=len(gmeshes) - 1, extras=extras))
		nodes[groups[parent]]['children'].append(len(nodes) - 1)
	for n in nodes:
		if 'children' in n and not n['children']:
			del n['children']
	while len(buf) % 4:
		buf.append(0)
	doc = dict(asset=dict(version='2.0', generator='Tracer (ray_trace_utils.mesh_io)'), scene=0,
		scenes=[dict(nodes=[0])], nodes=nodes, meshes=gmeshes, materials=[material],
		accessors=accessors, bufferViews=views, buffers=[dict(byteLength=len(buf))])
	js = json.dumps(doc, separators=(',', ':')).encode('utf-8')
	js += b' '*((4 - len(js) % 4) % 4)
	with open(path, 'wb') as f:
		f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(buf)))
		f.write(struct.pack('<I4s', len(js), b'JSON'))
		f.write(js)
		f.write(struct.pack('<I4s', len(buf), b'BIN\0'))
		f.write(bytes(buf))

def read_glb(path):
	"""(glTF JSON document, binary buffer) of a .glb file."""
	with open(path, 'rb') as f:
		data = f.read()
	magic, version, length = struct.unpack('<4sII', data[:12])
	if magic != b'glTF':
		raise ValueError('not a binary glTF file')
	n = struct.unpack('<I', data[12:16])[0]
	doc = json.loads(data[20:20 + n])
	m = struct.unpack('<I', data[20 + n:24 + n])[0]
	return doc, data[28 + n:28 + n + m]

def gltf_accessor(doc, binary, k):
	"""Values of accessor k of a glTF document."""
	acc = doc['accessors'][k]
	view = doc['bufferViews'][acc['bufferView']]
	dt = N.float32 if acc['componentType'] == 5126 else N.uint32
	nc = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[acc['type']]
	a = N.frombuffer(binary, dtype=dt, count=acc['count']*nc, offset=view['byteOffset'] + acc.get('byteOffset', 0))
	return a if nc == 1 else a.reshape(-1, nc)

# ---------------------------------------------------------------- any format

FORMATS = {
	'.vtm': 'VTK multiblock for ParaView (all data, hierarchy)',
	'.vtp': 'VTK PolyData (all data, one block)',
	'.glb': 'glTF binary (colours, scalars as attributes, metadata)',
	'.ply': 'PLY (colours, scalars per face)',
	'.obj': 'Wavefront OBJ (geometry, groups)',
	'.stl': 'STL (geometry only)',
}

def write(path, meshes, **kw):
	"""Write meshes in the format named by the extension of path (see FORMATS)."""
	ext = os.path.splitext(path)[1].lower()
	ms = _meshes(meshes)
	if ext == '.vtm':
		return write_vtm(path, ms, **kw)
	if ext == '.vtp':
		return write_vtp(path, merge(ms), **kw)
	if ext == '.glb':
		return write_glb(path, ms, **kw)
	if ext == '.ply':
		return write_ply(path, ms, **kw)
	if ext == '.obj':
		return write_obj(path, ms)
	if ext == '.stl':
		return write_stl(path, ms, **kw)
	raise ValueError('unknown 3D format %r: one of %s' % (ext, ', '.join(FORMATS)))

def merge(meshes, name='scene'):
	"""
	One mesh of several: their faces (padded to the largest corner count by repeating the
	last corner), their cell data (NaN on the faces of meshes without it), a 'surface' index
	per face, their colours and the field data they share.
	"""
	ms = _meshes(meshes)
	if len(ms) == 1:
		m = ms[0]
		return Mesh(m.vertices, m.faces, m.name, dict(m.cell_data, surface=N.zeros(len(m.faces), dtype=N.int64)),
			m.colors, m.field_data, m.path)
	k = max(m.faces.shape[1] for m in ms)
	# Cell data of any mesh, NaN on the faces of the others (one trailing shape per name).
	shapes = {}
	for m in ms:
		for key, v in m.cell_data.items():
			shapes.setdefault(key, set()).add(N.shape(v)[1:])
	keys = [key for key, sh in shapes.items() if len(sh) == 1]
	def column(m, key):
		v = m.cell_data.get(key)
		if v is not None:
			return v if all(key in x.cell_data for x in ms) else N.asarray(v, dtype=float)
		return N.full((len(m.faces),) + shapes[key].copy().pop(), N.nan)
	V, F, off = [], [], 0
	for m in ms:
		f = m.faces + off
		if f.shape[1] < k:
			f = N.c_[f, N.repeat(f[:, -1:], k - f.shape[1], axis=1)]
		V.append(m.vertices)
		F.append(f)
		off += len(m.vertices)
	cd = dict((key, N.concatenate([column(m, key) for m in ms])) for key in keys)
	cd['surface'] = N.concatenate([N.full(len(m.faces), i, dtype=N.int64) for i, m in enumerate(ms)])
	colors = N.concatenate([m.colors for m in ms]) if all(m.colors is not None for m in ms) else None
	names = '\n'.join('/'.join(m.path + (m.name,)) for m in ms)
	return Mesh(N.concatenate(V), N.concatenate(F), name, cd, colors, dict(_common_fields(ms), surfaces=names))

# ---------------------------------------------------------------- meshes of any file

def read_vtm(path):
	"""Meshes of a .vtm file written by write_vtm() (its .vtp files), with their names, paths, data and colours."""
	root = ET.parse(path).getroot()
	here = os.path.dirname(os.path.abspath(path))
	out = []
	def walk(el, parents):
		for child in el:
			if child.tag == 'Block':
				walk(child, parents + (child.get('name') or 'block %s' % child.get('index'),))
			elif child.tag == 'DataSet' and child.get('file'):
				V, F, cells, fields = read_vtp(os.path.join(here, child.get('file')))
				name = fields.pop('name', None) or child.get('name') or 'mesh'
				fpath = fields.pop('path', None)
				p = tuple(x for x in fpath.split('/') if x) if isinstance(fpath, str) else parents
				rgb = cells.pop('RGB', None)
				out.append(Mesh(V, F, name, cells, None if rgb is None else rgb/255., fields, p))
	walk(root.find('vtkMultiBlockDataSet'), ())
	return out

def _split(V, faces, cells, colors, names, fields):
	"""Meshes of one mesh whose faces carry a 'surface' index (merge(), write_ply()), names: 'path/name' per index."""
	idx = N.asarray(cells.pop('surface')).astype(int)
	out = []
	for s in N.unique(idx):
		sel = N.flatnonzero(idx == s)
		F = faces[sel]
		used, inv = N.unique(F, return_inverse=True)
		full = names[s] if s < len(names) else 'surface %i' % s
		parts = full.split('/')
		out.append(Mesh(V[used], inv.reshape(F.shape), parts[-1], dict((k, v[sel]) for k, v in cells.items()),
			None if colors is None else colors[sel], dict(fields), tuple(parts[:-1])))
	return out

def _columns_to_arrays(cols):
	"""Columns name_0, name_1... joined back into (m, c) arrays."""
	groups = {}
	out = {}
	for k, v in cols.items():
		base, _, tail = k.rpartition('_')
		if base and tail.isdigit():
			groups.setdefault(base, {})[int(tail)] = v
		else:
			out[k] = v
	for base, parts in groups.items():
		if sorted(parts) == list(range(len(parts))) and base not in out:
			out[base] = N.stack([parts[i] for i in range(len(parts))], axis=-1)
		else:
			out.update(('%s_%i' % (base, i), v) for i, v in parts.items())
	return out

def read_meshes(path):
	"""
	Meshes (names, paths, faces, per-face data, colours and metadata as far as the format
	keeps them) of a file written by write(): .vtm (everything), .vtp (one block, split back
	by its 'surface' index), .ply (every column, NaN where a mesh has none), .glb (up to 8
	scalars per mesh; the triangles of a face, with the same 'cell' value, rejoined into
	it), .obj and .stl (geometry only).
	"""
	ext = os.path.splitext(path)[1].lower()
	if ext == '.vtm':
		return read_vtm(path)
	if ext == '.vtp':
		V, F, cells, fields = read_vtp(path)
		rgb = cells.pop('RGB', None)
		colors = None if rgb is None else rgb/255.
		names = fields.pop('surfaces', None)
		name = fields.pop('name', None) or os.path.splitext(os.path.basename(path))[0]
		fpath = fields.pop('path', '')
		if 'surface' in cells and isinstance(names, str):
			return _split(V, F, cells, colors, names.split('\n'), fields)
		return [Mesh(V, F, name, cells, colors, fields, tuple(x for x in fpath.split('/') if x))]
	if ext == '.ply':
		V, faces, props = read_ply(path)
		k = max((len(f) for f in faces), default=3)
		F = N.array([N.r_[f, N.repeat(f[-1:], k - len(f))] for f in faces], dtype=N.int64).reshape(-1, k)
		names, fields = [], {}
		for c in ply_comments(path):
			if c.startswith('surface ') and ': ' in c:
				names.append(c.split(': ', 1)[1])
			elif c.startswith('field '):
				_, key, val = c.split(' ', 2)
				val = json.loads(val)
				fields[key] = val if isinstance(val, str) else N.asarray(val, dtype=float)
		colors = None
		if all(c in props for c in ('red', 'green', 'blue')):
			colors = N.c_[props.pop('red'), props.pop('green'), props.pop('blue')]/255.
		cells = _columns_to_arrays(dict((k, N.asarray(v, dtype=float)) for k, v in props.items() if k != 'surface'))
		if 'surface' in props:
			cells['surface'] = props['surface']
			return _split(V, F, cells, colors, names, fields)
		return [Mesh(V, F, 'mesh', cells, colors, fields)]
	if ext == '.glb':
		return _read_glb_meshes(path)
	if ext == '.obj':
		return read_obj(path)
	if ext == '.stl':
		T = read_stl(path)
		return [Mesh(T.reshape(-1, 3), N.arange(len(T)*3).reshape(-1, 3), os.path.splitext(os.path.basename(path))[0])]
	raise ValueError('cannot read meshes from %s files' % ext)

def _read_glb_meshes(path):
	doc, binary = read_glb(path)
	nodes = doc.get('nodes', [])
	out = []
	# Positions as stored: write_glb() keeps the scene's coordinates and turns z-up scenes y-up
	# by the root node's rotation only, for display.
	def walk(i, parents):
		n = nodes[i]
		if 'mesh' in n:
			prim = doc['meshes'][n['mesh']]['primitives'][0]
			attrs = prim['attributes']
			P = gltf_accessor(doc, binary, attrs['POSITION']).astype(float)
			ntri = len(P)//3
			extras = dict(n.get('extras', {}))
			names = extras.pop('attributes', {})
			cols = dict((names.get(k, k[1:].lower()), gltf_accessor(doc, binary, a)[::3].astype(float))
				for k, a in attrs.items() if k.startswith('_'))
			color = gltf_accessor(doc, binary, attrs['COLOR_0'])[::3, :3].astype(float) if 'COLOR_0' in attrs else None
			# Triangles fanned from one face follow each other and share its 'cell' value.
			cell = cols.get('cell')
			starts = N.r_[0, N.flatnonzero(N.diff(cell) != 0) + 1] if cell is not None and ntri else N.arange(ntri)
			counts = N.diff(N.r_[starts, ntri])
			k = int(counts.max()) + 2 if len(counts) else 3
			T = N.arange(ntri*3).reshape(-1, 3)
			faces = []
			for s0, c in zip(starts, counts):
				f = list(T[s0]) + [T[s0 + j, 2] for j in range(1, c)]
				faces.append(f + [f[-1]]*(k - len(f)))
			F = N.array(faces, dtype=N.int64).reshape(-1, k)
			cells = _columns_to_arrays(dict((key, v[starts]) for key, v in cols.items()))
			fields = dict((key, v if isinstance(v, str) else N.asarray(v, dtype=float)) for key, v in extras.items())
			out.append(Mesh(P, F, n.get('name', 'mesh'), cells, None if color is None else color[starts], fields, parents))
		for c in n.get('children', []):
			walk(c, parents + ((n.get('name') or 'node %i' % i),) if 'mesh' not in n and i != root else parents)
	scene = doc.get('scenes', [dict(nodes=[0])])[doc.get('scene', 0)]
	for root in scene['nodes']:
		walk(root, ())
	return out
