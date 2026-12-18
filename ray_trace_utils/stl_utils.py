import warnings
import numpy as N
from tracer.triangular_face import TriangularFace
from tracer.models.triangulated_surface import TriangulatedSurface, triangle_frames
from ray_trace_utils import mesh_io

def cylinder_verts_faces(radius, length, angbins=24, lbins=10, capped=False):
	'''
	Makes cylinder vertices and faces arrays to build stl geometries
	'''
	angbins = angbins+1
	lbins = lbins+1
	thetas = N.linspace(0., 2.*N.pi, angbins)
	ls = N.linspace(-length/2., length/2., lbins)
	verts = []
	faces = []

	if capped:
		# Face:
		verts.append((0,0,ls[0]))
		xs = radius*N.cos(thetas)
		ys = radius*N.sin(thetas)
		zs = ls[0]
		for j in range(len(xs)):
			verts.append((xs[j], ys[j], zs))
		
		for i in range(len(thetas)-1):
			A = 0
			B = i+1
			if i+2 == len(thetas):
				C = 1
			else:
				C = i+2
			faces.append((A,B,C))

	flatverts = len(verts)

	# Cylinder:
	for i in range(len(ls)):
		xs = radius*N.cos(thetas)
		ys = radius*N.sin(thetas)
		zs = N.ones(len(thetas))*ls[i]
		for j in range(len(xs)):
			verts.append((xs[j], ys[j], zs[j]))
	for i in range(len(verts)-flatverts-angbins):
		A = i+flatverts
		B = i+1+flatverts
		if (i+1)%angbins:
			C = i+angbins+flatverts
			D = i+1+angbins+flatverts
		else:
			C = i-(angbins-1)+flatverts
			D = i+1-(angbins-1)+flatverts
		faces.append((A,B,C))
		faces.append((B,D,C))

	if capped:
		cylverts = len(verts)
		# Face:
		verts.append((0,0,ls[-1]))
		xs = radius*N.cos(thetas)
		ys = radius*N.sin(thetas)
		zs = ls[-1]
		for j in range(len(xs)):
			verts.append((xs[j], ys[j], zs))
		
		for i in range(len(thetas)-1):
			A = 0+cylverts
			B = i+1+cylverts
			if i+2 == len(thetas):
				C = 1+cylverts
			else:
				C = i+2+cylverts
			faces.append((A,B,C))

	return N.array(verts), N.array(faces)

def disc_verts_faces(radius, radius_in=0., radbins=10, angbins=24):
	'''
	Makes disc vertices and faces arrays to build stl geometries
	'''

	rads = N.linspace(radius_in, radius, radbins)
	thetas = N.linspace(0., 2.*N.pi, angbins)
	zs = 0.

	verts = []
	faces = []

	if radius_in == 0.:
		verts.append((0,0,0))
		for i in range(len(rads)-1):
			xs = rads[i+1]*N.cos(thetas)
			ys = rads[i+1]*N.sin(thetas)
			for j in range(len(xs)):
				verts.append((xs[j], ys[j], zs))
	else:
		for i in range(len(rads)):
			xs = rads[i]*N.cos(thetas)
			ys = rads[i]*N.sin(thetas)
			for j in range(len(xs)):
				verts.append((xs[j], ys[j], zs))

	for i in range(len(rads)-1):
		for j in range(len(thetas)-1):
			if (i==0) and (radius_in==0):
				A = 0
				B = i*len(thetas)+1
				if (i+2) == len(thetas):
					C = 1
				else:
					C = i+2
				faces.append((A,B,C))
			else:
				A = i*len(thetas)+j
				if (j+1) == len(thetas):
					B = i*len(thetas)+1
				else:
					B = A+1
				C = A + len(thetas)
				D = B + len(thetas)
				faces.append((A,B,C))
				faces.append((B,D,C))

	return N.array(verts), N.array(faces)

def rectangle_verts_faces(lx, ly, xbins, ybins):
	'''
	Makes rectangles vertices and faces arrays to build stl geometries
	'''
	xbins, ybins = xbins+1, ybins+1
	lxs, lys = N.linspace(-lx/2., lx/2., xbins), N.linspace(-ly/2., ly/2., ybins)

	verts = []
	faces = []

	for i in range(len(lxs)):
		for j in range(len(lys)):
			verts.append((lxs[i], lys[j], 0.))

	for i in range(len(lxs)-1):
		for j in range(len(lys)-1):
			A = i*ybins+j
			B = A+ybins
			C = A+1
			D = B+1
			faces.append((A,B,C))
			faces.append((B,D,C))

	return N.array(verts), N.array(faces)

def load_stl(stl_file):
	'''
	Load a STL file (binary or ASCII; also PLY and OBJ files, by their extension) as an
	array of triangles (n, 3, 3), corners on axis 1.
	'''
	return mesh_io.read_triangles(stl_file)

def make_stl(verts, faces, filename):
	'''
	Makes a binary STL file from a list of vertices and (triangle or quad) faces. Other
	formats: see ray_trace_utils.mesh_io and, for Tracer scenes with their results,
	ray_trace_utils.scene_export.
	'''
	mesh_io.write_stl(filename, mesh_io.Mesh(verts, faces))

def _option_warning(option):
	if option is not None and option != 'triangle':
		warnings.warn("stl_utils: option=%r is no longer used, triangles are TriangularFace surfaces"
			" (as in TriangulatedSurface)" % (option,), DeprecationWarning, stacklevel=3)

def _triangle_mesh(triangles):
	"""Vertices (3t, 3) and faces (t, 3) of a triangle array (t, 3, 3), corners on axis 1."""
	triangles = N.asarray(triangles, dtype=float).reshape(-1, 3, 3)
	return triangles.reshape(-1, 3), N.arange(3*len(triangles)).reshape(-1, 3)

def stl_to_tracer_geom(triangles, option=None):
	'''
	Geometry managers and placements of triangles, with the frames of TriangulatedSurface
	(see tracer.models.triangulated_surface.triangle_frames). Degenerate triangles are dropped.
	Arguments:
	- triangles: (n, 3, 3) array (or list of n (3, 3) arrays), corners on axis 0 of each triangle.
	- option: no longer used (triangles were optionally FlatSimplePolygonGM).
	Returns:
	- geoms: list of TriangularFace geometry managers
	- locs: list of location vectors for Tracer
	- rots: list of rotation matrices for Tracer
	'''
	_option_warning(option)
	_, pos, rots, edges_local = triangle_frames(*_triangle_mesh(triangles))
	geoms = [TriangularFace(e.T) for e in edges_local]
	return geoms, list(pos), list(rots)

def make_stl_tracer_object(triangles, optics, optics_args, option=None):
	'''
	Tracer object of triangles (see stl_to_tracer_geom()): a TriangulatedSurface whose faces
	each have their own optics optics(**optics_args) and their own bounding box.
	'''
	_option_warning(option)
	vertices, faces = _triangle_mesh(triangles)
	return TriangulatedSurface(vertices, faces, optics(**optics_args), copy_optics=True,
		face_bounds=True, fixed_color=(0, 1, 0), resolution=None)

def load_stl_into_tracer(stl_file, optics, optics_args, option=None):
	'''Tracer object of the triangles of a STL, PLY or OBJ file (see make_stl_tracer_object()).'''
	triangles = load_stl(stl_file)
	return make_stl_tracer_object(triangles, optics, optics_args, option)


if __name__ == "__main__":
	pass
