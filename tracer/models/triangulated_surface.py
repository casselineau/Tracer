import copy
import os
import tarfile
import urllib.request

import numpy as np
from ..object import AssembledObject
from ..surface import Surface
from ..triangular_face import TriangularFace
from ..boundary_shape import BoundaryBox

class TriangulatedSurface(AssembledObject):
    """
    Represent a set of triangular faces composing a surface.
    """
    
    def __init__(self, vertices, faces, optics, transform=None, copy_optics=False, resolution=2,
            name=None, face_bounds=False):
        """
        Create the triangular faces from a list of vertices and the topology
        information. Somewhat like VRML's IndexedFaceSet, only limited to
        triangular faces.
        
        Arguments:
        vertices - an (n,3) array of n 3D points in the object's frame.
        faces - an (n,3) integer array, each row is 3 indices into the
            vertices array, for the 3 vertices of one triangular face.
        optics - the optics manager to assign each surface.
        transform - a 4x4 array representing the homogenous transformation 
            matrix of this object relative to the coordinate system of its 
            container
        copy_optics - if True, each face gets its own deep copy of optics, so that an
            optics recording hits keeps those of each face apart (needed for fluxmaps).
            False: all faces share optics.
        resolution - mesh and fluxmap resolution of each face (points per edge, see
            TriangularFace.mesh()): 2 draws each triangle as one face with one flux value.
            None: the scene's.
        name - optional label of the object, shown by the interactive viewer.
        face_bounds - True: one BoundaryBox per face (its surface only), so that the
            Kd-tree acceleration resolves the faces. False (default): no boundary.

        The faces kept (degenerate ones are dropped) are in self.surfaces; self.face_index
        holds the row of faces each one comes from.
        """
        vertices = np.asarray(vertices, dtype=float)
        faces = np.asarray(faces, dtype=int)
        rows = np.arange(len(faces))
        pos = vertices[faces[:,0]]
        edges = vertices[faces[:,1:],:] - pos[:,None,:]
        edge_norms = np.sqrt(np.sum(edges**2, axis=2))
        non_degenerate = np.all(abs(edge_norms) > 1e-8, axis=1)
        edges = edges[non_degenerate]
        edge_norms = edge_norms[non_degenerate]
        pos, rows = pos[non_degenerate], rows[non_degenerate]
        
        xs = edges[:,0] / edge_norms[:,0,None]
        zs = np.cross(xs, edges[:,1])
        zs /= np.sqrt((zs**2).sum(-1))[:,None]
        non_collinear = np.any(abs(zs) > 1e-6, axis=1)
        xs = xs[non_collinear]
        zs = zs[non_collinear]
        ys = np.cross(zs, xs)
        edges = edges[non_collinear]
        pos, rows = pos[non_collinear], rows[non_collinear]
        
        rots = np.concatenate((xs[...,None], ys[...,None], zs[...,None]), axis=2)
        edges_local = np.sum(rots.transpose(0,2,1)[:,None,...]*\
            edges[:,:,None,:], axis=3)
        
        face_list = [Surface(TriangularFace(edges_local[face_ix].T),
            copy.deepcopy(optics) if copy_optics else optics,
            location=pos[face_ix], rotation=rots[face_ix], resolution=resolution,
            name='face %i' % rows[face_ix]) for face_ix in range(xs.shape[0])]
        self.face_index = rows
        
        bounds = None
        if face_bounds:
            # Padded so that faces in an axis-aligned plane get a box with some thickness.
            pad = 1e-9*np.ptp(vertices, axis=0).max()
            tri = vertices[faces[rows]]
            bounds = [BoundaryBox([lo - pad, hi + pad], surfaces=[k])
                for k, (lo, hi) in enumerate(zip(tri.min(axis=1), tri.max(axis=1)))]
        AssembledObject.__init__(self, face_list, bounds, transform=transform, name=name)

def read_ply(path):
    """
    Vertices and triangles of a PLY mesh file (ascii or binary): returns an (n,3) float
    array of vertex coordinates and an (m,3) int array of vertex indices. Faces with more
    than 3 vertices are split into triangles as fans; other elements and vertex properties
    are skipped.
    """
    types = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1', 'short': 'i2', 'int16': 'i2',
        'ushort': 'u2', 'uint16': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
        'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8'}
    with open(path, 'rb') as f:
        if f.readline().strip() != b'ply':
            raise ValueError('%s: not a PLY file' % path)
        fmt, elements = None, [] # elements: [name, count, [(prop name, type or (count type, item type))]]
        while True:
            line = f.readline()
            if not line:
                raise ValueError('%s: no end_header' % path)
            words = line.decode('ascii', 'replace').split()
            if not words or words[0] in ('comment', 'obj_info'):
                continue
            if words[0] == 'format':
                fmt = words[1]
            elif words[0] == 'element':
                elements.append([words[1], int(words[2]), []])
            elif words[0] == 'property':
                if words[1] == 'list':
                    elements[-1][2].append((words[4], (types[words[2]], types[words[3]])))
                else:
                    elements[-1][2].append((words[2], types[words[1]]))
            elif words[0] == 'end_header':
                break
        if fmt not in ('ascii', 'binary_little_endian', 'binary_big_endian'):
            raise ValueError('%s: unknown PLY format %s' % (path, fmt))
        end = '<' if fmt == 'binary_little_endian' else '>'
        verts, faces = None, []
        if fmt == 'ascii':
            tokens = iter(f.read().split())
        for name, count, props in elements:
            has_list = any(isinstance(t, tuple) for _, t in props)
            if fmt != 'ascii' and not has_list: # fixed-size records
                dt = np.dtype([(p, end + t) for p, t in props])
                data = np.frombuffer(f.read(dt.itemsize*count), dtype=dt, count=count)
                if name == 'vertex':
                    verts = np.column_stack([data[c].astype(float) for c in 'xyz'])
                continue
            rows = []
            for _ in range(count):
                row = {}
                for p, t in props:
                    if isinstance(t, tuple):
                        if fmt == 'ascii':
                            n = int(next(tokens))
                            row[p] = [int(next(tokens)) for _ in range(n)]
                        else:
                            n = int(np.frombuffer(f.read(np.dtype(t[0]).itemsize), end + t[0])[0])
                            row[p] = np.frombuffer(f.read(np.dtype(t[1]).itemsize*n), end + t[1]).tolist()
                    elif fmt == 'ascii':
                        row[p] = float(next(tokens))
                    else:
                        row[p] = np.frombuffer(f.read(np.dtype(t).itemsize), end + t)[0]
                rows.append(row)
            if name == 'vertex':
                verts = np.array([[r['x'], r['y'], r['z']] for r in rows], dtype=float)
            elif name == 'face':
                key = 'vertex_indices' if rows and 'vertex_indices' in rows[0] else 'vertex_index'
                for r in rows:
                    v = r[key]
                    faces.extend([v[0], v[k], v[k + 1]] for k in range(1, len(v) - 1))
    if verts is None:
        raise ValueError('%s: no vertices' % path)
    return verts, np.array(faces, dtype=int).reshape(-1, 3)

BUNNY_URL = 'https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz'
BUNNY_FILES = {1: 'bun_zipper.ply', 2: 'bun_zipper_res2.ply', 3: 'bun_zipper_res3.ply', 4: 'bun_zipper_res4.ply'}

def stanford_bunny(level=4, cache_dir=None):
    """
    Vertices and triangles of the Stanford bunny (Stanford University Computer Graphics
    Laboratory, Stanford 3D Scanning Repository: credit them when using it; see
    https://graphics.stanford.edu/data/3Dscanrep/). Downloaded once (4.9 MB) into
    cache_dir (default ~/.cache/tracer/meshes), not part of Tracer.

    level - 4: 948 triangles, 3: 3851, 2: 16301, 1: 69451 (the zipper reconstructions).
    The bunny is about 0.155 m wide, 0.15 m high (along +y) and 0.12 m deep, its base
    near y = 0.033 m.
    """
    if level not in BUNNY_FILES:
        raise ValueError('level is one of %s' % sorted(BUNNY_FILES))
    if cache_dir is None:
        cache_dir = os.path.join(os.path.expanduser('~'), '.cache', 'tracer', 'meshes')
    path = os.path.join(cache_dir, BUNNY_FILES[level])
    if not os.path.exists(path):
        os.makedirs(cache_dir, exist_ok=True)
        archive = os.path.join(cache_dir, 'bunny.tar.gz')
        if not os.path.exists(archive):
            print('Downloading the Stanford bunny from %s ...' % BUNNY_URL)
            urllib.request.urlretrieve(BUNNY_URL, archive + '.part')
            os.replace(archive + '.part', archive)
        with tarfile.open(archive, 'r:gz') as tar:
            for level_k, name in BUNNY_FILES.items(): # only these files, read as data
                out = os.path.join(cache_dir, name)
                if not os.path.exists(out):
                    member = tar.extractfile('bunny/reconstruction/' + name)
                    with open(out + '.part', 'wb') as f:
                        f.write(member.read())
                    os.replace(out + '.part', out)
    return read_ply(path)
