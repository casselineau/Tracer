# Defines an assembly class, where an assembly is defined as a collection of AssembledObjects.

import operator
import numpy as N

from tracer.spatial_geometry import general_axis_rotation
from tracer.has_frame import HasFrame

class Assembly(HasFrame):
	"""
	Defines an assembly of objects or sub-assemblies.
	
	Attributes:
	_objects - a list of the objects the assembly contains
	_assemblies - a list of the sub assemblies the assembly contains
	"""
	def __init__(self, objects=None, subassemblies=None, location=None, rotation=None):
		"""
		Arguments:
		objects (optional) - a list of AssembledObject instances that are part
			of this assembly.
		subassemblies (optional) - a list of Assembly instances to be
			transformed together with this assembly.
		location, rotation - passed on to HasFrame.
		"""
		if objects is None:
			objects = []
		self._objects = objects

		if subassemblies is None:
			subassemblies = []
		self._assemblies = subassemblies

		HasFrame.__init__(self, location, rotation)

	def global_to_local(self, points):
		"""
		Transform a set of points in the global coordinates back into the frame
		used during tracing.
		
		Arguments:
		points - a 3 x n array for n 3D points
		
		returns:
		local - a 3 x n array with the respective points in local coordinates.
		"""
		proj = N.round(N.linalg.inv(self._temp_frame), decimals=9)
		return N.dot(proj, N.vstack((points, N.ones(points.shape[1]))))

	def get_local_objects(self):
		"""
		Get the list of objects belonging directly to this assembly, without
		querying the child assemblies.
		"""
		return self._objects

	def get_assemblies(self):
		return self._assemblies
	
	def get_objects(self):
		"""
		Generates a list of AssembledObject instances belonging to this assembly
		or its subassemblies.
		"""
		return N.hstack([[]+os for os in [asm.get_objects() for asm in self._assemblies] if os] + self._objects).tolist()
		
	def get_surfaces(self):  
		"""
		Generates a list of surface objects out of all the surfaces in the
		objects and subassemblies belonging to this assembly.
		
		The surfaces are guarantied to be in the order that each object returns
		them, and the objects are guarantied to be ordered the same as in 
		self.get_objects()
		"""
		surfaces = [surface for obj in self.get_objects() for surface in obj.get_surfaces()]
		return surfaces

	def add_object(self, object, transform=None):
		"""
		Adds an object to the assembly.
		
		Arguments: 
		objects - the AssembledObject to add
		transform - the transformation matrix (as an array object) that describes 
			the object in the coordinate system of the Assembly
		"""
		self._objects.append(object)
		if transform is not None:
			object.set_transform(transform)
		self.transform_children()

	def add_assembly(self, assembly, transform=None):
		"""Adds an assembly to the current assembly.
		
		Arguments:
		assembly - the assembly object to add
		transform - the transformation matrix (as an array object) that describes the 
			new assembly in the coordinate system of the current assembly
		"""

		self._assemblies.append(assembly)
		if transform is not None:
			assembly.set_transform(transform)
		self.transform_children()

	def set_rotation(self, rotation):
		"""
		A recursive version of the parent's set_rotation. Changes the rotation
		part of the assembly's transform, and updates the assembly's children's
		transform accordingly.
		
		Arguments:
		rotation - a 3x3 rotation matrix.
		"""
		HasFrame.set_rotation(self, rotation)
		self.transform_children()
	
	def set_location(self, location):
		"""
		A recursive version of the parent's set_rotation. Changes the location
		part of the assembly's transform, and updates the assembly's children's
		transform accordingly.
		
		Arguments:
		location - a 3-component location vector.
		"""
		HasFrame.set_location(self, location)
		self.transform_children()
	
	def set_transform(self, transform):
		HasFrame.set_transform(self, transform)
		self.transform_children()

	def transform_children(self, assembly_transform=N.eye(4)):
		"""
		Transforms the entire assembly
		
		Arguments:
		assembly_transform - the transformation into the parent assembly containing the 
			current assembly
		"""
		const_t = self.get_transform()

		for obj in self._assemblies + self._objects:
			obj.transform_children(N.dot(assembly_transform, const_t))

	def reset_all_optics(self):
		for s in self.get_surfaces():
			if hasattr(s.get_optics_manager(), 'reset'):
				s.get_optics_manager().reset()

	def get_scene_graph(self, resolution, fluxmap, trans, vmin, vmax, bounding_boxes, infinite_size=None,
			registry=None, parents=()):
		"""
		Coin3D scene graph of the assembly. With bounding_boxes, the axis-aligned
		boxes of the BoundaryBox boundaries of every object in this assembly and its
		sub-assemblies are drawn as black wireframes, in global coordinates.
		Other arguments as in Surface.get_scene_graph(); parents are the containers of this
		assembly, as (container, index) pairs (index: its place in its parent's sub-assemblies,
		None for the top assembly).
		"""
		from pivy import coin
		n0 = coin.SoSeparator()
		n = self.get_scene_graph_transform()

		# Boxes are in global coordinates: drawn once, here, outside the
		# assembly transforms, so the sub-assemblies do not draw them.
		if registry is None:
			for asm in self._assemblies:
				n.addChild(asm.get_scene_graph(resolution, fluxmap, trans, vmin, vmax, False, infinite_size))
			for obj in self._objects:
				n.addChild(obj.get_scene_graph(resolution, fluxmap, trans, vmin, vmax, infinite_size))
		else:
			if not parents:
				parents = ((self, None),)
			for k, asm in enumerate(self._assemblies):
				n.addChild(asm.get_scene_graph(resolution, fluxmap, trans, vmin, vmax, False, infinite_size,
					registry=registry, parents=tuple(parents) + ((asm, k),)))
			for k, obj in enumerate(self._objects):
				n.addChild(obj.get_scene_graph(resolution, fluxmap, trans, vmin, vmax, infinite_size,
					registry=registry, parents=tuple(parents) + ((obj, k),)))
		n0.addChild(n)

		if bounding_boxes:
			coords, nedges = [], []
			for obj in self.get_objects():
				for b in obj.get_boundaries():
					if not hasattr(b, '_AABB'):
						continue # only boxes have an axis-aligned box to draw
					(x0, y0, z0), (x1, y1, z1) = N.asarray(b._AABB, dtype=float)
					# base and roof loops, then the 4 columns
					coords += [(x0,y0,z0), (x1,y0,z0), (x1,y1,z0), (x0,y1,z0), (x0,y0,z0)]
					coords += [(x0,y0,z1), (x1,y0,z1), (x1,y1,z1), (x0,y1,z1), (x0,y0,z1)]
					nedges += [5, 5]
					for x, y in ((x0,y0), (x1,y0), (x1,y1), (x0,y1)):
						coords += [(x,y,z0), (x,y,z1)]
						nedges.append(2)
			if coords:
				coords = [tuple(map(float, c)) for c in coords]
				bb = coin.SoSeparator()
				ma1 = coin.SoMaterial()
				ma1.diffuseColor = (0., 0., 0.)
				bb.addChild(ma1)
				ds = coin.SoDrawStyle()
				ds.style = ds.LINES
				ds.lineWidth = 1
				bb.addChild(ds)
				co = coin.SoCoordinate3()
				co.point.setValues(0, len(coords), coords)
				bb.addChild(co)
				ls = coin.SoLineSet()
				ls.numVertices.setValues(0, len(nedges), nedges)
				bb.addChild(ls)
				n0.addChild(bb)
		return n0
		
# vim: ts=4
