"""
Manage a field of flat or parabolic heliostats aimed at a solar tower. The tower
is assumed to be at the origin, and the aiming is done by giving the sun's
azimuth and elevation.

The local coordinates system assumes that +x is East and +y is North.

References:
.. [1] http://www.flickr.com/photos/8242576@N06/2652388885

"""
import numpy as N

from ..assembly import Assembly
from .one_sided_mirror import rect_one_sided_mirror, rect_para_one_sided_mirror, flat_quad_one_sided_mirror
from ..spatial_geometry import rotx, roty, rotz, general_axis_rotation
from ..object import AssembledObject
from ..boundary_shape import BoundaryBox

class RotationAxis(AssembledObject):
	def __init__(self,  axis=None):
		self.axis = axis
		AssembledObject.__init__(self)

	def get_rotation_axis(self):
		return N.dot(self.get_rotation()[:3,:3], self.axis)

class HeliostatField(Assembly):
	def __init__(self, positions, width, height, absorptivity, sigma, bi_var=True, focal_lengths=None, quad_params=None, MCRT_option='fast', rotation_axes_pos=N.array([[0.,0.,0.],[0.,0.,0.]]), rotation_axes_vec=N.array([[0.,0.,1.],[1.,0.,0.]]), facet_offset=None, aim_height=None):
		"""
		Generates a field of heliostats, each being a rectangular one-sided
		mirror, initially facing up (+z) until track_sun() is called.

		Each heliostat is an Assembly located at its position, holding the primary
		rotation axis and a "facet" sub-assembly located at the primary axis pivot.
		The facet holds the secondary rotation axis and the mirror. The mirror
		rotates around the secondary axis pivot, from which its centre is offset by
		facet_offset (in the mirror frame, so the offset rotates with the mirror).

		Arguments:
		positions - an (n,3) array, each row has the location of one heliostat.
		width, height - The width and height, respectively, of each heliostat.
		absorptivity - part of incident energy absorbed by the heliostat (scalar or one value per heliostat).
		sigma - Heliostats surface slope error
		bi_var - If true, the slope error is a gaussian bi-variate on x and y, if false, it is an axi-symmetrical radial gaussian error.
		focal_lengths - the focal lengths of mirrors. If None, the mirrors are flat or quadric.
		quad_params - if not None, it is an array of quadric parameters for a RectFlatQuadricSurfaceGM instance: each line is [a, b, c, d, e] the coefficients of the flat quadratic
		surface.
		MCRT_option - if 'fast' does not store any information of the heliostat hits and energy
		rotation_axes_pos - (2,3) array: positions of the primary and secondary rotation axes pivots with respect to the
			heliostat nominal position (could be the ground anchor point for example). The secondary axis pivot position is
			given at 0 angle on the primary axis and rotates with it.
		rotation_axes_vec - (2,3) array: primary and secondary rotation axes unit vectors, at 0 angle on both axes.
		facet_offset - 3-component offset of the mirror centre from the secondary axis pivot, in the mirror frame
			(eg. [0,0,0.12] for a mirror 12 cm in front of the pivot). Default: no offset.
		aim_height - if not None, height of the aiming point at the origin (tower) used by track_sun() when it is given
			neither aim_points nor aim_vectors.
		"""
		self._pos = N.array(positions, dtype=float)
		self._th = aim_height
		if facet_offset is None:
			facet_offset = N.zeros(3)
		self._facet_offset = N.array(facet_offset, dtype=float).reshape(3)

		if focal_lengths is None:
			focal_lengths = [None]*positions.shape[0]
		if quad_params is None:
			quad_params = [None]*positions.shape[0]
		if not(hasattr(absorptivity, '__len__')):
			absorptivity = N.ones(positions.shape[0])*absorptivity

		self._heliostats = []
		self.rotation_axes_pos = N.array(rotation_axes_pos, dtype=float)
		self._axes_offset = self.rotation_axes_pos[1]-self.rotation_axes_pos[0]
		for p in range(positions.shape[0]):
			primary_axis = RotationAxis(axis=rotation_axes_vec[0])
			secondary_axis = RotationAxis(axis=rotation_axes_vec[1])

			assert(not((focal_lengths[p] is not None) and (quad_params[p] is not None)))
			if (focal_lengths[p] is None) and (quad_params[p] is None):
				bounds = BoundaryBox(N.array([[-width/2., width/2.],[-height/2., height/2.],[-1e-6, 1e-6]]).T)
				mirror = rect_one_sided_mirror(width, height, absorptivity[p], sigma, bi_var, MCRT_option, bounds=bounds)
			elif focal_lengths[p] is not None:
				# the box has to contain the dish sag
				sag = (width**2+height**2)/4./(4.*N.abs(focal_lengths[p]))
				bounds = BoundaryBox(N.array([[-width/2., width/2.],[-height/2., height/2.],[-sag-1e-6, sag+1e-6]]).T)
				mirror = rect_para_one_sided_mirror(width, height, focal_lengths[p], absorptivity[p], sigma, bi_var, MCRT_option, bounds=bounds)
			else:
				mirror = flat_quad_one_sided_mirror(width, height, quad_params[p], absorptivity[p], sigma, bi_var, MCRT_option)
			mirror.set_location(self._axes_offset+self._facet_offset)
			facet = Assembly(objects=[mirror, secondary_axis], location=self.rotation_axes_pos[0])
			hstat = Assembly(objects=[primary_axis], subassemblies=[facet], location=self._pos[p])

			self._heliostats.append(hstat)

		Assembly.__init__(self, subassemblies=self._heliostats)

	def get_heliostats(self):
		"""Access the list of heliostat assemblies"""
		return self._heliostats

	def get_mirrors(self):
		"""Access the list of mirror objects (AssembledObject) of the heliostats"""
		return [h.get_assemblies()[0].get_objects()[0] for h in self._heliostats]

	def get_mirror_centres(self):
		"""(n,3) array of the global positions of the mirror centres."""
		return N.array([m.get_surfaces()[0]._temp_frame[:3,3] for m in self.get_mirrors()])

	def set_aim_height(self, h):
		"""Change the vertical position of the tower's target (aiming point at the origin)."""
		self._th = h

	def _set_mirror_rotation(self, hidx, sec_rot):
		"""Rotate the mirror of heliostat hidx around the secondary axis pivot (the facet offset rotates with it)."""
		mirror = self._heliostats[hidx].get_assemblies()[0].get_objects()[0]
		trans = N.eye(4)
		trans[:3,:3] = sec_rot
		trans[:3,3] = self._axes_offset+N.dot(sec_rot, self._facet_offset)
		mirror.set_transform(trans)

	def track_sun(self, azimuth, zenith, aim_points=None, aim_vectors=None, tracking='azimuth_elevation', tracking_error=None, tracking_limits_primary_axis=None, tracking_limits_secondary_axis=None, iterations=5):
		"""
		Aim the heliostats in a direction that brings the incident energy to
		the receiver location.

		Arguments:
		azimuth - the sun's azimuth, in radians from North, clockwise.
		zenith - angle created between the solar vector and the Z axis,
			in radians.
		aim_points - if not None, (n,3) array: an aim point for each heliostat (field coordinates)
		aim_vectors - if not None, (n,3) array: an aiming direction for each heliostat
			If neither is given, the heliostats aim at [0,0,aim_height] (see set_aim_height()).
		tracking - 'azimuth_elevation'; 'tilt_roll': tracking actuation method.
		tracking_error - standard deviation of a normal error added to each tracking angle (rad)
		tracking_limits_primary_axis, tracking_limits_secondary_axis - [min, max] angles (rad)
		iterations - with aim points, the mirror centre moves when the heliostat rotates (rotation axes
			offsets, facet offset), so the aiming is iterated from the actual mirror centres.
		"""
		sun_vec = solar_vector(azimuth, zenith)

		if aim_points is None and aim_vectors is None:
			if self._th is None:
				raise ValueError('aim_points, aim_vectors or an aim height (set_aim_height()) have to be set')
			aim_points = N.tile(N.hstack([0., 0., self._th]), (self._pos.shape[0], 1))

		if aim_points is None:
			aim_vec = N.array(aim_vectors, dtype=float) # copy: do not normalise the caller's array
			aim_vec /= N.sqrt(N.sum(aim_vec**2, axis=1)[:,None])
			trac = sun_vec + aim_vec
			trac /= N.sqrt(N.sum(trac**2, axis=1)[:,None])
			self._orient(trac, tracking, tracking_error, tracking_limits_primary_axis, tracking_limits_secondary_axis)
		else:
			aim_points = N.array(aim_points, dtype=float)
			# First guess from the nominal mirror centres (all axes at 0 angle), then iterate from the actual centres.
			centres = self._pos+self.rotation_axes_pos[1]+self._facet_offset
			for i in range(max(1, iterations)):
				aim_vec = aim_points-centres
				aim_vec /= N.sqrt(N.sum(aim_vec**2, axis=1)[:,None])
				trac = sun_vec + aim_vec
				trac /= N.sqrt(N.sum(trac**2, axis=1)[:,None])
				self._orient(trac, tracking, tracking_error if i==iterations-1 else None, tracking_limits_primary_axis, tracking_limits_secondary_axis)
				centres = N.dot(self.get_transform()[:3,:3].T, (self.get_mirror_centres()-self.get_transform()[:3,3]).T).T

	# Backward compatibility (former name of track_sun)
	aim_to_sun = track_sun

	def _orient(self, trac, tracking, tracking_error, tracking_limits_primary_axis, tracking_limits_secondary_axis):
		"""Rotate the heliostats so that the mirror normals are the (n,3) tracking vectors trac."""
		ang_err_1 = 0.
		ang_err_2 = 0.

		if tracking_limits_primary_axis is None:
			tracking_limits_primary_axis = [-N.pi, N.pi]
		if tracking_limits_secondary_axis is None:
			tracking_limits_secondary_axis = [-N.pi, N.pi]

		if tracking == 'azimuth_elevation':
			trac_az = N.arctan2(trac[:,1], trac[:,0])
			trac_ze = N.arccos(N.clip(trac[:,2], -1., 1.))
			for hidx in range(self._pos.shape[0]):
				if tracking_error is not None:
					ang_err_1 = N.random.normal(scale=tracking_error)
					ang_err_2 = N.random.normal(scale=tracking_error)
				ang_az = trac_az[hidx]+ang_err_1
				ang_ze = trac_ze[hidx]+ang_err_2
				if ang_az<-N.pi:
					ang_az += 2.*N.pi
				if ang_az>N.pi:
					ang_az -= 2.*N.pi
				if ang_az<tracking_limits_primary_axis[0] or ang_az>tracking_limits_primary_axis[1]:
					print(ang_az, 'is outside of tracking limits')
					continue
				elif ang_ze<tracking_limits_secondary_axis[0] or ang_ze>tracking_limits_secondary_axis[1]:
					print(ang_ze, 'is outside of tracking limits')
					continue

				facet = self._heliostats[hidx].get_assemblies()[0]
				prim_axis = self._heliostats[hidx].get_local_objects()[0]
				# rotate the facet (including the secondary axis) around the primary axis
				az_axis = prim_axis.get_rotation_axis()
				facet.set_rotation(general_axis_rotation(az_axis, N.pi/2.+ang_az))
				# rotate the mirror around the secondary axis
				sec_axis = facet.get_objects()[1]
				el_axis = sec_axis.get_rotation_axis()
				self._set_mirror_rotation(hidx, general_axis_rotation(el_axis, ang_ze))

		elif tracking == 'tilt_roll':
			hstat_tilt = N.arctan2(trac[:,1], trac[:,2])
			hstat_roll = N.arcsin(N.clip(trac[:,0], -1., 1.))
			for hidx in range(self._pos.shape[0]):
				if tracking_error is not None:
					ang_err_1 = N.random.normal(scale=tracking_error)
					ang_err_2 = N.random.normal(scale=tracking_error)
				ang_tilt = hstat_tilt[hidx]+ang_err_1
				ang_roll = hstat_roll[hidx]+ang_err_2

				if ang_tilt<tracking_limits_primary_axis[0] or ang_tilt>tracking_limits_primary_axis[1]:
					continue
				if ang_roll<tracking_limits_secondary_axis[0] or ang_roll>tracking_limits_secondary_axis[1]:
					continue
				tilt_rot = rotx(-ang_tilt)
				roll_rot = roty(ang_roll)
				rot = N.dot(tilt_rot[:3,:3], roll_rot[:3,:3])

				# the whole heliostat rotates: rotation axes back to 0 angle
				self._heliostats[hidx].get_assemblies()[0].set_rotation(N.eye(3))
				self._set_mirror_rotation(hidx, N.eye(3))
				self._heliostats[hidx].set_rotation(rot)
		else:
			raise ValueError("tracking is 'azimuth_elevation' or 'tilt_roll', not %r"%(tracking,))

		# Sub-assemblies update their children with their own transform only: propagate the whole
		# field's transforms down to the surfaces (keeps the field's own location and rotation).
		self.transform_children()

	def get_tracking_vectors(self):
		"""List of (3,1) arrays: the global normal of each mirror (local +z of its surface)."""
		return [N.vstack(m.get_surfaces()[0]._temp_frame[:3,2]) for m in self.get_mirrors()]

def solar_vector(azimuth, zenith):
	"""
	Calculate the solar vector using zenith and azimuth.
	
	Arguments:
	azimuth - the sun's azimuth, in radians, from North increasing towards to the East
	zenith - angle created between the solar vector and the Z axis, 
		in radians.
	
	Returns: a 3-component 1D array with the solar vector.
	"""
	azimuth = N.pi/2.-azimuth
	if azimuth<0.: azimuth += 2*N.pi
	sun_x = N.sin(zenith)*N.cos(azimuth)
	sun_y = N.sin(zenith)*N.sin(azimuth)
	sun_z = N.cos(zenith)

	sun_vec = N.r_[sun_x, sun_y, sun_z] 

	return sun_vec

def radial_stagger(start_ang, end_ang, az_space, rmin, rmax, r_space):
	"""
	Calculate positions of heliostats in a radial-stagger field. This is a
	common way to arrange heliostats.
	
	Arguments:
	start_ang, end_ang - the angle in radians CW from the X axis that define
		the field's boundaries.
	az_space - the azimuthal space between two heliostats, in [rad]
	rmin, rmax - the boundaries of the field in the radial direction.
	r_space - the space between radial lines of heliostats.
	
	Returns:
	An array with an x,y row for each heliostat (shape n,2)
	"""
	rs = N.r_[rmin:rmax:r_space]
	angs = N.r_[start_ang:end_ang:az_space/2]
	
	# 1st stagger:
	xs1 = N.outer(rs[::2], N.cos(angs[::2])).flatten()
	ys1 = N.outer(rs[::2], N.sin(angs[::2])).flatten()
	
	# 2nd stagger:
	xs2 = N.outer(rs[1::2], N.cos(angs[1::2])).flatten()
	ys2 = N.outer(rs[1::2], N.sin(angs[1::2])).flatten()
	
	xs = N.r_[xs1, xs2]
	ys = N.r_[ys1, ys2]
	
	return N.vstack((xs, ys)).T
