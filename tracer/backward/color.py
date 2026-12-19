"""
Colour images from spectral radiance images (cameras with a spectral_grid).

The CIE 1931 2 degree colour matching functions are the analytic multi-lobe fit of Wyman, Sloan and
Shirley, "Simple analytic approximations to the CIE XYZ color matching functions", Journal of
Computer Graphics Techniques 2(2), 2013 (within about 1% of the tabulated functions). XYZ are
converted to sRGB (IEC 61966-2-1, D65 white).

Typical use, with uncertainties (the colour of each batch is linear in its spectral values):

	est = Estimator(relative_CI=False)
	for i in range(n_batches):
		est.update(backward_trace(engine, camera, emitters, nee=True).rgb.ravel(), camera_rays)
	rgb, ci = est.mean.reshape(H, W, 3), est.get_CI().reshape(H, W, 3) # linear sRGB, cd/m2 scale
	save_image(encode(rgb), 'render.png')

The spectral grid of the camera should resolve the colour matching functions: about 10 nm steps
over 380-780 nm. With color_only=True, cameras keep only the XYZ of each
pixel (accumulated during the trace, the same values), not its spectrum: less memory for renders.
"""
import numpy as N
from tracer import spectral

_LOBES = {
	'x': ((1.056, 599.8, 37.9, 31.0), (.362, 442.0, 16.0, 26.7), (-.065, 501.1, 20.4, 26.2)),
	'y': ((.821, 568.8, 46.9, 40.5), (.286, 530.9, 16.3, 31.1)),
	'z': ((1.217, 437.0, 11.8, 36.0), (.681, 459.0, 26.0, 13.8)),
	}

# Linear sRGB from XYZ (D65).
XYZ_TO_SRGB = N.array([
	[3.2406, -1.5372, -0.4986],
	[-0.9689, 1.8758, 0.0415],
	[0.0557, -0.2040, 1.0570]])

K_M = 683. # lm/W, maximum luminous efficacy

def cie_xyz(wavelengths):
	"""Colour matching functions x, y, z (3 by n) at wavelengths in metres."""
	nm = N.asarray(wavelengths, dtype=float)*1e9
	cmf = N.zeros((3,) + nm.shape)
	for k, c in enumerate('xyz'):
		for a, mu, s1, s2 in _LOBES[c]:
			s = N.where(nm < mu, s1, s2)
			cmf[k] += a*N.exp(-.5*((nm - mu)/s)**2)
	return cmf

def xyz_image(batch):
	"""
	CIE XYZ (shape (height, width, 3)) of a spectral camera Batch: Y is the luminance (cd/m2) of
	the spectral radiance (W/m2/sr/m), X and Z on the same scale.
	"""
	if getattr(batch, '_xyz', None) is not None: # colour-only sensor: accumulated during the trace
		return batch._xyz
	if batch.spectral is None:
		raise ValueError('xyz_image needs a spectral camera (spectral_grid=)')
	grid = batch.grid
	weighted = batch.spectral[..., None, :]*cie_xyz(grid)
	return K_M*spectral.integrate(weighted.reshape(-1, len(grid)).T, grid).T.reshape(batch.spectral.shape[:-1] + (3,))

def xyz_to_rgb(xyz):
	"""Linear sRGB (D65) of XYZ values (shape (..., 3)): linear, unclipped (out-of-gamut colours
	have negative components), so that means and uncertainties carry over."""
	return N.tensordot(N.asarray(xyz, dtype=float), XYZ_TO_SRGB, axes=([-1], [1]))

def encode(rgb, exposure=None):
	"""
	Display sRGB values in [0, 1] (shape (..., 3)) of linear sRGB values, e.g. the mean of
	Batch.rgb over batches: the value exposure (default: the 99.5th percentile of the
	luminance) is shown as white; out-of-gamut and overexposed colours are clipped.
	"""
	rgb = N.asarray(rgb, dtype=float)
	if exposure is None:
		Y = N.tensordot(rgb, N.linalg.inv(XYZ_TO_SRGB)[1], axes=([-1], [0]))
		exposure = N.percentile(Y, 99.5)
		exposure = exposure if exposure > 0. else 1.
	rgb = N.clip(rgb/exposure, 0., 1.)
	return N.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1./2.4) - .055)

def srgb(xyz, exposure=None):
	"""Display sRGB values in [0, 1] of XYZ values: encode(xyz_to_rgb(xyz), exposure)."""
	return encode(xyz_to_rgb(xyz), exposure)
