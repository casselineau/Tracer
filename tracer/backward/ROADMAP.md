# Backward tracing: rendering roadmap

What still needs doing for better rendering with `tracer.backward`, as of 2026-12-10
(`backward-tracing` at 74bc3c2). Review it when `backward-tracing`, `reflectance-brdf` and
`polychromatic-spectra` are merged: several items change with that merge.

Doc with renders and measurements: "Backward tracing in Tracer"
(https://claude.ai/artifact/9zb2rwEYi1BqRbeTLXYudn). Render script:
`~/tracer-doc-figures/backward_renders.py`, kept outside the repository.

## Depends on the merge

`backward-tracing` and `reflectance-brdf` both start from `polychromatic-spectra` (37bb49f).

- [ ] **Backward adapters for the new optics** (`tracer/backward/bsdf.py`, `register_adapter`).
  Until they exist, these optics are treated as delta: the result is correct, but there's no NEE on them.
  - `CookTorrance`, `TabulatedBRDF`: `f_cos`, `pdf` (the BRDF tables already sample with known
    densities and exact weights), `adjoint_ratio` (reciprocal BRDFs: 1), and `sampled_delta` false.
  - `TabulatedBSDF`, `RoughRefractiveHomogenous`: the same for both reflection and transmission,
    with the radiance scaling by (n_i/n_t)^2 on transmission. Check it against the
    `test_sky_into_glass` reference.
  - Tests: forward against backward for each, as `TestForwardBackward` does; NEE against plain paths.
- [ ] **Polychromatic rays on these optics.** Cook-Torrance and dispersive refraction reject
  polychromatic rays (75d59b1). Decide between per-wavelength evaluation and the BRDFTable
  polychromatic proxies ('mean', 'incident', source-spectrum weights, 6b37e18). Then make
  spectral NEE (adapters returning a spectral `f_cos`) use the same choice.
- [ ] **Gallery scene after the merge:** add a rough metal (Cook-Torrance), a MERL material and
  rough glass to the colour room, to show and check the new adapters.

## Caustics (speckles in renders)

The speckles are caustics. Making the specular spheres diffuse removes about 95 % of them
(room at 200 × 150, 24 batches: 1.19 % → 0.05 % of wall pixels above 3× their local median).
NEE can't sample lamp → specular → diffuse paths, and MIS only weights the strategies it has.
The user chose to document this for now (2026-12-10).

- [ ] Light tracing from the emitters (`forward_bundle()` and the forward engine), connected to the
  camera at diffuse vertices. Simplest unbiased form: the caustic split (light tracing takes
  emitter → specular chain → first diffuse vertex seen by the camera; backward tracing drops
  exactly those paths).
- [ ] Or bidirectional path tracing with MIS over all strategies (needs path-space pdfs from every
  adapter, so it's easier after the adapters above).
- [ ] Caustics seen through specular surfaces (specular → diffuse → specular paths): photon mapping or vertex
  merging, or manifold NEE.

## NEE

- [ ] Shadow rays treat every surface as opaque: light through glass is found only by the paths.
  Fixing this properly is part of the caustics work above.
- [ ] Shadow rays don't use the Kd-tree (`NEE.first_hits` loops over every surface), which is slow
  in large scenes such as heliostat fields and meshes.

## Spectral and colour

- [ ] Dispersive colour renders take one monochromatic render per wavelength (the prism took
  31). Hero-wavelength sampling (a few wavelengths per path, with spectral MIS) would give colour
  in one pass, with dispersion.
- [x] `color_only=True`: XYZ per pixel for renders (74bc3c2). Keep full spectra as the default
  for radiative transfer studies.

## Memory and speed

Peak memory is about 10 to 12 copies of (rays × wavelengths × 8 B) plus about 170 MB of imports.
The machine has 7.8 GB, shared with other jobs.

- [x] Engine `keep_last=False`, sensor bundle released after use (22f6e19).
- [ ] float32 spectra (halves the largest arrays; check the accuracy of energy integrals).
- [ ] Row-band tiling as a camera option (`BandCamera` in the render script does it outside the
  repository), so that large images fit in memory.
- [ ] Batches in parallel processes (one core per batch; the estimators merge their results).

## Known non-reciprocal optics

`SemiLambertian`, and `LambertianSpecular` with a specularity table, warn that backward results
differ from forward ones. Review this if the BRDF branch replaces them with composable optics.
