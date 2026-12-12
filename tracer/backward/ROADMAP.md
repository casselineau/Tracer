# Backward tracing: rendering roadmap

What still needs doing for better rendering with `tracer.backward`. Updated 2026-12-12, after
merging `reflectance-brdf` (composable reflective optics, BRDFs/BSDFs, polychromatic proxies) into
`backward-tracing`. Both branches already contained `polychromatic-spectra`.

Doc with renders and measurements: "Backward tracing in Tracer"
(https://claude.ai/artifact/9zb2rwEYi1BqRbeTLXYudn). Render script:
`~/tracer-doc-figures/backward_renders.py`, kept outside the repository.

## BRDF/BSDF optics in backward tracing

- [x] **Merge (2026-12-12).** All reflective optics are now `Reflector(absorptance, distribution,
  normals)`. A single `ReflectorAdapter` reads those parts: NEE on the `Diffuse`, `SpecularDiffuse`
  and `SemiDiffuse` distributions, with the adjoint correction for angle-dependent absorptances.
  Spectral `f_cos` for `Spectral`, `AngularSpectral` and `FresnelConductor` with a material.
  Guiding is now `distribution.guide` (`Reflector.guide`), and the fast spectral lookups moved
  into `reflectance.AngularSpectral`.
- [x] Cook-Torrance traced as delta agrees with forward tracing (`test_cook_torrance_floor`: 0.273 ±
  0.014 forward, 0.281 ± 0.083 backward), so the delta fallback is correct for reciprocal BRDFs.
- [ ] **NEE for the BRDFs** (the backward interval above is 6× the forward one without it).
  Until then these optics are treated as delta: the result is correct, but there's no NEE on them.
  - `CookTorranceBRDF`, `BRDFTable`, `MERLBRDF`: an evaluation of f and of the sampling density for a
    given pair of directions. The tables already sample with known densities and exact weights.
    `adjoint_ratio` is 1 for reciprocal BRDFs. Add them to `ReflectorAdapter` by distribution type.
  - `BSDFTable` (`TabulatedBSDF`), `RoughRefractiveHomogenous` (not a Reflector): the same for both reflection and transmission,
    with the radiance scaling by (n_i/n_t)^2 on transmission. Check it against the
    `test_sky_into_glass` reference.
  - Tests: forward against backward for each, as `TestForwardBackward` does; NEE against plain paths.
- [ ] **Polychromatic rays on these optics.** `reflectance-brdf` settled on the 'mean' proxy for
  BRDFTable (13e4c46). Make spectral NEE use the same choice once the BRDFs have an adapter
  (adapters returning a spectral `f_cos`). Check how Cook-Torrance with a dispersive material
  handles polychromatic rays after the merge.
- [ ] **Gallery scene:** add a rough metal (Cook-Torrance), a MERL material and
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

`SemiDiffuse` (SemiLambertian), and `SpecularDiffuse` with a specularity table, still warn that
backward results differ from forward ones (ReflectorAdapter).
