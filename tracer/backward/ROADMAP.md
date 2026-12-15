# Backward tracing: rendering roadmap

What still needs doing for better rendering with `tracer.backward`. Updated 2026-12-12 (second pass: most items done), after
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
- [x] **NEE for the BRDFs (2026-12-12).** `CookTorranceBRDF`, `BRDFTable` (including MERL tables
  with exact weights), `MERLSampler` and `BSDFTable` now have `value(theta_i, o, wavelength)` and
  `pdf(theta_i, o, wavelength, polychromatic)`. `ReflectorAdapter` uses them for NEE with MIS.
  - The densities are exact for the tables, MERL and BSDF tables: each sampled ray's weight is
    value·cos/pdf to rounding (`TestDensities`). For `interpolation='nodes'` they are the expected
    mixture over the nodes. For Cook-Torrance with a Lambertian lobe they are the mixture of the two
    lobes, while the weights are per lobe. MIS (balance heuristic) stays unbiased with any density
    used consistently, so only the variance depends on it.
  - Non-reciprocal BRDFs (`alpha(theta_i)`, tables not symmetric in theta_i and theta_r, exact
    BRDF functions) get `adjoint_ratio = f(w, -d)/f(-d, w)`. In the lamp-floor scene, the result
    did not change measurably without it: NEE uses the physical f, and MIS takes most of the
    remaining weight off BSDF-sampled paths.
  - Lamp-floor scene, 8 × 20 000 rays: backward agrees with forward for all of them, with an
    interval 2.6–85× narrower than BSDF sampling alone (`test_brdf_nee`,
    `test_brdf_nee_reduces_variance`). Polychromatic and monochromatic sensors agree with a grey
    Cook-Torrance at each wavelength's index (`test_spectral_brdf`). Spectral tables use the
    'mean' proxy density, as their sampling does.
- [x] **`RoughRefractiveHomogenous` (2026-12-12):** `RoughRefractiveAdapter`, NEE on both sides.
  Backward rays keep the optics' weights (the microfacet BSDF obeys radiance reciprocity,
  f(b→a) = f(a→b)·(n_a/n_b)², checked numerically) and the tally's (n_s/n)² scaling. A shadow ray
  through the interface is scored with the incoming ray's index, so transmission `f_cos` carries
  (n_a/n_b)². Forward and backward agree at α = 0.1, 0.3, 0.6 (`test_rough_glass_nee`).
  `alpha(theta_i)` is not reciprocal and is not corrected (warning).
- [x] **`one_sided` Reflectors (2026-12-12):** reproduced (NEE scored 0.34 where the answer is 0),
  fixed: the wrapper passes the geometry to `prepare()`, and `f_cos` is 0 on back-side hits
  (`TestOneSided`).
- [ ] **Gallery scene:** add a rough metal (Cook-Torrance), a MERL material and a diffuser sheet
  (`BSDFTable`) to the colour room, to show the BRDF NEE.

## Caustics (speckles in renders)

- [x] **Caustic split (2026-12-12), `backward_trace(caustics=n_light_rays)`, unbiased.** Light
  tracing from surface and point emitters through ≥ 1 delta interaction, connected to the camera at
  every later non-delta vertex. The backward rays drop exactly those paths (camera sees the first
  vertex directly; last non-delta vertex followed by ≥ 1 delta before a light-traced emitter). Both
  sides classify interactions with the same adapters. Checks: flat mirror against the exact
  virtual-lamp image, ratio 1.0006 ± 0.0028 (pinhole) and 0.9989 ± 0.0025 (orthographic);
  backward-only and split images agree with a large lamp (mirror ball, glass ball, mirror wall).
  Room 200 × 150, 24 batches: speckled pixels 1.14 % → 0.46 %, 14 s → 23 s.
- [x] **Photons, `photons=k`, rendering mode only (`mode='render'`), biased (consistent).** Decided
  2026-12-13: refused in the default `mode='exact'`, so measurements stay unbiased; `Batch.mode`
  records the mode. Caustics seen through delta surfaces:
  k-NN density estimate ((k−1)/(π r_k²)) at the first non-delta vertex of backward rays that
  passed delta interactions first. Flat-mirror photon radiance / exact: median 1.004, sum 0.990.
  Room: 0.46 % → 0.32 %, 36 s. Bias: blur over r_k (sharp caustic edges), underestimate where the
  disc crosses a surface edge, curvature within r_k. Sharp mirror edge with an analytic answer
  (3.8 cm wide): 8–39 cm with photons, 4–15 % of the light spilled past it (k = 10–200, 50 k–800 k
  light rays).
- [ ] Rendering mode: further visual-only options (sample clamping, denoising) go behind
  `mode='render'` too, added to the biased list in `backward_trace`.
- [ ] **Not done: BDPT with MIS over all strategies.** Unbiased for every path class, including
  caustics seen in mirrors, which only photons give here. Large: path-space pdfs for every
  adapter, both directions.
- [x] Shadow rays through glass: no longer needed for caustics (light through glass onto diffuse
  surfaces is light traced, or found by photons when seen through glass).

## NEE

- [x] Shadow rays treat every surface as opaque: covered by the caustic split above.
- [x] Shadow rays use the engine's Kd-tree with `accel` (2026-12-12): identical scores
  (`TestNEEAccel`), 1.8× faster overall on a 400-plate scene.

## Spectral and colour

- [x] **Dispersion with polychromatic rays (2026-12-14).** Unbiased, allowed in exact mode
  (`tracer/dispersion.py`). It replaces hero-wavelength sampling: proxy sampling with a mixture
  proxy is its full-spectrum form.
  1. Smooth dispersive glass (`Refractive`, `RefractiveAbsorbant` with material callables):
     wavelength collapse. Node j is drawn with probability w_j S_j/E, and the spectrum becomes
     E/w_j at node j only. Energy is kept exactly, E[S'] = S, and a collapsed ray keeps its node at
     later interfaces. Absorption is computed per node in dispersive media. Scattering media still
     refuse polychromatic rays.
  2. Rough dispersive glass: new `RoughRefractive(material_1, material_2, alpha)`. One direction
     is sampled per ray, with the indices of a node drawn ∝ w_k S_k. Node k is weighted
     f_k|cos|/p_mix, with p_mix = Σ c_m p_m (balance heuristic over wavelengths). Wrong-side
     samples get weight 0, so the mixture density stays exact. `DispersiveRoughAdapter` gives NEE
     a per-node f_cos and the scalar p_mix for the MIS weights. Per-node values are evaluated in
     chunks of 8192 rays: peak 231 MB for 100 k rays × 31 nodes (679 MB unchunked).
  3. Checks (`tests/test_dispersion.py`, `TestDispersion` in `tests/test_backward.py`):
     - Snell directions and tags per node, exact.
     - Fresnel transmittance per node within 1.6σ.
     - Rough angular distributions per node match monochromatic rays (|z| ≤ 2.1).
     - Glass ball over striped lamps: polychromatic vs one monochromatic camera per node, for smooth,
       rough and rough + caustic split, all agree. A non-dispersive mutant fails the test (12
       pixels over 3.5σ at the first node).
     - Prism 480 × 270, about equal time (295 s vs 254 s): colour means agree within 0.3 %, but the
       residual noise behind the prism is 1.3× (R) to 1.9× (G, B) higher than with 31 per-node
       passes. Parts of the image not seen through dispersive glass keep full spectra and stay
       colour-noise free.
  Limits: dispersion is resolved at the grid nodes; refining the grid mid-trace interpolates
  collapsed spectra.
- [x] **Sensors and emitters in dispersive media (2026-12-14).** The tally's (n_s/n)² is per node:
  a sensor's `ref_index` may be a material callable (n_s per node), and the index n of the
  medium where the light is reached is found per node by `dispersion.Media` from the rays'
  ref_index tag and the scene's dispersive materials. `DispersiveRoughAdapter` uses the same
  per-node incident index. Before, a lamp inside dispersive glass reached by rays that kept their
  spectrum (through `RoughRefractive`) was 13 % off at 400 nm (`test_emitter_in_dispersive_glass`).
  Sensor in dispersive glass under a sky: the exact Fresnel integral at each node
  (`test_sensor_in_dispersive_glass`). Light-traced emitters can be given their own medium
  (`ref_index`, `scat_coeff` attributes; default: the camera's). Ambiguity left: two dispersive
  materials with the same index at a ray's tag wavelength are not told apart (the first wins).
- [x] **Stratified collapse (2026-12-15), `PinholeCamera(..., stratified=True)`.** The spp rays of
  a pixel draw their collapse node from different shares of their energy (ray k from the k-th of
  spp shares, `dispersion.strata`), so each pixel covers the whole spectrum with the rays it
  already has. Same rays, same memory; the pixel mean stays unbiased (a pixel's rays are
  identically distributed up to the collapse and take every stratum once), but the within-batch
  per-pixel statistics are no longer valid (use between-batch ones, as `render()`). Prism 240 × 135,
  spp 4, 31 nodes, 256 batches (345 s): colour error inside the prism 0.071 → 0.048 (2.2× the
  efficiency), per-node error unchanged (0.190 → 0.182), rest of the image unchanged; z against the
  31-pass reference: mean −0.05, sd 1.09, as without stratification. Single-wavelength tracing stays
  about 3× more efficient inside the glass (was 5.8×). Ball test, spp 120, 4 nodes: per-node
  variance 2.4× lower (`test_smooth_stratified`, `TestCollapse.test_stratified`).
- [x] **Reflect before collapse (2026-12-15), `Refractive._polychromatic_refraction`.** The
  reflected direction is the same for every wavelength, so only refracted rays are collapsed.
  Fresnel R_k at every node; reflection with probability P = the ray's reflected energy share,
  reflected spectrum S R/P (whole spectrum), refracted S (1 - R)/(1 - P) then collapsed (stratified
  if the camera is). Unbiased; for a single-node ray it is the monochromatic Fresnel choice.
  Gallery BK7 ball (48 batches): noise in the lamp reflection 15 % → 7 %, brightest 0.3 % of
  pixels 2.5× lower variance, whole image 1.2×, z against the previous render mean 0.02, sd 0.97;
  render time 395 → 441 s (Fresnel at 31 nodes).
- [ ] Colour-weighted collapse: draw the node in proportion to S_k times the colour matching
  functions for colour renders. Unbiased (any p_k > 0 where S_k > 0), but the rays no longer keep
  their energy, so a rendering option.
- [ ] Spectral splatting at the camera (discussed 2026-12-15): follow one colour through the glass to
  the first non-delta point, then give the other colours to the pixels that see that point. Exact
  only with the per-colour solve of the specular chain and the sample-count (Jacobian) weight; a
  locally flat version would be a rendering option.
- [x] `color_only=True`: XYZ per pixel for renders (74bc3c2). Keep full spectra as the default
  for radiative transfer studies.

## Scattering media

- [x] **Scattering media in backward tracing (2026-12-14).** `RefractiveScattering*` and the
  scattering periodic boundaries failed in backward traces (camera rays had no `scat_coeff`).
  Sensors take `scat_coeff` (default 0, set automatically when the scene has scattering optics);
  light-traced rays too. Scattering is reciprocal here (wavelength-independent coefficient,
  symmetric Henyey-Greenstein phase function, absorption by path length), so backward rays use the
  forward sampling unchanged. Scattering events are delta for NEE and for the caustic split, on
  both sides. Checks: scattering glass slab (optical depth 1, g = 0.5), forward = backward
  (`test_scattering_slab`); scattering ball with and without the caustic split (8 % of the image
  light traced) agree (`test_scattering_caustic_split`).
- [x] **Polychromatic rays in scattering media with dispersive interfaces.** No longer refused:
  scattered rays keep their spectrum, the rays reaching the interface are collapsed. Fixed the
  indexing of the collapsed spectra when only part of the rays reach the interface
  (`test_scattering_medium` in tests/test_dispersion.py; polychromatic vs per-node monochromatic
  slab, `test_dispersive_scattering_slab`).
- [ ] NEE inside media: shadow rays through the medium's boundary (index-matched boundaries,
  transmittance exp(-mu_s d) along the shadow ray) and phase-function NEE at scattering vertices.
  Large variance gains for fog-like media; needs shadow rays that see through surfaces.
- [ ] Spectrally dependent scattering (mu_s(lambda), g(lambda)): spectral MIS of the free paths
  (distance sampled with one node's coefficient, the others weighted by their transmittance ratio
  over the mixture density), as the rough-interface mixture proxy. Forward optics first.

## Memory and speed

Peak memory is about 10 to 12 copies of (rays × wavelengths × 8 B) plus about 170 MB of imports.
The machine has 7.8 GB, shared with other jobs.

- [x] Engine `keep_last=False`, sensor bundle released after use (22f6e19).
- [x] float32 spectra, `spectra_dtype=numpy.float32` on sensors (2026-12-12): kept through
  inherit, set_spectra and joins (also after resampling). Room 240 × 180: peak traced memory
  110 → 70 MB. Results within 1e-5 relative on a spectral floor (`TestSinglePrecision`); scores
  accumulate in float64. Default stays float64.
- [x] Row bands: camera `rows=(r0, r1)` and `render(..., band_rows=)` with per-pixel batch
  standard errors (`TestRender`).
- [x] Parallel batches: `render(..., processes=k)` and `trace_batches()` (fork); seeds drawn in the
  parent, so results do not depend on the number of processes.

## Known non-reciprocal optics

- [x] `SemiDiffuse` and `SpecularDiffuse` with a specularity table (2026-12-12): backward rays are
  sampled from the physical BRDF (`reflectance.AdjointSemiDiffuse`, `AdjointSpecularDiffuse`,
  used in place of the distribution via `adapter.adjoint_optics()`), with matching NEE densities.
  They were 20–30 % off; now forward and backward agree (`test_non_reciprocal_optics`).
- [ ] Non-reciprocal BRDFs (`alpha(theta_i)`, asymmetric tables): weights corrected by
  f(w, −d)/f(−d, w), but 0 where the optics' own f(−d, w) is 0 and the physical one is not. That's
  a bias without NEE, covered by NEE when the light can be sampled. `RoughRefractiveHomogenous`
  with `alpha(theta_i)`: not corrected (warning).
