# Optical constants data: sources and terms

Tracer's code is GPL v3.0 or later (see `LICENSE`). The material data in
`ray_trace_utils/` comes from third parties and is **not** covered by that
license. Its origin and terms are listed below. When you publish results,
cite the original measurements.

## `Sopra_Data/` (268 files)

- **Source:** the SOPRA N&K optical constants database from Sopra S.A.
  (France, ellipsometry equipment maker, later acquired by Semilab). It
  holds measurements and compilations dated 1989 to 1998. The files were
  reformatted to CSV with columns `wavelength (nm), n, k`.
- **Terms:** Sopra distributed the database free of charge, and it is
  redistributed by other open projects (for example Solcore, FreeSnell
  and ulfgri/nk). No explicit license or redistribution statement from
  Sopra or Semilab could be found: the original download pages
  (sopra-sa.com, sspectra.com) are no longer online. The data is included
  here as freely distributed reference data. The rights holders may ask
  for it to be removed.
- **Index:** `Sopra_Data/README.TXT` lists each file's material, formula,
  wavelength range and description. Some entries are compilations from
  published handbooks: `AL2O3P`, for example, is marked as Palik data.
- **Quality:** the original provenance of each file is not documented, and
  the index flags inconsistencies in a few entries (marked `*`). Check
  against primary sources before relying on a value.

## `other_material_data/`

These files come from the refractiveindex.info database, which is in the
public domain (CC0 1.0 Universal, M. N. Polyanskiy). Its `permission.txt`
states: "You can copy, modify and distribute refractiveindex.info
database, even for commercial purposes, all without asking permission."

- **Database citation:** M. N. Polyanskiy, "Refractiveindex.info database
  of optical constants", *Sci. Data* 11, 94 (2024),
  doi:10.1038/s41597-023-02898-2.

Original measurements:

- `Ta.csv`, `W.csv`: combined from two sources.
  - Below 2.48 um: W. S. M. Werner, K. Glantschnig, C. Ambrosch-Draxl,
    *J. Phys. Chem. Ref. Data* 38, 1013-1092 (2009).
  - Above 2.48 um: M. A. Ordal, R. J. Bell, R. W. Alexander,
    L. A. Newquist, M. R. Querry, *Appl. Opt.* 27, 1203-1209 (1988).
- `Al2O3_Querry-o.csv`: M. R. Querry, *Optical constants*, Contractor
  Report CRDC-CR-85034 (1985), ordinary ray.

## Coefficients in `optical_constants.py` and `electromagnetics.py`

These are published model coefficients, taken from refractiveindex.info
(CC0):

- `SiO2` Sellmeier: I. H. Malitson, *J. Opt. Soc. Am.* 55, 1205-1208
  (1965).
- `Cu`, `Al`, `Ti` Lorentz-Drude: A. D. Rakic, A. B. Djurisic,
  J. M. Elazar, M. L. Majewski, *Appl. Opt.* 37, 5271-5283 (1998).

## Downloaded on demand

`ray_trace_utils/refractiveindex_info.py` downloads pages from the
refractiveindex.info database (CC0) at run time and caches them locally.
No data from it is distributed with Tracer. Each material's references
are kept in its `references` attribute.

## Not distributed

`Rh` reads a local file that is not part of Tracer, so it works only on
the machine where that file exists.
