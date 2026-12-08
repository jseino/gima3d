# Changes


## 1.0.0rc3 — 2026-12-08

- Confirm and bind the original 10,000 × 2,756 study input to its preserved training receipt and full validation records.
- Add an explicit `historical-paper` input route for the current GIMA implementation; preserve original files and execution identities.
- Include a configuration for the recovered original paper input and document its verification and use.
- Record direct original-versus-workstation array comparisons, including bitwise equality of the float32 neural inputs in both orientations.
- Keep numerical definitions, feature selection, scaling values and saved study results unchanged.

## 1.0.0rc2 — unified GIMA namespace, 2026-12-07

- Renamed the active descriptor, training, comparator and parallel packages to `gima3d_fixed`, `gima3d_next` and `gima3d_*.py`, including imports, runtime tags and output names.
- Added current-release source checks and a recorded mapping to the archived prior implementation.
- Retained the fitted study's numerical feature definition in a current GIMA schema with a new policy/schema identity.
- Added native validation and export for a completed 10,000-molecule GIMA input generated in the current runtime; descriptor generation and training use the same environment.
- Changed `rebuild-input` to perform full fitting and all-molecule geometric validation in a new output directory. Restarting uses `prepare` with the same output root.
- Kept original source bytes, metadata, result records, fixtures and prior verification under `provenance/historical/`, with explicitly historical inspection/export helpers.
- Updated reaggregation to read historical records without altering them and emit GIMA display labels for 290 evaluation rows, 62 summaries, four plots and seven LaTeX tables.
- Rebuilt the small molecular fixture from official QM9 records in the current serialization and retained the archived raw-feature reference values.
- Updated the workstation package to use a separate v2 directory, a dedicated environment and native GIMA input verification before training.
- Revised English and Japanese usage, reproduction, publication and migration documentation.

Checks actually performed for this release are recorded under `verification/`. Full newly generated inputs and retraining results have their own execution records. Repository URLs, release DOIs and the final licensing decision are publication-time items described in the publication guide.

## 1.0.0rc1 — initial publication package, 2026-12-07

- Added the installable public GIMA-3D interface around the original internal implementation.
- Preserved the 33 original scientific modules byte for byte in that release.
- Included study metadata and result records, a four-molecule offline example, input inspection/export tools, table and figure regeneration, tests and environment records.
- Retained MBDF's upstream MIT notice and supplied a verified importer for separately obtained HDAD bins.

The rc1 source and verification records are now historical artifacts. The received workstation smoke record belongs to rc1 and reports 46 molecules and 4,164 successful checks; it does not establish execution of rc2 on that workstation.
