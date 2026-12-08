# Release-preparation verification

The checks in this folder describe the preparation of version 1.0.0-rc1 on
2026-12-07. They are separate from the original experiment records under
`artifacts/reference/results/`.

| Check | Observed result |
|---|---|
| Regression tests | 53 passed |
| Original algorithm source hashes | All 33 modules unchanged |
| Offline example | Four real QM9 molecules; 2,756 paper columns; finite features and symmetry checks passed |
| Numerical reaggregation | 290 evaluations; 62 summaries; three CSVs and seven numerical LaTeX tables match the archived outputs |
| Quantitative figures | Four PDFs corresponding to main Figures 2–5 generated |
| Full-width CPU learner smoke check | XGBoost, flat residual MLP and block residual MLP passed on 16 synthetic rows |
| Optional comparator packages | Installed; SOAP, MBTR, MBDF and both RDKit representations returned finite vectors for a real example molecule |
| ViSNet | Import and fixed configuration checks passed |
| HDAD import utility | Unit tests and import/verification of the 186 original bins passed; imported bins kept outside the release |
| Packaging | Editable installation and separate wheel installation/import passed; original config and third-party resources included |

The preparation runtime is recorded in `environment_check.json` and
`optional_dependencies_check.json`. The historical experimental environment is
recorded separately in `configs/observed_environments.json`.

The complete 10,000-molecule frozen-input reconstruction, full model retraining,
GPU execution, and GitHub-hosted CI were not rerun in this preparation session.
No new property-prediction result is inferred from the synthetic learner check.
Frozen-input verification/export was exercised with small fixtures using the
archived validator; the original full input folder is required to export the
paper's exact training-input asset.

To check delivered file bytes, run `python scripts/verify_release.py`. After
intentional release edits, regenerate the manifest and ZIP with
`python scripts/build_release.py --output ../gima3d-next-release.zip`.
