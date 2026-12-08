# Reproducing the GIMA-3D study

This guide distinguishes three tasks: calculating descriptors for new molecules, regenerating the published tables from saved evaluation records, and rerunning the study on its fixed QM9 input. The Python API and the examples in the main README cover the first task. The commands below cover the study itself.

## Source and experiment identity

Release `1.0.0rc3` uses `gima3d`, `gima3d_fixed`, `gima3d_next`, and `gima3d_*.py` throughout the active implementation. Module names, imports, runtime tags and output names follow the GIMA namespace. `python -m gima3d verify-source` checks current source hashes against the current source manifest. Migration checks and numerical comparisons are recorded separately in `provenance/historical/verification_rc2/namespace_audit.json` and `provenance/historical/verification_rc2/native_smoke_rename_equivalence.json`. Historical source bytes, metadata and evaluation records remain under `provenance/historical/`; they retain the identities of the executions that produced them. See [the migration note](NAMESPACE_MIGRATION_JA.md) for the correspondence.

The fixed study contains 10,000 QM9 molecules selected after applying the official structure-consistency exclusion list. The split contains 8,000 training, 1,000 validation, and 1,000 test molecules. Basis calibration uses the first 1,500 training IDs. Column selection and feature scaling use the training set. The fitted study mapping contains 2,756 columns in nine groups; this is the size of this fitted mapping, rather than a universal input dimension of the method.

| Experiment | Targets | Learners and seeds | Fits |
|---|---|---|---:|
| GIMA-3D prediction | `mu`, `alpha`, `gap`, `U0`, `Cv` | XGBoost, flat residual MLP, and block residual MLP; 11, 22, 33, 42, 55 | 75 |
| Group ablation | The same five targets | Block residual MLP, each of nine groups removed and the model retrained; the same five seeds | 225 |
| Each fixed-length comparator | The same five targets | All three learners for `mu`; block residual MLP for the remaining four targets; the same five seeds | 35 |
| Six fixed-length comparators together | SOAP, MBTR, HDAD-adapted, MBDF, and two RDKit combinations | The preceding design for each representation | 210 |
| ViSNet reference | The same five targets | One independently trained model per target, seed 42 | 5 |

The primary reported statistics are the mean and sample standard deviation of the individual-seed test metrics. Ensemble scores have a separate interpretation. Group-ablation differences are paired by target and seed. ViSNet is a single-seed reference.

## Recorded software environments

The table describes the original study executions, recorded in the supplementary data at `results/validation/protocol.json`, `results/paper5/run_identity.json`, and `results/visnet/visnet_completed.json`. These historical Python patch versions are provenance, rather than a requirement to install Python 3.13.18 for the current release.

| Component | Descriptor-generation record | GIMA-3D training record |
|---|---|---|
| Python | 3.13.18 | 3.13.16 |
| NumPy | 2.3.5 | 2.3.5 |
| NetworkX | 3.7 | 3.7 |
| RDKit | 2026.09.2 | 2026.09.2 |
| PyTorch | — | 2.9.1+cu126 |
| scikit-learn | — | 1.8.0 |
| XGBoost | — | 2.1.4 |
| CUDA runtime | — | 12.6 |
| GPU | — | Tesla T4 |

The ViSNet record adds PyTorch Geometric 2.8.1. SOAP/MBTR adapters require DScribe 2.1.2 and ASE 3.25.0. The comparator notebook environment also pins Numba 0.68.1, llvmlite 0.50.0, SciPy 1.18.1, sparse 0.19.3, joblib 1.6.0, and Matplotlib 3.10.8. These comparator pins describe the supplied setup; the six individual comparator `run_identity.json` files are additional original-run records to retain when exporting the full experiment.

Install Python 3.12 or 3.13 and the pinned dependencies using the main README. Native descriptor generation and subsequent training must use the same environment: the actual Python patch version, numerical dependency versions and current source hashes contribute to the protocol identity. Install additional training/comparator dependencies into that same environment while preserving the core pins. A full rerun records its own environment. Fixed seeds identify the experiment, while hardware and library builds can affect training numerics.

## Preserved input for study training

The companion data release contains the exact original study input in `gima3d_paper_data/paper_input/`. Release 1.0.0rc3 verifies its original 109 files and uses an explicit in-memory adapter to read it with current GIMA classes. Original numerical values, files and execution identities are preserved. See [the detailed original-input guide](PAPER_INPUT_RELEASE.md).

```bash
PAPER_INPUT=/absolute/path/to/gima3d_paper_data/paper_input
python -m gima3d verify-input --input-kind historical-paper --input-dir "$PAPER_INPUT"
```

The input comprises seven metadata files, the 10,000 × 2,756 raw float64 matrix, the molecular-input manifest and 100 input chunks. The matrix SHA256 is `c5fb73c60c9cb08b3a07a42f0b764779110fb805c04bbe198bc673cf3a4ab63d`. The original training receipt binds the dataset, targets, descriptor schema, matrix and molecular ordering to the saved reported results. Detailed original validation records are retained separately in the data package.

All training and comparator examples below use `configs/paper_original_input.json`, which preserves the study settings and explicitly selects `historical-paper`. The standard `configs/paper.json` continues to select the default native route. No failed native verification silently falls back to original data.

The original input can be exported without numerical conversion:

```bash
python -m gima3d export-input --input-kind historical-paper \
  --input-dir "$PAPER_INPUT" --output GIMA3D_Original_Study_Input.zip
```

Current native inputs can also be generated and validated. Their protocol includes the current GIMA source and runtime. Native verification requires the fixed study schema and matrix hashes; an independently refitted calculation can have tiny floating-point differences and different hashes despite completing its full geometric validation. Use the preserved original input for the reported study; keep each independent calculation's own identity and evidence.

### Fresh full reconstruction

`rebuild-input` runs the full paper pipeline, including basis refitting, column selection, scaling and all-molecule geometric validation:

```bash
python -m gima3d rebuild-input \
  --archive data/dsgdb9nsd.xyz.tar.bz2 \
  --output-dir runs/rebuilt-input --scratch-root scratch/rebuild
```

`--output-dir` must identify a new directory. The actual result is created at `runs/rebuilt-input/<protocol-id>/`; the command then runs the native input verifier. This entry point performs a new calculation with the current runtime. It does not promote a historical validation record to a current one.

To resume an interrupted reconstruction, preserve the environment and use the same output root with `prepare`:

```bash
python -m gima3d prepare --mode paper \
  --archive data/dsgdb9nsd.xyz.tar.bz2 \
  --output-root runs/rebuilt-input --scratch-root scratch/rebuild
```

Use `runs/rebuilt-input/latest.json` to locate the completed input in this case. A full 10,000-molecule result is established by the completion and verification records from that actual run; the release's smaller packaging checks have their own scope.

## Descriptor generation from the public QM9 archive

The source archive is `dsgdb9nsd.xyz.tar.bz2`, distributed by the QM9 authors at <https://ndownloader.figshare.com/files/3195389>. Its expected size is 86,144,227 bytes and its SHA-256 is:

```text
3a63848ac80691bdb8d41834b575afad345b9300d7a2db0c38adb7f6eaa8360c
```

For the shorter 46-molecule protocol check:

```bash
python -m gima3d prepare --mode smoke \
  --archive data/dsgdb9nsd.xyz.tar.bz2 \
  --output-root runs/descriptor --scratch-root scratch/descriptor
```

For the full 10,000-molecule descriptor protocol:

```bash
python -m gima3d prepare --mode paper \
  --archive data/dsgdb9nsd.xyz.tar.bz2 \
  --output-root runs/descriptor --scratch-root scratch/descriptor
```

Omit `--archive` to let the input code download and verify the official archive. The command reports a protocol-specific result directory. A smoke-mode descriptor has a different fitted feature set and is used for checking the pipeline. The paper-training commands require the complete validated paper input.

## GIMA-3D prediction, ablation, and structural response

Run the commands from the repository root. Use the verified native input directory identified above; quote paths when passing them to the commands.

```bash
INPUT_DIR="$PAPER_INPUT"
python -m gima3d train --stage preflight \
  --input-dir "$INPUT_DIR" --output-root runs/gima3d \
  --local-root scratch/gima3d --config configs/paper_original_input.json
```

Continue sequentially with the same input, output roots, environment, and configuration:

```bash
for stage in prediction ablation stress report; do
  python -m gima3d train --stage "$stage" \
    --input-dir "$INPUT_DIR" --output-root runs/gima3d \
    --local-root scratch/gima3d --config configs/paper_original_input.json || exit 1
done
```

`prediction` trains the 75 full-feature models. `ablation` retrains the 225 group-removal models. `stress` evaluates structural response with the same fitted mapping used for prediction. `report` aggregates the available run artifacts. The study default disables prediction-response analysis on perturbed structures. Perturbed structures are used for representation response; the original equilibrium-property values are not treated as reference labels for the perturbed geometries.

The exact learner and stress settings are in `configs/paper_original_input.json`. XGBoost selects its stopping iteration using validation MAE of the reflection-averaged predictions. The neural models use validation normalized MSE for early stopping and the saved best weights. The representation retains odd and even components; scalar-property inference averages the predictions for the original and affine-reflected standardized feature vectors. The affine offset is required because feature means are generally nonzero.

`gap` is converted from Hartree to meV. `U0` is converted to meV after subtracting the fixed atomic-reference energies specified in `gima3d_next/core.py`. The other output units are D for `mu`, bohr³ for `alpha`, and cal mol⁻¹ K⁻¹ for `Cv`. These transformations and target scaling are recorded in each input receipt.

Completed individual fits can be reused after identity checks. Neural training stores periodic resumable checkpoints; an interrupted XGBoost fit starts again for that seed. Preserve the original output root and configuration to resume a run.

## Fixed-length comparator experiments

Install the comparator dependencies together with the training and analysis dependencies in the selected environment:

```bash
python -m pip install -e ".[train,analysis,comparators]"
python -m gima3d doctor --training --comparison
```

Each method uses the same verified input and `configs/paper_original_input.json`. The recognized internal method keys are `SOAP`, `MBTR`, `HDAD`, `MBDF`, `RDKit-All`, and `RDKit-FP+2D`. Their descriptions in the manuscript are distinct from these command-line keys. `HDAD` denotes the documented adapted implementation; `MBDF` denotes the author-code six-functional representation. `RDKit-All` denotes the specified stable FP + 2D + 3D subset.

For example, run SOAP through all four stages:

```bash
for stage in preflight features train verify; do
  python -m gima3d_external_run --stage "$stage" --method SOAP \
    --input-dir "$INPUT_DIR" --output-root runs/comparators \
    --local-root scratch/comparators --config configs/paper_original_input.json || exit 1
done
```

Repeat with the other method keys. Each representation performs 35 fits, with three learner families for `mu` and the block learner for the other four targets. The MBDF adapter checks the bundled upstream code and MIT license hashes. HDAD additionally needs the 186 original bin files from the author supplementary archive. Follow `THIRD_PARTY_NOTICES.md` for obtaining and verifying these resources; the GIMA-3D code license does not relicense author-supplied data.

For comparative structural-response analysis, `gima3d_external_stress` provides `--stage preflight`, `run`, and `verify`, with `--input-dir`, `--external-root`, `--parallel-root`, `--local-root`, and `--config`. Despite its historical name, `--parallel-root` accepts a completed sequential run directory, its `stress` directory, or the original parallel output root. Supply the actual hash-specific run directory when using the sequential route, rather than the parent `runs/gima3d` directory. Keep the full `stress/feature_cache` and cohort records produced by the GIMA response run.

```bash
GIMA_RUN="runs/gima3d/actual_run_hash_directory"
for stage in preflight run verify; do
  python -m gima3d_external_stress --stage "$stage" \
    --input-dir "$INPUT_DIR" --external-root runs/comparators \
    --parallel-root "$GIMA_RUN" --local-root scratch/comparative_response \
    --config configs/paper_original_input.json || exit 1
done
```

## Parallel workflow and ViSNet

For the parallel workflow, run each role in a separate process with a common `--parallel-root` and distinct `--local-root` locations:

```bash
python -m gima3d_parallel --role train_A \
  --input-dir "$INPUT_DIR" --parallel-root runs/parallel \
  --local-root scratch/train_a --config configs/paper_original_input.json
```

The roles are `train_A` (mu, gap, Cv), `train_B` (alpha, U0), and `stress`. Each training role includes prediction and group ablation for its assigned targets. Run `--role merge` after all three roles complete; it validates their artifacts before combining them. Recovery tokens concern interrupted local output locks; use them only after confirming that the original worker has stopped.

Install the ViSNet dependencies in the environment with the selected PyTorch CPU or CUDA build:

```bash
python -m pip install -e ".[visnet,analysis]"
python -m gima3d doctor --training
```

The ViSNet command receives the paper configuration. The distinct ViSNet architecture and training settings are fixed in `gima3d_visnet.DEFAULT_CONFIG` and are recorded in the supplementary completion metadata:

```bash
python -m gima3d_visnet_run --stage preflight \
  --input-dir "$INPUT_DIR" --parallel-root runs/parallel \
  --local-root scratch/visnet --config configs/paper_original_input.json
python -m gima3d_visnet_run --stage train \
  --input-dir "$INPUT_DIR" --parallel-root runs/parallel \
  --local-root scratch/visnet --config configs/paper_original_input.json
```

ViSNet uses atomic numbers and the saved QM9 coordinates. The supplied implementation precomputes the radius graph and otherwise uses the PyG model. The run records the reference model's own configuration and source hashes.

## Recomputing published tables from saved records

This code release contains the needed evaluation records under `provenance/historical/reference/results/`. Reaggregate them from the repository root:

```bash
python -m gima3d reaggregate --output-dir runs/reanalysis
```

To regenerate Figures 2–5 and the original LaTeX table exports as well:

```bash
python -m gima3d reaggregate --output-dir runs/reanalysis --figures
```

Use `--repository-root /path/to/gima3d` when running an installed package from another location. The plotting route reads the preserved analysis scripts and records, retains the original numerical content, and uses GIMA-3D display labels. Figure 1 is maintained as an editable PowerPoint drawing. Figure output names are `group_response.pdf` (Figure 2), `cumulative_response.pdf` (Figure 3), `property_mae.pdf` (Figure 4), and `ablation.pdf` (Figure 5). The historical table-export filenames are retained; the manuscript and separate SI control their final numbering.

The historical scripts are stored under `provenance/historical/analysis/`. Use the current entry point to resolve their original relative paths in an isolated temporary layout. It reads historical sources and records without modifying them and writes only to the requested output directory.

Metric reaggregation needs NumPy and pandas; figure generation additionally uses Matplotlib. The command writes per-seed metrics, a summary table, a model-size table and verification JSON. With `--figures`, it also writes four quantitative plots and seven LaTeX tables. The evidence levels are identified in the `provenance` column:

| Evidence | What is regenerated |
|---|---|
| GIMA-3D saved test predictions | MAE, RMSE, and R² calculated from the original-unit predictions for each seed |
| Six comparator completion records | Aggregation of the recorded per-seed metrics |
| ViSNet metric CSVs | Recorded single-seed metrics with file hashes checked against the completion record |

The available table reproducer covers 290 individual prediction-evaluation rows and 62 summary rows. Group-ablation records separately contain 225 individual-model predictions. Keep the original comparator per-molecule predictions and full execution identities when exporting the complete experiment so that their metrics can also be recalculated from predictions.

## Release records

Archive the repository version and supplementary-data version together. Retain the frozen-input manifest, run configurations, software versions, split IDs, feature schema, prediction records, source hashes, and verification reports. A publication release should point to the exact code tag and data archive used by the paper. Test execution reported in this release and the historical study execution are separate records; the release audit states which checks were actually run during packaging.
