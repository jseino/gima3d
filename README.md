# GIMA-3D

**Chemically structured molecular descriptors for property prediction and interpretation.**

This repository contains the reference Python implementation and reproducibility materials for the GIMA-3D study by Junji Seino. Release **1.0.0rc3** connects the verified original paper input to the current GIMA implementation, with explicit input provenance. Active modules and interfaces use `gima3d`.

[日本語](README_JA.md) · [Original paper input](docs/PAPER_INPUT_RELEASE.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Namespace migration](docs/NAMESPACE_MIGRATION_JA.md) · [Third-party materials](docs/THIRD_PARTY_NOTICES.md)

GIMA-3D combines nine chemically defined information groups. The code fits the basis, selects columns and estimates scaling statistics from training molecules only. Prediction, leave-one-group-out retraining and structural perturbation analyses use the same saved feature map.

## Materials for the paper

- [Source repository](https://github.com/jseino/gima3d) · software version `1.0.0rc3`.
- **Recorded results.** The software archive contains the test predictions, ablation results, comparator evaluations and structural responses under [provenance/historical/reference/results](provenance/historical/reference/results/).
- **Molecular inputs.** The separate dataset, version `1.0.0`, contains the original QM9 study inputs, split assignments, 10,000 × 2,756 feature matrix, preprocessing information and validation records. See the [input guide](docs/PAPER_INPUT_RELEASE.md) for verification and use.
- **Manuscript figures.** The [figure directory](artifacts/chemrxiv/README.md) contains the schematic and the plotting script and values for Figures 2–5. For the study metrics calculated from the recorded results, use the reaggregation command below.

## Start with the offline example

Use Python 3.12 or 3.13 in a virtual environment. Run the commands from the repository root. Linux is the reference platform for the full workflow; Windows users can use WSL2.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
python -m gima3d doctor
python -m gima3d verify-source
python -m gima3d demo --schema artifacts/frozen/descriptor_schema.json --output-dir outputs/demo
python -m pytest -q
```

The example contains **four real QM9 molecules** and requires no download. It computes the 2,756-column study representation, writes raw and standardized values, and checks translation, proper rotation, atom permutation and reflection behavior. Omitting `--schema` selects the smaller 72-column smoke definition.

`verify-source` checks the current release source hashes against the current source manifest. The separate migration checks are recorded in `provenance/historical/verification_rc2/namespace_audit.json` and `provenance/historical/verification_rc2/native_smoke_rename_equivalence.json`. `python scripts/verify_release.py` checks the delivered ZIP's complete file manifest before local edits. Use an editable installation to keep the examples, schemas and historical records available to the commands. A built wheel contains the implementation; commands that use release artifacts also need the extracted source release.

## Use the verified original paper input

The companion data archive `GIMA3D_Paper_Data_v1.0.0_20261208.zip` contains the exact original 10,000 × 2,756 input, original full validation records and the independent workstation reproduction. Set the extracted input directory:

```bash
PAPER_INPUT=/absolute/path/to/gima3d_paper_data/paper_input
python -m gima3d verify-input --input-kind historical-paper --input-dir "$PAPER_INPUT"
```

This checks the original 109 input files and the matrix SHA256 bound to the reported predictions. The current GIMA code can consume these files through an explicit in-memory adapter. Original files, numerical values and original execution identities remain intact. See [the original-input guide](docs/PAPER_INPUT_RELEASE.md).

## Independently compute 10,000-molecule descriptors from QM9

```bash
python -m gima3d prepare --mode paper \
  --output-root runs/descriptor --scratch-root scratch/descriptor
```

The pipeline downloads and verifies the official QM9 archive, constructs the common molecular inputs, fits the basis, calculates all nine groups, selects columns, fits scaling statistics and validates all 10,000 molecules. Basis calibration uses 1,500 training molecules; column selection and scaling use the fixed 8,000 training molecules. A precomputed descriptor matrix is not required.

Use `--archive /path/to/dsgdb9nsd.xyz.tar.bz2` for an existing archive, or `--mode smoke` for the 46-molecule pipeline check. Repeating the same command with the same environment and output root resumes from persisted checkpoints.

Results are written to `runs/descriptor/<protocol-id>/`; `runs/descriptor/latest.json` records the exact directory. The following native verification requires exact agreement with the fixed study numerical contract. A valid independent refit can differ at floating-point precision and therefore have different matrix/schema hashes. Use the preserved original input above for reproducing the reported study. Native verification and export commands are:

```bash
GIMA_INPUT=$(python -c 'import json; print(json.load(open("runs/descriptor/latest.json"))["run_dir"])')
python -m gima3d verify-input --input-dir "$GIMA_INPUT"
python -m gima3d export-input --input-dir "$GIMA_INPUT" --output GIMA3D_Validated_Input.zip
```

The native input checks cover the current code and runtime, dataset, schema, targets, matrix, molecular input chunks and full validation summary. Per-molecule validation records are checked when their checkpoint directory is present. **Use the same environment for native descriptor generation and subsequent native training.** The actual Python version contributes to the native protocol identity. The historical-paper route instead records the original input and current execution environments separately.

## Train the property models

```bash
python -m pip install -e ".[train,analysis]"
python -m gima3d doctor --training
python scripts/runtime_smoke.py --output-dir outputs/runtime-smoke
python -m gima3d train --stage preflight \
  --input-dir "$PAPER_INPUT" --output-root runs/training \
  --local-root scratch/training --config configs/paper_original_input.json
```

The configuration explicitly selects `historical-paper`. Continue with `prediction`, `ablation`, `stress` and `report`, preserving the arguments and environment. The study prediction design has five targets, three learners and five seeds; group ablation retrains the group-based learner with each group removed. Select the appropriate CPU or CUDA PyTorch build for the machine. Detailed comparator, ViSNet and parallel commands are in [the reproduction guide](docs/REPRODUCIBILITY.md). Model weights are generated by training and remain in the output folders.

`rebuild-input` is an alternative fresh-run entry point: it now performs **full refitting and geometric validation** with the current GIMA code. Its output must be a new directory, and the actual result appears in a protocol-specific subdirectory. See the reproduction guide for the distinction from the earlier release and for resuming with `prepare`.

## Regenerate the reported tables and plots

```bash
python -m gima3d reaggregate --output-dir outputs/paper --figures
```

This reads the preserved historical study records under `provenance/historical/reference/results/`. It produces **290 individual evaluations and 62 summaries**, four quantitative plots and seven LaTeX tables. GIMA-3D metrics are recalculated from saved test predictions; the six comparator results are aggregated from recorded seed metrics; ViSNet's five single-seed metrics are loaded from hash-verified CSVs. The output reports those evidence levels.

The original records remain unchanged. This command reanalyses recorded results rather than retraining models. The editable design diagram is a separate PowerPoint asset.

## Nine information groups

| Paper terminology | Internal group key | Selected columns in the QM9 study |
|---|---|---:|
| Local geometry | `base_even` | 1,400 |
| Global shape | `global` | 45 |
| Fixed atomic polarity | `fixed_polarity` | 36 |
| Bond polarity | `bond_polarity` | 193 |
| Graph-conditioned distances | `graph3d` | 171 |
| Bond angles | `angles` | 220 |
| Polar three-body | `polar_joint3` | 260 |
| Dihedral | `torsion_even_odd` | 420 |
| Gasteiger charges | `gasteiger` | 11 |

These counts describe the fitted study schema, not universal dimensions of the nine-group design. The dihedral group contains the reflection-odd components. The reference implementation uses explicit-H, neutral, closed-shell H/C/N/O/F QM9 molecules and the fixed 8,000/1,000/1,000 split. Applying the design to another dataset requires its own input and fitting protocol.

## Python API

```python
from gima3d import load_descriptor, from_qm9_record, featurize

descriptor = load_descriptor("artifacts/frozen/descriptor_schema.json")
# record is an authentic record returned by gima3d_fixed.public_data.read_records.
molecule, assignment_audit = from_qm9_record(record)
x, diagnostics = featurize(molecule, descriptor, standardize=True)
```

Coordinates are in angstrom. Bond assignment, averaging over equivalent assignments and Gasteiger charge calculation are implemented in the GIMA modules. [The offline example](examples/demo.py) provides a complete calculation using the included molecular fixtures.

## Repository map

| Location | Contents |
|---|---|
| `src/gima3d/` | Public API, CLI, native input verification/export/rebuilding and reanalysis |
| `src/gima3d_fixed/` | Nine-group descriptors, molecular input mapping and feature selection |
| `src/gima3d_next/` | Models, training, group ablation and structural response |
| `src/gima3d_*.py` | Comparator, ViSNet and parallel workflows |
| `configs/` | Study settings and recorded environments |
| `artifacts/frozen/` | Current GIMA-format study descriptor schema |
| `provenance/historical/` | Original source archive, metadata, result records, fixtures and earlier verification |
| `examples/`, `tests/` | Offline examples and regression checks |
| `verification/` | Checks actually performed for this release |

The active implementation uses GIMA names. Historical files retain their original bytes and names to preserve their provenance. The naming migration changes software identities; numerical definitions and historical results are tracked separately. Keep older running jobs and their outputs in their original directories.

## Data, third-party materials and citation

QM9 is from Ramakrishnan et al., *Scientific Data* **1**, 140022 (2014), DOI [10.1038/sdata.2014.22](https://doi.org/10.1038/sdata.2014.22). See [data provenance](docs/DATA_SOURCES.md) for the exact archive and CC0 dataset terms.

The original project code is distributed under the [MIT license](LICENSE). The bundled MBDF code retains its upstream MIT notice. HDAD's 186 author-provided histogram-bin files are obtained separately and checked by the import utility described in [the third-party notice](docs/THIRD_PARTY_NOTICES.md). They are not needed for GIMA-3D itself. Installed libraries retain their own licenses.

See [CITATION.cff](CITATION.cff) for software citation metadata. Please cite the specific software and data versions used in your work, the GIMA-3D paper and the original QM9 data sources.
