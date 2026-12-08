# Using the preserved original paper input

Release 1.0.0rc3 adds an explicit `historical-paper` input route for the 10,000-molecule study input recovered and verified on 2026-12-08. The numerical descriptor definition and recorded study results are unchanged.

## Data package and verification

Extract `GIMA3D_Paper_Data_v1.0.0_20261208.zip`. Its top-level directory is `gima3d_paper_data/`. The exact original study input is under `paper_input/`; `paper_validation/` contains the original detailed validation records; `workstation_reproduction/` records the independent workstation calculation. These executions retain separate protocol and matrix identities.

From the extracted code repository, set the actual path and verify the original input:

```bash
PAPER_INPUT=/absolute/path/to/gima3d_paper_data/paper_input
python -m gima3d verify-input --input-kind historical-paper --input-dir "$PAPER_INPUT"
```

Verification checks the original 109 scientific files, including the 10,000 × 2,756 float64 matrix, seven metadata files, the molecular-input manifest and 100 molecular-input chunks. The expected matrix SHA256 is:

```text
c5fb73c60c9cb08b3a07a42f0b764779110fb805c04bbe198bc673cf3a4ab63d
```

The original training receipt binds this matrix, descriptor schema, protocol, targets, split and molecular input order to the preserved study outputs. The publication data manifest separately binds the original detailed validation records. `verification/original_input_audit.json` and the direct comparison report document the packaging checks.

## Train with the current GIMA implementation

Use the fixed numerical dependencies specified by the project and install the training extras. Python 3.12 and 3.13 are supported; the actual current environment is recorded separately from the original descriptor-generation environment.

```bash
python -m pip install -e ".[train,analysis]"
python -m gima3d doctor --training
python -m gima3d train --stage preflight \
  --input-dir "$PAPER_INPUT" --output-root runs/paper-training \
  --local-root scratch/paper-training --config configs/paper_original_input.json
```

The supplied configuration is the study configuration with the explicit field `"input_kind": "historical-paper"`. It preserves the targets, seeds, model parameters and structural-response settings. Continue with stages `prediction`, `ablation`, `stress` and `report`, retaining the same paths and configuration. These subsequent stages perform new computation; they are separate from checking the preserved input and reaggregating saved results.

The `train` and `compare` CLI commands also accept `--input-kind historical-paper` to override this field in another configuration. A failed native verification does not silently switch input types. Without an explicit historical-paper setting, the native input contract remains in effect.

For comparator and ViSNet module commands, use `--config configs/paper_original_input.json` as well. The common input reader carries this explicit source contract through baseline construction, structural response and comparison identities. Dependencies and third-party resources for those methods are described in `REPRODUCIBILITY.md` and `THIRD_PARTY_NOTICES.md`.

## How the adapter preserves provenance

The original files are read-only. The adapter verifies their original hashes before reading them. It constructs current `gima3d_fixed` objects in memory from the stored graph labels, binary molecular graph, all assignment candidates and double-precision coordinates. It changes software namespace identities for those in-memory objects and checks their correspondence with the original identities. The descriptor's columns, basis, means and scales are preserved.

No descriptor fitting, bond reassignment, matrix reconstruction or new full geometric-validation run is performed by this adapter. New training receipts record the original source identities and file hashes, the current GIMA source hashes and runtime, and the source-to-runtime schema correspondence. Original validation records continue to identify the execution that produced them.

The active calculation and model code uses GIMA modules. The original source archive and original identifiers remain in `provenance/historical/` to preserve the evidence chain.

## Independent descriptor recalculation

`prepare --mode paper` remains available to fit and validate all descriptors from official QM9 in the current environment. Its run directory is separate from the preserved paper input. Different floating-point evaluations may produce different basis, scaling and matrix hashes even when all validation checks pass.

The native `verify-input` route is a strict check of the current namespace/runtime and the fixed study numerical contract. A completed independent refit can therefore have a different matrix or schema hash. The preserved `historical-paper` route is the verified input route for reproducing the reported study. Do not substitute an independently refitted matrix for the preserved matrix while retaining the original training receipt.

## Measured original-versus-workstation agreement

The original paper matrix and the independent workstation matrix were directly compared over all 27,560,000 values. The largest raw absolute difference was 1.4210854715202004 × 10⁻¹⁴. With each run's corresponding means and scales, the largest standardized float64 difference was 2.4513724383723456 × 10⁻¹³. Raw differences occurred in all nine groups, so the comparison does not identify a unique numerical cause.

For the neural pipeline, standardization and the affine reflection transform were applied in float64 before separately converting each orientation to float32, as in the training code. The original and workstation inputs were bitwise identical for both orientations, including the saved order of all 8,000 training, 1,000 validation and 1,000 test molecules: 55,120,000 float32 values compared in total.

This establishes equivalence of the measured neural inputs. Models were not retrained during this comparison, and the float32 conclusion is not a claim of bitwise float64 equality or a new evaluation of every learner.

## Saved-result reanalysis

```bash
python -m gima3d reaggregate --output-dir outputs/paper-reanalysis --figures
```

The saved study records are included in the code release. This command recalculates GIMA metrics from saved predictions, aggregates recorded comparator metrics and loads the hash-verified ViSNet metrics. The reported evidence level remains explicit in the output. It does not require a new model-training run.
