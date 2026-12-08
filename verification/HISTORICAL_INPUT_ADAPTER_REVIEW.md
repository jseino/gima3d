# Original paper input adapter: implementation and verification

Date: 2026-12-08 (Japan time)

## Outcome

The current GIMA implementation can load the verified, immutable original paper input through an explicit `input_kind: historical-paper` setting. The 109 original files are not relabelled or rewritten. Their original protocol, schema identity, matrix identity, molecular identities and validation record remain the input provenance. Current GIMA classes perform the subsequent mathematics, with separate current code and runtime identities.

The existing native verifier remains unchanged. There is no implicit fallback from failed native verification to historical input acceptance.

## Prior rc2 behavior

- `gima3d.historical.verify_historical_input` checks the 109 original files with the hash-verified original validator and returns `historical_only: True`.
- `export_historical_input` preserves those original file bytes in a new archive. It does not make a native input.
- `migrate_descriptor_schema` adapts a copied descriptor schema in memory. It does not migrate a full protocol, molecular checkpoint, validation record or input directory.
- `gima3d_next.core.load_context` previously required the current native protocol before loading an input. Consequently, the original input was rejected even when its matrix matched the paper exactly.
- `reaggregate` independently re-scores preserved predictions and aggregates recorded comparator metrics. It does not need the full original matrix and does not retrain models.

## Implementation

`gima3d.paper_input` centralizes the explicit source contract, complete original-file verification, runtime descriptor adaptation, molecular object adaptation and provenance receipt.

`gima3d_next.core.load_context` uses the selected source contract. It keeps the original metadata in the context and builds a current descriptor object separately. The raw matrix is still checked against the exact original paper hash and copied to a verified local cache. Standardization, target conversion, mirror transformation and model training mathematics are unchanged.

Historical molecular objects are reconstructed from the saved RDKit binary, chemical labels, assignment candidates and float64 coordinates. Each candidate's labels and coordinates are checked; its original identity is reconstructed and verified. Current namespace identities are calculated only for derived runtime objects. Bond assignment is not rerun. The derived payload records the original source hashes and audit alongside its runtime identifiers.

The explicit input kind is propagated through stress, baseline/comparator inputs and ViSNet geometry loading. Comparator identity checks select the original contract instead of substituting current descriptor-run provenance.

New training identities contain the original `source_results`, actual training software and current code hashes, including the input adapter. The input receipt contains all 109 source-file hashes, source/runtime schema identities, the current numerical runtime and current code hashes. Its flags explicitly record that no descriptor refit, matrix recalculation or full geometric revalidation occurred during input loading.

External stress cache selection also compares input kind and adapter provenance. Separate-worker comparisons retain the existing supported Python 3.12/3.13 policy by normalizing only the Python version in a deep copy of the receipt. Original receipts, same-worker resume identities, current source hashes, numerical library versions and original file hashes retain exact comparison.

### Changed implementation files

- `src/gima3d/paper_input.py` (new)
- `src/gima3d_next/core.py`
- `src/gima3d_next/stress.py`
- `src/gima3d_next/baseline.py`
- `src/gima3d_visnet.py`
- `src/gima3d_external_run.py`
- `src/gima3d_external_stress.py`
- `src/gima3d_parallel.py`
- `tests/test_historical_paper_input.py` (new)
- `tests/test_training_namespace.py`

CLI, configuration, version and documentation changes are managed separately by the release coordinator.

## Verification actually performed

The related test subset completed with **33 passed**. This includes unchanged native verification tests, source-identity tests, preservation of the independent current-format QM9 fixtures, corruption rejection, binary-versus-label rejection, explicit original-input dispatch, refusal of another adapter's stress cache and the existing cross-worker Python compatibility policy.

The full original input was loaded using the current GIMA code and pinned numerical dependencies. The result is recorded in `adapter_context_test/historical_adapter_context_verification.json`:

- All 109 original input files passed verification before and after loading; their file hashes were unchanged.
- The matrix was exactly the paper matrix `c5fb73c60c9cb08b3a07a42f0b764779110fb805c04bbe198bc673cf3a4ab63d`, with shape 10,000 × 2,756.
- All 27,560,000 standardized float64 values matched direct standardization of the saved matrix using its saved scaler.
- The five target means and scales matched the preserved original training receipt exactly.
- All 10,000 molecular payloads were read and adapted for the U0 atomic-reference correction; an additional 16 runtime molecules were checked through the baseline input reader.
- The original schema remained in the context; the current runtime descriptor had the expected distinct GIMA schema identity.
- Six model-mathematics functions remained AST-identical to the archived original source, which was read as text only.
- The native verifier continued to reject the historical input.
- The check took 58.315 seconds. It did not train models, recalculate the descriptor matrix or rerun the original 900,051 geometric checks.

The full default test suite, public CLI preflight and reaggregation are subsequent release-coordinator checks; their own results should be cited when completed.

## Publication preparation implications

The recommended exact-paper reproduction route is the archived original 109-file input plus the explicit historical-paper adapter. New original-input verification/export receipts and data-file manifests should accompany the data archive. Large matrices and numerical records can remain in the separately versioned data artifact, with the software release documenting their exact location and hashes.

Current README and reproduction instructions should identify this now-complete original-input route. The native route still requires its exact native protocol and fixed paper numerical identities. Completion of an independent refit alone does not establish satisfaction of that strict gate, particularly when floating-point differences change a schema or matrix hash.

Release identifiers, source manifest, full distribution manifest and current verification reports should be regenerated for the new code. Prior rc2 reports must remain identifiable as prior verification. Original results and metadata must retain their original names, bytes and hashes. Repository URLs and version-specific software/data DOIs should be recorded only after their actual issuance.
