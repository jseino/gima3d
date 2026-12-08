# Offline example

Install the repository as described in the main README, then run:

```bash
python examples/demo.py --output-dir outputs/demo
```

The example uses four real QM9 molecules: GDB 4, 271, 4671 and 8404. They include a linear molecule, a molecule with two equivalent chemical-label assignments, an aromatic molecule and a chiral coordinate arrangement. The inputs retain the original double-precision coordinates and the complete equivalent-assignment ensembles.

The default is the 72-column smoke schema. Its numerical basis and selected columns were fitted using 16 molecules from the fixed training split in the earlier smoke calculation and are retained in the current GIMA schema format. The four example molecules are inputs to the saved feature map; the demonstration does not fit a new schema.

The example checks translations, proper rotations, atom permutations, reflection parity and agreement with archived raw-feature values. It writes descriptor and verification files; property-model training is a separate workflow.

To use the 2,756-column study schema:

```bash
python examples/demo.py \
  --schema artifacts/frozen/descriptor_schema.json \
  --output-dir outputs/demo_paper
```

Raw values, standardized values, column definitions and validation results are written to CSV and JSON. Standardization uses the mean and scale saved in the selected schema. Raw channels outside the saved column set are reported in the validation output.

## Fixture provenance

The active `fixtures/qm9_small.json` was rebuilt from the official QM9 raw records in the current GIMA molecular format. Its source metadata identify the original archive and its SHA-256. Coordinates, chemical labels and expected raw values are checked against the earlier fixture stored at `provenance/historical/fixtures/qm9_small.json`.

Expected raw-feature values are retained from the archived calculation. The active smoke schema preserves its numerical definition and records the current GIMA policy version and schema hash. Original fixture bytes remain in the historical directory for comparison.

Molecular data source: Ramakrishnan, R.; Dral, P. O.; Rupp, M.; von Lilienfeld, O. A. *Quantum Chemistry Structures and Properties of 134 kilo Molecules*. **Scientific Data** 2014, *1*, 140022. [Article DOI](https://doi.org/10.1038/sdata.2014.22); [QM9 molecular archive](https://doi.org/10.6084/m9.figshare.978904_D12). See [the data-source record](../docs/DATA_SOURCES.md) for the dataset's CC0 designation and precise archive identity.

The public API also accepts QM9 records through the validated input-mapping procedure. See `gima3d.from_qm9_record` and the main README.
