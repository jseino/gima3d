# Third-party software and data

The GIMA-3D project license applies to the original project code. It does not
replace the licenses or attribution requirements of the components below.
Installed dependencies retain their own licenses; their source code is not
copied into this repository.

## MBDF reference implementation

The `gima3d_mbdf` comparison adapter uses the author's six-component MBDF implementation.
The original file and its MIT license are retained together:

| Item | Value |
| --- | --- |
| Upstream | <https://github.com/dkhan42/MBDF> |
| Commit | `6258ac9d68a033d055ec0efcdebc68537c12df5c` |
| Source | `src/vendor/MBDF.py` |
| License | `src/vendor/LICENSE` — MIT; Copyright (c) 2023 dkhan42 |
| Source SHA256 | `c36b0305c6ba0a8ff1d74a228eab1d6b34c1ad3d934f3d5515edbb5935f38542` |
| License SHA256 | `aa9bcce6d2624bbfc62985a8bd6cfc5ad5d7e806aedef84e3db659dc7b3c9015` |

The adapter verifies both hashes before loading the upstream module. Preserve
the original copyright and permission notice when distributing this component.
The upstream reference is Khan, D.; Heinen, S.; von Lilienfeld, O. A. *J. Chem.
Phys.* **2023**, *159*, 034106. <https://doi.org/10.1063/5.0152215>.

## HDAD author histogram bins

The `gima3d_hdad` HDAD-adapted comparison uses 186 histogram-bin files published with Faber
et al., *J. Chem. Theory Comput.* **2017**, *13*, 5255–5264.
<https://doi.org/10.1021/acs.jctc.7b00577>.

The original supporting information directs readers to the author's
**Supplementary Materials.zip** archive:
<https://drive.google.com/file/d/0Bzn36Iqm8hZscHFJcVh5aC1mZFU/view?resourcekey=0-86oyPL3e3l2ZTiRpwtPDBg>.
The archive is approximately 2.9 GB and contains additional data beyond the
small bin files used here. The original archive name and byte count, per-file
paths, and SHA256 values are recorded in
`src/vendor/hdad_faber2017/PROVENANCE.json`.

The files inspected during preparation did not specify a redistribution
license for the bins. This statement does not establish that redistribution
is prohibited. To avoid assigning an unverified license, this release supplies
the adapter and provenance record; obtain the bins from the author source for
the HDAD comparison. These files are not needed to calculate GIMA-3D itself.

### Import the bins

After installing GIMA-3D, download the author's archive and run:

```bash
python -m gima3d.third_party --archive "/path/to/Supplementary Materials.zip" --dry-run
python -m gima3d.third_party --archive "/path/to/Supplementary Materials.zip"
python -m gima3d.third_party --verify-only
```

An extracted archive or the directory directly containing the 186 bins can
also be used:

```bash
python -m gima3d.third_party --directory "/path/to/Supplementary Materials"
```

The importer checks the pinned byte counts and SHA256 values of **all 186
files before writing any of them**. It rejects unsafe archive paths, duplicate
members, symbolic links, unexpected bin files, and conflicting destination
files. Existing matching files are retained. Ordinary unrelated files in the
author archive are not extracted. `--dry-run` performs the same checks and
does not create or change the destination. `--verify-only` checks a completed
installation without consulting a source archive.

By default, the files are placed next to the bundled provenance record, at
the `vendor/hdad_faber2017` directory used by the HDAD adapter. Use an editable
installation in a user-writable checkout when preparing comparisons.
`--destination` can verify or prepare an alternative directory; the HDAD
adapter reads its packaged vendor directory, so changing the importer
destination alone does not redirect the adapter.

The adapter is explicitly called **HDAD-adapted**. Its treatment of omitted
element categories, tied neighbours, and undefined planes is documented in
the code and its exported identity metadata. Installing the author's bins
does not imply that this adapter duplicates the author's precomputed vectors.

The GIMA namespace change applies to the project adapters. The bundled MBDF
source, upstream attribution, license text and HDAD provenance hashes retain
their original content.

## QM9 and separately installed libraries

QM9 structures and properties are obtained from the original dataset source;
their citation and CC0 dataset terms are recorded in [DATA_SOURCES.md](DATA_SOURCES.md)
and remain separate from the software license. The
runtime packages, including NumPy, SciPy, RDKit, PyTorch, XGBoost, DScribe,
Numba, and their dependencies, are installed independently under their
respective licenses. The experiment environment and dependency files record
the versions relevant to this project.
