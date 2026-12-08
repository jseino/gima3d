# Data sources and terms

## QM9

Ramakrishnan, R.; Dral, P. O.; Rupp, M.; von Lilienfeld, O. A.
*Quantum Chemistry Structures and Properties of 134 kilo Molecules*.
**Scientific Data** 2014, *1*, 140022.
<https://doi.org/10.1038/sdata.2014.22>.

The molecular archive used by this code is the Figshare record
**Data for 133885 GDB-9 molecules**, article 1057646, version 2, file 3195389:
<https://api.figshare.com/v2/articles/1057646>.
Its dataset DOI is <https://doi.org/10.6084/m9.figshare.978904_D12>;
the collection is <https://doi.org/10.6084/m9.figshare.c.978904.v5>.

The official dataset metadata identifies **CC0 1.0**:
<https://creativecommons.org/publicdomain/zero/1.0/>.
This is the dataset's designation, independently of the article's publication
license. The original coordinates and property values in the fixtures and saved
targets retain the attribution above. Molecular graph assignment, serialized
structure ensembles, feature values and split selection are study processing.

| Archive identity | Value |
|---|---|
| Filename | `dsgdb9nsd.xyz.tar.bz2` |
| Official download | <https://ndownloader.figshare.com/files/3195389> |
| Bytes | 86,144,227 |
| SHA256 checked by the implementation | `3a63848ac80691bdb8d41834b575afad345b9300d7a2db0c38adb7f6eaa8360c` |

The official exclusion list and atomic reference energies are also data records
in that collection, with CC0 stated on the record pages:

- <https://doi.org/10.6084/m9.figshare.978904_D10>
- <https://doi.org/10.6084/m9.figshare.978904_D9>

Metadata checked 2026-12-07. The file identity is fixed by hash, so a future
hosting-page change does not silently select another archive.

## Study results

`provenance/historical/reference/results/` contains the authors' preserved
numerical records from the GIMA-3D study. They retain their original execution
identities. The current analysis entry point scores the saved prediction arrays
and reaggregates comparator records with GIMA display labels. Reuse should cite
the GIMA-3D paper and software release, as well as QM9. These numerical artifacts
are provided for verification and reuse alongside the code; underlying QM9
facts retain CC0.

The active four-molecule fixture is rebuilt from the official raw records in
the current GIMA serialization. Its source record identifies the raw archive
and the historical fixture used for numerical comparison. The historical
fixture remains under `provenance/historical/fixtures/`. New `prepare` runs
record their actual source, runtime, inputs and validation results. Their
identity is distinct from that of the preserved study executions.

## Third-party descriptor resources

The MBDF source and HDAD histogram bins have separate provenance. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The project MIT license does not
replace their original copyright or data terms.
