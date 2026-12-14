# GIMA-3D manuscript figures

[Figure 1](Figure1.pdf) is the schematic of the nine feature groups in Table 3. The script in this directory reproduces the manuscript layout of Figures 2–5, including the inward ticks, four-sided frames and panel labels. All plotting inputs are in [data](data/). The original evaluation records and the output of the separate reaggregation workflow are preserved elsewhere in this release.

## Regenerating Figures 2–5

Run the following command from this directory to write the PDF
and PNG files for Figures 2–5. The script writes PDF and 600 dpi PNG files in this directory and overwrites existing outputs of the same name. Figure 1 is independent of the plotting script.

```sh
python plot_figures.py
```

The figures were prepared with Python 3.12.16, Matplotlib 3.10.8, NumPy
2.3.5, pandas 2.2.3 and Liberation Sans. Other font or software versions
may change text placement.

## Data files

- Figure2a_median.csv contains the median standardized RMS responses.
  Values at or below 10⁻⁷ are marked with ≤τ in the figure.
- Figure2b_fraction.csv contains the responsive fractions from 0 to 1.
  The heatmap reports percentages.
- Figure3.csv lists the number of retained features and median torsional
  response for each distinct cumulative stage. The last two GIMA-3D
  configurations contain 2,745 and 2,756 features.
- Figure4.csv lists the test MAEs by method, target and seed. Circles
  and error bars give the mean and sample standard deviation across
  five seeds. ViSNet is shown for seed 42.
- Figure5.csv gives matched test MAEs for the full and ablated models.
  For each seed, the change is 100 times the paired difference divided
  by the mean full-model MAE over all five seeds. An asterisk indicates
  that the sign agrees across all five seeds.

The target keys mu, alpha, gap, U0 and Cv denote dipole moment magnitude
(D), isotropic polarizability (bohr³), HOMO–LUMO gap (meV), internal
energy after subtraction of the atomic reference energies (meV), and
constant-volume heat capacity (cal mol⁻¹ K⁻¹), respectively. The source
tables are the structural response records, the cumulative response
records, the per-seed test metrics and the matched predictions in the
GIMA-3D study archives.
