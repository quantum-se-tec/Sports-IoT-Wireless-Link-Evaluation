# Reproducible Link-Level Evaluation for Sports IoT

This repository provides the Python source code, reference configurations, numerical results, validation tests, and figures associated with Section 6 of the manuscript:

**Wireless Communications for Sports IoT: A Taxonomy, Comparative Architecture, and Link-Level Performance Evaluation**

The numerical study considers two idealized wireless-link scenarios: (i) a cycling link with posture-dependent attenuation and temporally correlated shadowing, and (ii) a multi-athlete scenario with independently active co-channel interferers. The package supports examination and reproduction of the reported model-based results.

## Repository contents

- `config/` — Reference parameters for both evaluation scenarios.
- `code/shared/body_channel.py` — Synthetic posture-state and correlated-shadowing model.
- `code/cycling/scripts/cycling_ber_analysis.py` — Cycling-link analytical calculations, Monte Carlo evaluation, and sensitivity analysis.
- `code/cycling/tests/` — Unit tests for the cycling evaluation.
- `code/multiathlete/scripts/multiathlete_interference.py` — Co-channel interference, SINR, and conditional BER calculations.
- `code/multiathlete/scripts/multiathlete_validation.py` — Activity-loading comparisons, sensitivity analyses, numerical validation, and confidence intervals.
- `code/multiathlete/tests/` — Unit tests for the multi-athlete evaluation.
- `code/plot_publication_figures.py` — Generates four publication figures from the supplied numerical results.
- `code/verify_section6_results.py` — Checks the supplied results against the numerical reference values reported in Section 6.
- `results/cycling/` and `results/multiathlete/` — Reference numerical datasets and summary files.
- `figures/` — Four PDF figures corresponding to Figures 7–10 in the manuscript.
- `requirements.txt` — Python package dependencies.

## Software requirements

Python 3.10 or later, with NumPy, SciPy, and Matplotlib. From the repository root, install the dependencies using:

```bash
python -m pip install -r requirements.txt
```

## Verify the supplied results

Run the unit tests and numerical consistency checks from the repository root:

```bash
python -m unittest discover -s code/cycling/tests -q
python -m unittest discover -s code/multiathlete/tests -q
python code/verify_section6_results.py
```

The verification script checks the distributed reference results and the presence of the four publication PDFs. It is intended to validate the supplied dataset, rather than arbitrary parameter changes.

## Recreate the publication figures

Generate Figures 7–10 from the numerical datasets in `results/`:

```bash
python code/plot_publication_figures.py
```

The script writes the four PDF files to `figures/`, replacing files with the same names.

## Recompute the numerical results

The following commands run the reference evaluations and save new outputs separately from the distributed datasets:

```bash
python code/cycling/scripts/cycling_ber_analysis.py --out output/cycling
python code/multiathlete/scripts/multiathlete_validation.py --out output/multiathlete
```

The simulations use the reference configuration files in `config/` by default. For an independent comparison, inspect the newly generated CSV and JSON files alongside those in `results/`.

The figure-generation script reads the datasets in `results/` by default. To plot recomputed datasets, replace the corresponding reference result files with the new outputs after retaining a backup of the original files. The numerical verification script is tied to the distributed reference values and may not pass for modified configurations.

## Model scope and limitations

- The cycling model uses assumed posture-related attenuation and correlated Gaussian shadowing in decibels. Its parameters were not calibrated against measured cycling radio channels.
- Both evaluations use an ideal coherent orthogonal binary frequency-shift keying (BFSK) reference detector. The multi-athlete evaluation approximates aggregate co-channel interference using equivalent Gaussian noise.
- Interferer activation and effective coupling are abstract modeling parameters; the simulations do not implement Bluetooth Low Energy (BLE) frequency hopping, medium-access procedures, retransmissions, or packet collisions.
- Reported confidence intervals characterize Monte Carlo sampling uncertainty across independent trajectories. Observations within an individual trajectory may be temporally correlated.
- Model-predicted BER and received-power threshold crossings do not constitute measured packet error rates, packet delivery, or outage statistics.
- The results do not establish operational network reliability, latency, energy consumption, or security performance for a deployed sports IoT system.

## Citation

When using this code or its results in academic work, please cite the associated manuscript using its title above and the bibliographic details of the published article when available.
