# Section VI: Reproducibility Package

This package provides source code, reference configurations, numerical outputs, and figures accompanying the manuscript **Wireless Communications for Sports IoT: A Taxonomy, Comparative Architecture Survey, and Link-Level Performance Evaluation**.

## Directory structure

- `config/`: reference scenario configurations for cycling and multi-athlete evaluations.
- `code/shared/body_channel.py`: synthetic Markov-posture and AR(1)-shadowing channel model.
- `code/cycling/scripts/cycling_ber_analysis.py`: cycling-link analytical integration, Monte Carlo estimation, and sensitivity analysis.
- `code/cycling/tests/`: tests for the cycling calculations.
- `code/multiathlete/scripts/multiathlete_interference.py`: multi-athlete SINR and conditional BER model.
- `code/multiathlete/scripts/multiathlete_validation.py`: controlled multi-athlete comparisons, common-geometry sensitivity analysis, independent probability checks, and confidence intervals.
- `code/multiathlete/tests/`: tests for the multi-athlete calculations.
- `results/cycling/` and `results/multiathlete/`: numerical CSV/JSON data used for the figures and tables.
- `code/plot_publication_figures.py`: generation of the four PDF figures from saved numerical data.
- `code/verify_section6_results.py`: consistency checks against reported numerical reference values.
- `figures/`: the four PDF figures.

## Requirements

Python 3.10 or later, with NumPy, SciPy, and Matplotlib. From the package root:

```bash
python -m pip install -r requirements.txt
```

## Test numerical consistency

```bash
python -m unittest discover -s code/cycling/tests -q
python -m unittest discover -s code/multiathlete/tests -q
python code/verify_section6_results.py
```

## Generate figures from supplied results

```bash
python code/plot_publication_figures.py
python code/verify_section6_results.py
```

## Recompute numerical datasets

Run the following from the package root. The example destinations are separate from the supplied results directory.

```bash
python code/cycling/scripts/cycling_ber_analysis.py --out output/cycling
python code/multiathlete/scripts/multiathlete_validation.py --out output/multiathlete
```

The two commands produce the cycling dataset and the multi-athlete controlled-comparison dataset. Both multi-athlete figures use the same model and a common 4-m reference geometry. To regenerate figures after recomputing results, place the newly generated files in the corresponding `results/` directories and run `code/plot_publication_figures.py`.

## Modeling assumptions and interpretation

- Cycling uses synthetic posture-dependent attenuation and temporally correlated Gaussian shadowing in decibels; no athlete-derived channel measurements were used to calibrate the assumed parameters.
- Both evaluations use a coherent orthogonal BFSK reference error formula. Multi-athlete interference is represented through an equivalent-Gaussian aggregate-power approximation.
- Activity variables and effective co-channel coupling do not implement BLE channel hopping, access procedures, or packet collisions.
- Confidence intervals quantify numerical sampling variability across independent trajectories; time samples within a trajectory can be correlated.
- Received-power threshold crossings and idealized bit or packet error calculations are not measured BLE packet-delivery or outage statistics.
- The models do not estimate operational sports-network reliability, end-to-end latency, battery life, or security overhead.
