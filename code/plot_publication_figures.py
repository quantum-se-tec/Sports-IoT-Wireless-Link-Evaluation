#!/usr/bin/env python3
"""Replot the Section 6 publication figures from recorded numerical outputs.
Inputs: results/{cycling,multiathlete} produced by the validated programs.
Output: figures/*.pdf only (English publication labels).
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
# Use minimal PDF metadata; publication author information is specified in the manuscript.
PDF_META = {'Author': None, 'Creator': None, 'Producer': None}
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 10,
    'legend.fontsize': 8.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})

def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

# ------------------------------------------------------------------
# Figure 1: cycling BER reference curves
cycling = read_csv(ROOT / 'results/cycling/ber_curves.csv')
meta = json.loads((ROOT / 'results/cycling/summary.json').read_text())
x = np.array([float(r['reference_ebn0_db']) for r in cycling])
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for field, label, style in [
    ('ideal_no_shadow_ber', 'AWGN, no body loss', '-'),
    ('mean_ber_ideal_bfsk', 'Posture + shadowing: stationary mean', '--'),
    ('strong_state_ber', 'Severe posture: conditional mean', '-.'),
]:
    y = np.array([float(r[field]) for r in cycling])
    ax.semilogy(x, np.maximum(y, 1e-14), style, lw=1.7, label=label)
ref = meta['reference_ebn0_db']
ax.axvline(ref, linewidth=1, linestyle=':', label='Reference link budget')
ax.plot(ref, meta['analytical_ber'], 'o', markersize=5)
ax.annotate(r'Analytical mean $7.35\times 10^{-4}$',
            xy=(ref, meta['analytical_ber']), xytext=(17.0, 4.5e-3),
            arrowprops=dict(arrowstyle='->', lw=0.8), fontsize=8.5)
# BER target and horizontal Eb/N0 penalties (Figure 4 in the manuscript).
target_ber = 1e-3

def crossing_at_ber(rows, field, target):
    xvals = np.array([float(r['reference_ebn0_db']) for r in rows])
    yvals = np.array([float(r[field]) for r in rows])
    idx = np.where((yvals[:-1] >= target) & (yvals[1:] <= target))[0]
    if len(idx) != 1:
        raise ValueError(f'Expected one BER crossing for {field}')
    i = idx[0]
    return float(np.interp(
        np.log10(target),
        np.log10(yvals[i:i+2][::-1]),
        xvals[i:i+2][::-1]
    ))

x_awgn = crossing_at_ber(cycling, 'ideal_no_shadow_ber', target_ber)
x_stationary = crossing_at_ber(cycling, 'mean_ber_ideal_bfsk', target_ber)
x_severe = crossing_at_ber(cycling, 'strong_state_ber', target_ber)

delta_stationary = x_stationary - x_awgn
delta_severe = x_severe - x_awgn

# Horizontal target line and its in-plot label.
ax.axhline(target_ber, color='0.45', linestyle=':', linewidth=1.0)
ax.annotate(
    r'BER = $10^{-3}$',
    xy=(0.02, target_ber), xycoords=('axes fraction', 'data'),
    xytext=(0, 5), textcoords='offset points',
    fontsize=8.5, color='0.30', ha='left', va='bottom',
    bbox=dict(facecolor='white', edgecolor='none', alpha=0.86, pad=1.5),
)

# Mark all three intersections with the same BER target.
for x_cross, color in [
    (x_awgn, 'C0'),
    (x_stationary, 'C1'),
    (x_severe, 'C2'),
]:
    ax.plot(x_cross, target_ber, 'o', color=color,
            markersize=4.5, zorder=5)

# Horizontal penalties are measured from the AWGN intersection.
for x_end, y_pos, delta, color in [
    (x_stationary, 3e-4, delta_stationary, 'C1'),
    (x_severe, 8e-5, delta_severe, 'C2'),
]:
    ax.annotate(
        '', xy=(x_end, y_pos), xytext=(x_awgn, y_pos),
        arrowprops=dict(arrowstyle='<->', color=color, lw=1.2)
    )
    ax.text((x_awgn + x_end) / 2, y_pos * 1.35,
            f'{delta:.2f} dB', color=color,
            fontsize=8, ha='center', va='bottom')

print(
    f'At BER={target_ber:.0e}: '
    f'AWGN={x_awgn:.2f} dB, '
    f'stationary={x_stationary:.2f} dB, '
    f'severe={x_severe:.2f} dB'
)
print(
    f'Eb/N0 penalties: stationary={delta_stationary:.2f} dB, '
    f'severe={delta_severe:.2f} dB'
)

ax.set(xlabel=r'Reference $E_b/N_0$ before body losses (dB)',
       ylabel='Predicted coherent orthogonal BFSK BER',
       ylim=(1e-12, 1))
ax.grid(alpha=0.25, which='both')
ax.legend(loc='lower left')
fig.tight_layout()
fig.savefig(OUT / 'cycling_ber_reference.pdf', metadata=PDF_META)
plt.close(fig)

# ------------------------------------------------------------------
# Figure 2: cycling sensitivity figure
rows = read_csv(ROOT / 'results/cycling/ber_sensitivity.csv')
by_case = {r['case']: r for r in rows}
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
# (a) distance sensitivity
x_dist = np.array([0.6, 1.0, 1.6])
y_dist = np.array([float(by_case['distance_0.6']['analytical_mean_ber']),
                   float(by_case['distance_1.0']['analytical_mean_ber']),
                   float(by_case['distance_1.6']['analytical_mean_ber'])])
axes[0].semilogy(x_dist, y_dist, marker='o', lw=1.6)
axes[0].set_xlabel('Desired-link distance (m)')
axes[0].set_ylabel('Analytical mean BER')
axes[0].set_title('(a) Distance sensitivity')
axes[0].grid(alpha=0.25, which='both')
# (b) shadowing dispersion sensitivity
x_sig = np.array([2.0, 4.0, 6.0])
y_sig = np.array([float(by_case['sigma_2']['analytical_mean_ber']),
                  float(by_case['ref']['analytical_mean_ber']),
                  float(by_case['sigma_6']['analytical_mean_ber'])])
axes[1].semilogy(x_sig, y_sig, marker='o', lw=1.6)
axes[1].set_xlabel('Shadowing standard deviation (dB)')
axes[1].set_ylabel('Analytical mean BER')
axes[1].set_title('(b) Shadowing-dispersion sensitivity')
axes[1].grid(alpha=0.25, which='both')
fig.tight_layout()
fig.savefig(OUT / 'cycling_sensitivity_reference.pdf', metadata=PDF_META)
plt.close(fig)

# ------------------------------------------------------------------
# Figure 3: multi-athlete delta BER versus K
rows = read_csv(ROOT / 'results/multiathlete/controlled_comparisons.csv')
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for fam, label in [
    ('individual_load_fixed', r'Fixed per-device activity: $p=0.15$'),
    ('aggregate_load_fixed', r'Fixed expected activity: $Kp=0.6$'),
]:
    z = sorted((r for r in rows if r['family'] == fam), key=lambda r: int(r['k']))
    k = np.array([int(r['k']) for r in z])
    mean = np.array([float(r['delta']) for r in z])
    bounds = np.array([json.loads(r['delta_ci']) for r in z])
    ax.errorbar(k, mean,
                yerr=[mean - bounds[:, 0], bounds[:, 1] - mean],
                marker='o', capsize=3, linewidth=1.6, label=label)
ax.set(xlabel='Number of potential interferers, $K$',
       ylabel='Absolute BER increase over interference-free link',
       xticks=[0, 1, 2, 4, 8])
ax.set_ylim(bottom=0)
ax.grid(alpha=0.25)
ax.legend(loc='upper left')
fig.tight_layout()
fig.savefig(OUT / 'multiathlete_delta_ber.pdf', metadata=PDF_META)
plt.close(fig)

# ------------------------------------------------------------------
# Figure 4: multi-athlete sensitivity from the same controlled model and 4-m baseline
rows = read_csv(ROOT / 'results/multiathlete/controlled_comparisons.csv')
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
# (a) coupling sensitivity, K=4, p=0.15, all interferers at 4 m
sel = sorted((r for r in rows if r['family'] == 'coupling'),
             key=lambda r: float(r['level']))
idx = np.arange(len(sel))
mean = np.array([float(r['ber']) for r in sel])
bounds = np.array([json.loads(r['ci']) for r in sel])
axes[0].errorbar(idx, mean, yerr=[mean-bounds[:, 0], bounds[:, 1]-mean],
                 marker='o', capsize=3, lw=1.4)
axes[0].set_xticks(idx)
axes[0].set_xticklabels([r['level'] for r in sel])
axes[0].set_yscale('log')
axes[0].set_xlabel(r'Co-channel coupling $\eta$')
axes[0].set_ylabel('Predicted mean BER')
axes[0].set_title('(a) Coupling sensitivity')
axes[0].grid(alpha=0.25, which='both')
# (b) fixed K=4, p=0.15 and distances 2, 3, 4, 6, 8 m;
# express these distances relative to the common 4-m baseline
sel = sorted((r for r in rows if r['family'] == 'geometry_fixed_k4'),
             key=lambda r: float(r['level']))
x = np.array([float(r['level'])/4 for r in sel])
mean = np.array([float(r['ber']) for r in sel])
bounds = np.array([json.loads(r['ci']) for r in sel])
axes[1].errorbar(x, mean, yerr=[mean-bounds[:, 0], bounds[:, 1]-mean],
                 marker='o', capsize=3, lw=1.4)
axes[1].set_yscale('log')
axes[1].set_xlabel('Interferer distance multiplier (4-m baseline)')
axes[1].set_ylabel('Predicted mean BER')
axes[1].set_title('(b) Distance sensitivity')
axes[1].grid(alpha=0.25, which='both')
fig.tight_layout()
fig.savefig(OUT / 'multiathlete_sensitivity_reference.pdf', metadata=PDF_META)
plt.close(fig)

print('Figures exported: 4 publication PDFs')