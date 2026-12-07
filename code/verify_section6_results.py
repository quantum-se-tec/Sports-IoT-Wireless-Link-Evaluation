#!/usr/bin/env python3
"""Independent compact consistency checks for the released Section 6 package."""
from pathlib import Path
import csv, json
ROOT = Path(__file__).resolve().parents[1]
a = json.loads((ROOT/'results/cycling/summary.json').read_text())
b = json.loads((ROOT/'results/multiathlete/summary.json').read_text())
assert abs(a['analytical_ber']-0.0007351492124677875) < 1e-12
assert abs(a['temporal_predicted_ber']-0.000739798329921062) < 1e-12
assert a['temporal_ber_ci95'][0] < a['analytical_ber'] < a['temporal_ber_ci95'][1]
assert abs(a['receiver_sensitivity_crossing_fraction']-0.10404722222222222) < 1e-12
assert abs(b['analytic_reference']['exact']-0.08563376288132109) < 1e-12
assert b['analytic_reference']['z_score'] < 1
with (ROOT/'results/multiathlete/controlled_comparisons.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
assert len(rows) >= 9
m = {(r['family'], int(r['k'])): float(r['ber']) for r in rows if r['family'] in ('individual_load_fixed','aggregate_load_fixed')}
for k,v in [(0,.0007465602366),(1,.023188208304),(2,.0421345246375),(4,.0743934333357),(8,.1231824934082)]:
    assert abs(m['individual_load_fixed',k]-v) < 1e-8
for k,v in [(1,.085941624505),(2,.07863342138),(4,.07439343333),(8,.07286695659)]:
    assert abs(m['aggregate_load_fixed',k]-v) < 1e-8
# Verify that both sensitivity panels share the common 4-m baseline.
by_family_level = {(r['family'], r['level']): float(r['ber']) for r in rows}
reference = m['individual_load_fixed',4]
assert abs(by_family_level['coupling','1.0'] - reference) < 1e-12
assert abs(by_family_level['geometry_fixed_k4','4.0'] - reference) < 1e-12
for eta, expected in [('0.001',0.001026563),('0.01',0.004349764),('0.1',0.024496461)]:
    assert abs(by_family_level['coupling',eta]-expected) < 1e-7
for name in ('cycling_ber_reference','cycling_sensitivity_reference','multiathlete_delta_ber','multiathlete_sensitivity_reference'):
    assert (ROOT/'figures'/f'{name}.pdf').stat().st_size > 1000
print('OK: numerical outputs, controlled sensitivity results, and all four publication PDFs')
