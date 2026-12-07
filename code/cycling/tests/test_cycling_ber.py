import unittest,sys,json,copy
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT.parents[1]/'shared'))
from cycling_ber_analysis import ideal_ber,ideal_per,moments_gh,physical_reference_ebn0,calculate_trajectory,linear_gamma
from body_channel import baseline,stationary,analytical_outage
CFG=json.loads((ROOT.parents[1]/'config'/'cycling_reference.json').read_text())['configuration']
class TestIntegracion(unittest.TestCase):
 def test_awgn_zero(self):self.assertAlmostEqual(float(ideal_ber(0)),float(norm.sf(1)),places=14)
 def test_awgn_9db(self):self.assertAlmostEqual(float(ideal_ber(9)),.0024133104196338625,places=14)
 def test_ber_limits(self):self.assertAlmostEqual(float(ideal_ber(-80)),.5,places=3);self.assertLess(float(ideal_ber(40)),1e-30)
 def test_monotonic(self):self.assertTrue(np.all(np.diff(ideal_ber(np.arange(-5,30)))<0))
 def test_per_1bit(self):self.assertTrue(np.allclose(ideal_per(np.array([.01,.3]),1),[.01,.3]))
 def test_per_range(self):self.assertTrue(np.all((ideal_per(ideal_ber(np.arange(-5,45)),256)<=1) & (ideal_per(ideal_ber(np.arange(-5,45)),256)>=0)))
 def test_packet_nonlin(self):
  p=np.array([0.,.1]);self.assertNotAlmostEqual(ideal_per(p,256).mean(),float(ideal_per(p.mean(),256)),places=3)
 def test_quadrature_stability(self):
  a=moments_gh(np.arange(2,42,3),CFG,120);b=moments_gh(np.arange(2,42,3),CFG,180)
  self.assertLess(np.max(np.abs(a['ber']-b['ber'])),1e-8)
 def test_posture_state_none(self):
  c=copy.deepcopy(CFG);c['shadow_sigma_db']=0.;c['posture_mean_loss_db']=[0.,0.,0.]
  for x in [0.,10.,25.]:self.assertAlmostEqual(float(moments_gh([x],c)['ber'][0]),float(ideal_ber(x)),places=12)
 def test_all_postures_worse_than_baseline(self):
  x=np.arange(0,35,2);g=moments_gh(x,CFG)['ber'];self.assertTrue(np.all(g>=ideal_ber(x)))
 def test_rho_stationary_invariance(self):
  c=copy.deepcopy(CFG);c['shadow_rho']=.2;a=moments_gh([25.],c)['ber'][0];c['shadow_rho']=.97;self.assertEqual(a,moments_gh([25.],c)['ber'][0])
 def test_stationary_weights(self):self.assertAlmostEqual(float(stationary(CFG['posture_transition']).sum()),1.)
 def test_loss_state_shift(self):
  x=20.;m=moments_gh([x],CFG)
  self.assertGreater(m['ber_by_state'][0,2],m['ber_by_state'][0,1]);self.assertGreater(m['ber_by_state'][0,1],m['ber_by_state'][0,0])
 def test_bandwidth_conversion(self):
  c=copy.deepcopy(CFG); c['budget']['equivalent_noise_bandwidth_hz']*=2
  # At fixed input power and receiver noise figure, Eb/N0 invariant with bandwidth if Rb constant
  x,*_=physical_reference_ebn0(CFG);y,*_=physical_reference_ebn0(c)
  self.assertAlmostEqual(x,y,places=11)
 def test_nf_changes_gamma(self):
  c=copy.deepcopy(CFG);c['budget']['receiver_noise_figure_db']+=3
  x,*_=physical_reference_ebn0(CFG);y,*_=physical_reference_ebn0(c);self.assertAlmostEqual(x-y,3,places=11)
 def test_sensitivity_not_ber(self):
  c=copy.deepcopy(CFG); c['budget']['reference_ble_le1m_sensitivity_dbm']+=12
  self.assertAlmostEqual(physical_reference_ebn0(c)[0],physical_reference_ebn0(CFG)[0],places=12)
  self.assertNotEqual(analytical_outage(c)[0],analytical_outage(CFG)[0])
 def test_mc_reproducible(self):
  a=calculate_trajectory(CFG,15,123);b=calculate_trajectory(CFG,15,123)
  self.assertEqual(a['bit_error_prediction_mean'],b['bit_error_prediction_mean'])
 def test_below_sensitivity_distinct(self):
  a=calculate_trajectory(CFG,40,4123)
  self.assertNotAlmostEqual(a['probability_below_hardware_sensitivity'],a['probability_ideal_ber_above_target'],places=3)
 def test_time_correlation_impacts_bursts(self):
  a=copy.deepcopy(CFG);b=copy.deepcopy(CFG);a['shadow_rho']=.2;b['shadow_rho']=.97
  aa=calculate_trajectory(a,80,23);bb=calculate_trajectory(b,80,23)
  self.assertTrue(aa['mean_complete_ber_exceedance_s']<bb['mean_complete_ber_exceedance_s'])
 def test_analytic_mc_agreement(self):
  x,*_=physical_reference_ebn0(CFG);th=moments_gh([x],CFG)['ber'][0]
  r=calculate_trajectory(CFG,120,20261113)
  self.assertTrue(r['mean_ber_ci95_t'][0]-1e-4<=th<=r['mean_ber_ci95_t'][1]+1e-4)
 def test_ber_mu_single_state_quad_vs_scipy(self):
  c=copy.deepcopy(CFG);c['posture_mean_loss_db']=[0.,0.,0.];c['shadow_sigma_db']=4.
  x=8.;numeric=quad(lambda z:float(ideal_ber(x-z))*norm.pdf(z,0,4),-32,32,epsabs=1e-11)[0]
  self.assertAlmostEqual(numeric,float(moments_gh([x],c,180)['ber'][0]),places=9)
 def test_saved_summary(self):
  j=json.loads((ROOT.parents[1]/'results'/'cycling'/'summary.json').read_text())
  self.assertEqual(j['ideal_modulation'],'Orthogonal coherent BFSK in AWGN, NOT BLE GFSK')
  self.assertEqual(j['packet_length_bits'],256)
  self.assertLess(abs(j['analytical_ber']-j['temporal_predicted_ber']),.0001)
  self.assertLess(j['GH_quadrature_diff_max_abs'],1e-9)
if __name__=='__main__':unittest.main()
