import copy,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT.parents[1]/'shared'))
from multiathlete_validation import configurations,case,paired,analytic_binomial,validate_binomial,ci
from multiathlete_interference import compute,activity_mask,path_loss_db,interferer_rx_dbm,ideal_ber_from_ebn0_db,validate
from body_channel import simulate
C,M=configurations()
class TestFinal(unittest.TestCase):
 def test_base_config(self):self.assertTrue(validate(C,M))
 def test_zero_K_baseline(self):
  z=compute(C,case(M,k=0),seed=17,runs=12,steps=75)
  self.assertAlmostEqual(z['mean_ber_ideal_gaussian_proxy'],z['mean_ber_no_interference_same_desired'],14)
 def test_zero_coupling(self):
  z=compute(C,case(M,eta=0),seed=17,runs=12,steps=75)
  self.assertAlmostEqual(z['mean_ber_ideal_gaussian_proxy'],z['mean_ber_no_interference_same_desired'],14)
 def test_zero_activity(self):
  z=compute(C,case(M,p=0),seed=17,runs=12,steps=75)
  self.assertAlmostEqual(z['mean_ber_ideal_gaussian_proxy'],z['mean_ber_no_interference_same_desired'],14)
 def test_no_interference_same_desired_across_K(self):
  a=compute(C,case(M,k=0),seed=44,runs=12,steps=75)
  b=compute(C,case(M,k=8),seed=44,runs=12,steps=75)
  self.assertEqual(a['mean_ber_no_interference_same_desired'],b['mean_ber_no_interference_same_desired'])
 def test_rho_activity_stationarity(self):
  rng=np.random.default_rng(4)
  x=activity_mask(rng,300,300,4,.15,.8)
  self.assertLess(abs(x.mean()-.15),.012)
 def test_activity_independent_users(self):
  x=activity_mask(np.random.default_rng(5),300,200,4,.15,.8)
  corr=np.corrcoef(x[:,:,0].ravel().astype(float),x[:,:,1].ravel().astype(float))[0,1]
  self.assertLess(abs(corr),.075)
 def test_variation_same_user(self):
  x=activity_mask(np.random.default_rng(6),200,250,4,.15,.8)
  lag=np.corrcoef(x[:,:-1,0].ravel().astype(float),x[:,1:,0].ravel().astype(float))[0,1]
  self.assertGreater(lag,.6)
 def test_exponents_separated_interferer_only(self):
  ma=case(M,n_int=1.8);mb=case(M,n_int=3.2)
  a=compute(C,ma,seed=11,runs=20,steps=90)
  b=compute(C,mb,seed=11,runs=20,steps=90)
  self.assertEqual(a['mean_ber_no_interference_same_desired'],b['mean_ber_no_interference_same_desired'])
  self.assertGreater(a['mean_ber_ideal_gaussian_proxy'],b['mean_ber_ideal_gaussian_proxy'])
 def test_exponents_separated_desired_only(self):
  aa=copy.deepcopy(C);bb=copy.deepcopy(C)
  aa['budget']['path_loss_exponent']=1.8;bb['budget']['path_loss_exponent']=3.2
  m=case(M,n_int=2.2)
  rx1=interferer_rx_dbm(aa,m,5,123)
  rx2=interferer_rx_dbm(bb,m,5,123)
  np.testing.assert_allclose(rx1,rx2,atol=0,rtol=0)
 def test_path_loss_monotonic_exponent_at_distance_gt_d0(self):
  x=path_loss_db(4.,C['budget'],1.8)
  y=path_loss_db(4.,C['budget'],3.2)
  self.assertLess(x,y)
 def test_azimuth_invariance_is_explicit(self):
  a=case(M);b=copy.deepcopy(a);b['interferer_azimuths_deg']=[(v+43)%360 for v in b['interferer_azimuths_deg']]
  self.assertEqual(compute(C,a,seed=2,runs=10,steps=75)['mean_ber_ideal_gaussian_proxy'],compute(C,b,seed=2,runs=10,steps=75)['mean_ber_ideal_gaussian_proxy'])
 def test_ber_bounded(self):
  x=ideal_ber_from_ebn0_db(np.array([-30.,0.,40.]))
  self.assertTrue(np.all((x>=0)&(x<=.5)))
 def test_coupling_monotonic_paired_draws(self):
  a=compute(C,case(M,eta=.001),seed=7,runs=20,steps=120)
  b=compute(C,case(M,eta=1.),seed=7,runs=20,steps=120)
  self.assertLess(a['mean_ber_ideal_gaussian_proxy'],b['mean_ber_ideal_gaussian_proxy'])
 def test_fixed_expected_active(self):
  for k in [1,2,4,8]:self.assertAlmostEqual(case(M,k=k,p=.6/k)['activity_stationary_probability']*k,.6)
 def test_analytic_k1(self):
  from scipy.special import ndtr
  s=1.1;n=.2;i=.3;p=.4
  x=analytic_binomial(1,p,s,n,i)
  y=(1-p)*ndtr(-np.sqrt(s/n))+p*ndtr(-np.sqrt(s/(n+i)))
  self.assertAlmostEqual(x,y,12)
 def test_analytic_k0(self):
  from scipy.special import ndtr
  self.assertAlmostEqual(analytic_binomial(0,.25,1,.1,.3),ndtr(-np.sqrt(10)),12)
 def test_independent_montecarlo_binomial(self):
  a=validate_binomial();self.assertLess(a['z_score'],3)
 def test_paired_ci_contains_mean(self):
  z=paired(C,case(M),seed=10,runs=20,steps=120)
  self.assertLessEqual(z['delta_ci'][0],z['delta']);self.assertGreaterEqual(z['delta_ci'][1],z['delta'])
 def test_paired_delta_nonnegative(self):
  z=paired(C,case(M),seed=10,runs=20,steps=120)
  self.assertGreaterEqual(z['delta'],0.)
 def test_fixed_power_activity_one(self):
  m=case(M,p=1.);m['activity_p_stay_on']=1.
  z=compute(C,m,seed=9,runs=8,steps=75)
  self.assertAlmostEqual(z['observed_activity'],1.,12)
 def test_reproducible(self):
  a=paired(C,case(M),seed=4,runs=15,steps=90)
  b=paired(C,case(M),seed=4,runs=15,steps=90)
  self.assertEqual(a,b)
 def test_invalid_exponent(self):
  m=case(M,n_int=-1)
  with self.assertRaises(ValueError):validate(C,m)
if __name__=='__main__':unittest.main()
