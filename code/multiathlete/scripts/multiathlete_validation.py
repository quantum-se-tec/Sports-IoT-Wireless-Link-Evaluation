#!/usr/bin/env python3
"""Scientific validation of ideal multiathlete Gaussian-equivalent interference.
No BLE/GFSK/MAC, collisions, hopping, or measured athlete paths.
"""
import argparse, copy, csv, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import t as tdist, binom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from multiathlete_interference import compute, path_loss_db, dbm_to_mw, activity_mask

ROOT=Path(__file__).resolve().parents[1]
def configurations():
 c=json.loads((ROOT.parents[1]/'config/cycling_reference.json').read_text())['configuration']
 m=json.loads((ROOT.parents[1]/'config/multiathlete_reference.json').read_text())
 m['interferer_path_loss_exponent']=float(c['budget']['path_loss_exponent'])
 return c,m

def case(m,k=4,p=.15,radius=None,eta=1.,n_int=None):
 x=copy.deepcopy(m);x['n_interferers']=int(k);x['activity_stationary_probability']=float(p)
 x['cochannel_power_coupling']=float(eta)
 if radius is not None:x['interferer_distances_m']=[float(radius)]*len(x['interferer_distances_m'])
 if n_int is not None:x['interferer_path_loss_exponent']=float(n_int)
 return x

def ci(values):
 x=np.asarray(values,float);h=tdist.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x))
 return [float(np.mean(x)-h),float(np.mean(x)+h)]

def paired(c,m,seed=1771,runs=200,steps=400):
 summary,z=compute(c,m,seed=seed,runs=runs,steps=steps,return_trajectories=True)
 mean_i=z['ber'].mean(axis=1)
 mean_0=z['noise_only_ber'].mean(axis=1)
 diff=mean_i-mean_0
 return dict(ber=float(mean_i.mean()),ci=ci(mean_i),baseline=float(mean_0.mean()),baseline_ci=ci(mean_0),
             delta=float(diff.mean()),delta_ci=ci(diff),
             k=m['n_interferers'],p=m['activity_stationary_probability'],
             eta=m['cochannel_power_coupling'],n_int=m['interferer_path_loss_exponent'],
             n_des=c['budget']['path_loss_exponent'],seed=seed,n_runs=runs,n_steps=steps)

def csv_write(path,rows):
 with open(path,'w',newline='',encoding='utf8') as f:
  keys=list(dict.fromkeys(y for row in rows for y in row))
  w=csv.DictWriter(f,keys);w.writeheader()
  for r in rows:
   r=dict(r)
   for k,v in r.items():
    if isinstance(v,list):r[k]=json.dumps(v)
   w.writerow(r)

def analytic_binomial(k,p,S,N,I,eta=1.,factor=1.):
 j=np.arange(k+1)
 return float(np.dot(binom.pmf(j,k,p),ndtr(-np.sqrt(S*factor/(N+eta*j*I)))))

def validate_binomial():
 k=4;p=.15; S=dbm_to_mw(-87.);N=dbm_to_mw(-108.) ;I=dbm_to_mw(-87.);fac=1.
 exact=analytic_binomial(k,p,S,N,I,1.,fac)
 g=np.random.default_rng(20261113)
 n=500000
 j=g.binomial(k,p,n)
 values=ndtr(-np.sqrt(S*fac/(N+j*I)))
 mc=float(values.mean());se=float(values.std(ddof=1)/np.sqrt(n))
 return dict(exact=exact,mc=mc,se=se,z_score=abs(exact-mc)/se,draws=n)

def produce(out,quick=False):
 out.mkdir(parents=True,exist_ok=True)
 c,m=configurations()
 runs=70 if quick else 240
 steps=180 if quick else 450
 seed=1771
 rows=[]
 def add(family,label,cm,mm):
  rows.append(dict(family=family,level=str(label),**paired(cm,mm,seed,runs,steps)))
 for k in [0,1,2,4,8]:
  add('individual_load_fixed',k,c,case(m,k=k,p=.15,radius=4.))
 for k in [1,2,4,8]:
  add('aggregate_load_fixed',k,c,case(m,k=k,p=.6/k,radius=4.))
 for radius in [2.,3.,4.,6.,8.]:
  add('geometry_fixed_k4',radius,c,case(m,k=4,p=.15,radius=radius))
 for exponent in [1.8,2.2,2.8,3.2]:
  add('interferer_exponent_only',exponent,c,case(m,k=4,n_int=exponent))
 for exponent in [1.8,2.2,2.8,3.2]:
  modified=copy.deepcopy(c);modified['budget']['path_loss_exponent']=exponent
  add('desired_exponent_only',exponent,modified,case(m,k=4,n_int=2.2))
 for eta in [0.,.001,.01,.1,1.]:
  add('coupling',eta,c,case(m,k=4,eta=eta,radius=4.))
 for p in [0.,.05,.15,.3,.5]:
  add('activity',p,c,case(m,k=4,p=p))
 for power in [-30.,-20.,-10.]:
  mm=case(m,k=4);mm['interferer_tx_dbm']=power
  add('interferer_power',power,c,mm)
 csv_write(out/'controlled_comparisons.csv',rows)
 convergence=[]
 for s in [17,1771,20261113]:
  for n in ([40,120] if quick else [40,100,200,400]):
   for k in [0,4]:
    convergence.append(paired(c,case(m,k=k),s,n,300 if quick else 500))
 csv_write(out/'ber_convergence.csv',convergence)
 reference=validate_binomial()
 # Plot 1: paired difference with controlled load and fixed locations
 fig,ax=plt.subplots(figsize=(8.7,4.9))
 for family,label in [('individual_load_fixed','Per-device activity: p = 0.15'),('aggregate_load_fixed','Expected active interferers: Kp = 0.6')]:
  data=sorted([x for x in rows if x['family']==family],key=lambda x:int(x['level']))
  ks=np.array([d['k'] for d in data]); delta=np.array([d['delta'] for d in data]);cil=np.array([d['delta_ci'][0] for d in data]);cih=np.array([d['delta_ci'][1] for d in data]);
  ax.errorbar(ks,delta,yerr=[delta-cil,cih-delta],capsize=3,marker='o',label=label)
 ax.set(xlabel='Number of potential interferers, K',ylabel='Absolute ideal BER increase over interference-free link',title='Separating device count and offered activity')
 ax.grid(alpha=.2);ax.legend(fontsize=9);fig.tight_layout();fig.savefig(out/'multiathlete_load_comparison.png',dpi=180);plt.close(fig)
 # Plot 2: geometry and coupling
 fig,axs=plt.subplots(1,2,figsize=(11.0,4.4))
 for ax,fam,lab in [(axs[0],'geometry_fixed_k4','Interferer distance (m)'),(axs[1],'coupling','Coupling factor (eta)')]:
  z=sorted((r for r in rows if r['family']==fam),key=lambda r:float(r['level']))
  x=np.array([float(v['level']) for v in z]); y=np.array([v['delta'] for v in z]);lo=np.array([v['delta_ci'][0] for v in z]);hi=np.array([v['delta_ci'][1] for v in z]);
  ax.errorbar(x,y,yerr=[y-lo,hi-y],marker='o',capsize=2)
  ax.set(xlabel=lab,ylabel='Absolute ideal BER increase',title=fam.replace('_',' '));ax.grid(alpha=.2)
  if fam=='coupling':ax.set_xscale('symlog',linthresh=.001)
 fig.suptitle('Sensitivity under equivalent-Gaussian interference model')
 fig.tight_layout();fig.savefig(out/'multiathlete_geometry_coupling.png',dpi=180);plt.close(fig)
 # Plot 3: distinct desired vs interferer path loss exponent
 fig,ax=plt.subplots(figsize=(7.8,4.5))
 for fam,name in [('interferer_exponent_only','Interferer exponent only'),('desired_exponent_only','Desired-link exponent only')]:
  z=sorted((r for r in rows if r['family']==fam),key=lambda r:float(r['level']))
  ax.plot([float(r['level']) for r in z],[r['ber'] for r in z],marker='o',label=name)
 ax.set(xlabel='Path-loss exponent, n',ylabel='Mean ideal BER',title='Separate propagation-exponent sensitivity')
 ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'path_loss_exponent_comparison.png',dpi=180);plt.close(fig)
 # Monte Carlo convergence plot
 fig,ax=plt.subplots(figsize=(8.1,4.5))
 for k in [0,4]:
  for s in [17,1771,20261113]:
   z=sorted((r for r in convergence if r['seed']==s and r['k']==k),key=lambda r:r['n_runs'])
   ax.plot([r['n_runs'] for r in z],[r['ber'] for r in z],marker='o',label=f'K={k}, seed {s}')
 ax.set(xlabel='Independent trajectories',ylabel='Mean ideal BER',title='Convergence across seeds');ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(out/'multiathlete_convergence.png',dpi=180);plt.close(fig)
 files=[ROOT/'scripts/multiathlete_interference.py',ROOT/'scripts/multiathlete_validation.py',ROOT.parent/'shared/body_channel.py']
 metadata=dict(scope='Only ideal coherent BFSK over AWGN-equivalent interference; no BLE GFSK, no MAC, no packets, no channel hopping',
  analytic_reference=reference,seed_sensitivity=seed,n_runs_sensitivity=runs,n_steps_sensitivity=steps,
  results_count=len(rows),convergence_count=len(convergence),
  source_sha256={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in files},
  np_version=np.__version__,python=platform.python_version(),
  methodological_limitations=['Synthetic postures and positions','K and total activity disentangled','CI between independent trajectories','Same desired channel paired by seed and run','Receiver isotropic equivalent: azimuth invariant','Interference as AWGN-equivalent power only','No calibrated RF, BLE/GFSK, MAC, collision, packet or hopping model'])
 (out/'summary.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
 return rows,convergence,metadata

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--quick',action='store_true');ap.add_argument('--out',type=Path,default=ROOT.parents[1]/'results'/ROOT.name);a=ap.parse_args()
 rows,conv,meta=produce(a.out,quick=a.quick)
 print(json.dumps(dict(results=len(rows),convergence=len(conv),binomial=meta['analytic_reference']),indent=2))
