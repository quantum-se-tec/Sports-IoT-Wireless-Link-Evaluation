#!/usr/bin/env python3
"""Multi-athlete interference model using an equivalent-Gaussian approximation.

The desired link uses the shared synthetic body-channel model and ideal coherent
orthogonal BFSK BER. BLE GFSK, hopping, collision timing, MAC operation, and
measured sports-channel interference are outside the model scope.
"""
from __future__ import annotations
import sys
import argparse, copy, csv, hashlib, json, math, platform
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import t as student_t
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'shared'))
from body_channel import simulate, baseline

ROOT=Path(__file__).resolve().parents[1]

def dbm_to_mw(dbm):
    return np.power(10.0, np.asarray(dbm,dtype=float)/10.0)

def mw_to_dbm(mw):
    a=np.asarray(mw,dtype=float)
    if np.any(a<=0): raise ValueError('Power in mW must be positive')
    return 10.0*np.log10(a)

def path_loss_db(distance_m, budget, exponent=None):
    d=np.asarray(distance_m,dtype=float)
    d0=float(budget['d0_m'])
    if np.any(~np.isfinite(d)) or np.any(d<d0):
        raise ValueError('Path loss model requires d >= d0 and finite distances')
    c=299792458.0
    pl0=20*np.log10(4*np.pi*d0*float(budget['frequency_hz'])/c)
    return pl0+10*float(budget['path_loss_exponent'] if exponent is None else exponent)*np.log10(d/d0)

def positions_and_distances(mc):
    k=int(mc['n_interferers']);r=np.asarray(mc['receiver_xy_m'],float)
    tx=np.asarray(mc['desired_tx_xy_m'],float)
    distances=np.asarray(mc['interferer_distances_m'][:k],float)
    azimuths=np.deg2rad(np.asarray(mc['interferer_azimuths_deg'][:k],float))
    if len(distances)!=k or len(azimuths)!=k or k<0 or not np.isfinite(r).all() or not np.isfinite(tx).all():
        raise ValueError('invalid number or geometry of transmitters')
    locations=r[None,:]+np.stack([distances*np.cos(azimuths),distances*np.sin(azimuths)],axis=1) if k else np.empty((0,2))
    return r,tx,locations,distances

def validate(config, mc):
    p=float(mc['activity_stationary_probability']);stay=float(mc['activity_p_stay_on'])
    if not 0<=p<=1 or not 0<=stay<=1:raise ValueError('activity probabilities out of range')
    if p==1 and stay!=1: raise ValueError('stationary ON=1 requires stay_on=1')
    if p<1 and p*(1-stay)/(1-p)>1+1e-12:raise ValueError('incompatible transition probabilities')
    if float(mc['cochannel_power_coupling'])<0 or float(mc['cochannel_power_coupling'])>1:raise ValueError('coupling must be within [0,1]')
    if float(mc['interferer_static_shadow_sigma_db'])<0:raise ValueError('negative shadow spread')
    if float(mc.get('interferer_path_loss_exponent', config['budget']['path_loss_exponent'])) <= 0: raise ValueError('interferer path loss exponent must be positive')
    r,tx,locations,distances=positions_and_distances(mc)
    if abs(np.linalg.norm(r-tx)-float(config['distance_m']))>1e-9:raise ValueError('desired distance differs from validated 5.6 geometry')
    if np.any(distances < config['budget']['d0_m']):raise ValueError('interferer below d0')
    return True

def activity_mask(rng, runs, steps, k, p, stay_on):
    """Independent two-state Markov activity per interferer, stationary start.
    No traffic collision or packet boundaries; one step is a synthetic sampling tick.
    """
    if k==0:return np.zeros((runs,steps,0),bool)
    if p==0:return np.zeros((runs,steps,k),bool)
    if p==1:return np.ones((runs,steps,k),bool)
    p_off_on=p*(1-stay_on)/(1-p)
    x=rng.random((runs,k))<p
    a=np.empty((runs,steps,k),dtype=bool)
    a[:,0,:]=x
    for i in range(1,steps):
        u=rng.random((runs,k))
        x=np.where(x, u<stay_on, u<p_off_on)
        a[:,i,:]=x
    return a

def interferer_rx_dbm(config,mc,runs,seed):
    k=int(mc['n_interferers'])
    if k==0:return np.zeros((runs,0))
    b=config['budget'];_,_,_,d=positions_and_distances(mc)
    power=float(mc['interferer_tx_dbm'])+float(mc['interferer_tx_antenna_gain_dbi'])+float(mc['interferer_rx_antenna_gain_dbi'])-float(mc['interferer_extra_loss_db'])-path_loss_db(d,b,mc.get('interferer_path_loss_exponent',b['path_loss_exponent']))
    rng=np.random.default_rng(seed)
    # Static per-link shadow constant across this synthetic evaluation window.
    shadow=rng.normal(0,float(mc['interferer_static_shadow_sigma_db']),size=(runs,k))
    return power[None,:]-shadow

def ideal_ber_from_ebn0_db(ebn0_db):
    """Ideal coherent orthogonal BFSK under Gaussian equivalent interference."""
    return ndtr(-np.sqrt(np.power(10.0,np.asarray(ebn0_db,dtype=float)/10.0)))

def conditional_per_proxy(ber,bits):
    if int(bits)!=bits or bits<1:raise ValueError('positive packet bits required')
    return -np.expm1(bits*np.log1p(-np.asarray(ber,float)))

def ci_trajectory(x):
    x=np.asarray(x,float)
    if len(x)<2:return [None,None]
    delta=student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return [float(max(0,x.mean()-delta)),float(min(1,x.mean()+delta))]

def compute(config,mc,seed=None,runs=None,steps=None,return_trajectories=False):
    validate(config,mc)
    seed=int(mc['seed'] if seed is None else seed)
    runs=int(mc['n_runs'] if runs is None else runs)
    steps=int(mc['n_steps'] if steps is None else steps)
    if runs<2 or steps<2:raise ValueError('runs and steps >=2 required')
    # Generate the desired link independently of interferer activity.
    c=copy.deepcopy(config);c['n_steps']=steps
    _,_,_,_,desired_states,desired_dbm=simulate(c,runs,seed,steps=steps)
    _,_,noise_dbm=baseline(c)
    desired_mw=dbm_to_mw(desired_dbm.astype(np.float64))
    noise_mw=float(dbm_to_mw(noise_dbm))
    rng=np.random.default_rng(seed+991)
    k=int(mc['n_interferers'])
    active=activity_mask(rng,runs,steps,k,float(mc['activity_stationary_probability']),float(mc['activity_p_stay_on']))
    int_dbm=interferer_rx_dbm(c,mc,runs,seed+1991)
    static_mw=dbm_to_mw(int_dbm)
    interference_mw=np.sum(active*static_mw[:,None,:],axis=2)*float(mc['cochannel_power_coupling'])
    sinr=desired_mw/(noise_mw+interference_mw)
    snr=desired_mw/noise_mw
    b=c['budget'];factor=float(b['equivalent_noise_bandwidth_hz'])/float(b['reference_bit_rate_bps'])
    ebn0=sinr*factor
    p=ndtr(-np.sqrt(ebn0))
    noise_only=ndtr(-np.sqrt(snr*factor))
    per=conditional_per_proxy(p,int(mc['packet_bits_illustrative']))
    p_runs=p.mean(axis=1);per_runs=per.mean(axis=1)
    # Important: do not label these samples as actual bit transmissions.
    summary={
        'n_runs':runs,'n_steps':steps,'n_interferers':k,'seed':seed,
        'desired_rx_mean_dbm':float(desired_dbm.mean()),
        'interferer_rx_mean_dbm':float(int_dbm.mean()) if k else None,
        'stationary_activity_expected':float(mc['activity_stationary_probability']),
        'observed_activity':float(active.mean()) if k else 0.,
        'fraction_with_at_least_one_active':float(active.any(axis=2).mean()),
        'reference_snr_db_mean_arithmetic':float(10*np.log10(snr.mean())),
        'sinr_db_mean_arithmetic':float(10*np.log10(sinr.mean())),
        'sinr_db_mean_db_samples':float(10*np.log10(sinr).mean()),
        'mean_ber_ideal_gaussian_proxy':float(p_runs.mean()),
        'mean_ber_ci95_trajectories':ci_trajectory(p_runs),
        'mean_ber_no_interference_same_desired':float(noise_only.mean()),
        'mean_conditional_per_proxy':float(per_runs.mean()),
        'mean_per_ci95_trajectories':ci_trajectory(per_runs),
        'power_below_minus95_dbm_fraction':float(np.mean(desired_dbm < c['budget']['reference_ble_le1m_sensitivity_dbm'])),
        'mean_interference_mw':float(interference_mw.mean()),
        'mean_noise_mw':noise_mw,
        'zero_interference_fraction':float((interference_mw==0).mean()),
        'scope':'Interference represented as AWGN-equivalent added power; not BLE collisions/BER/MAC/packet loss'
    }
    if return_trajectories:
        return summary,dict(desired_dbm=desired_dbm,desired_states=desired_states,active=active,interference_mw=interference_mw,sinr_db=10*np.log10(sinr),snr_db=10*np.log10(snr),ber=p,per=per,noise_only_ber=noise_only,interferer_dbm=int_dbm)
    return summary

def rows_to_csv(path,rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys()));wr.writeheader();wr.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',default=str(ROOT.parents[1]/'config/cycling_reference.json'))
    ap.add_argument('--config',default=str(ROOT.parents[1]/'config/multiathlete_reference.json'))
    ap.add_argument('--out',default=str(ROOT.parents[1]/'results'/ROOT.name))
    ap.add_argument('--quick',action='store_true')
    args=ap.parse_args()
    cfg=json.loads(Path(args.base).read_text())['configuration']
    mc=json.loads(Path(args.config).read_text())
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    quick=args.quick
    ns=[0,1,2,4,8];samples=[]
    for k in ns:
        v=dict(mc,n_interferers=k)
        row=compute(cfg,v,runs=(40 if quick else 120),steps=(300 if quick else 600))
        samples.append(row)
    rows_to_csv(out/'densidad_interferentes.csv',samples)
    activity_rows=[]
    for p in [0.,.05,.15,.3,.5]:
        v=dict(mc,activity_stationary_probability=p)
        for k in [1,4,8]:
            v2=dict(v,n_interferers=k)
            result=compute(cfg,v2,runs=(40 if quick else 120),steps=(300 if quick else 600))
            activity_rows.append(dict(k=k,activity_probability=p,**result))
    rows_to_csv(out/'actividad_interferentes.csv',activity_rows)
    # Independent seed consistency and zero interference limit.
    convergence=[]
    for seed in [17,1771,20261113]:
        for runs in [30,60,120] if not quick else [20,40]:
            v=dict(mc,n_interferers=4)
            r=compute(cfg,v,seed=seed,runs=runs,steps=(300 if quick else 600))
            convergence.append(r)
    rows_to_csv(out/'multiathlete_convergence.csv',convergence)
    main_result,arrays=compute(cfg,mc,return_trajectories=True,runs=(40 if quick else 120),steps=(300 if quick else 600))
    # Export a single trajectory (not packet outcomes).
    n=min(250,arrays['ber'].shape[1]); t=np.arange(n)*cfg['dt_seconds']
    rows_to_csv(out/'trayectoria_ejemplo.csv',[dict(t_s=float(t[i]),desired_rx_dbm=float(arrays['desired_dbm'][0,i]),active_interferers=int(arrays['active'][0,i].sum()),snr_db=float(arrays['snr_db'][0,i]),sinr_db=float(arrays['sinr_db'][0,i]),conditional_ideal_ber=float(arrays['ber'][0,i]),conditional_per_proxy=float(arrays['per'][0,i])) for i in range(n)])
    fig,ax=plt.subplots(figsize=(8,4.8))
    for p in [.05,.15,.3,.5]:
        rr=[r for r in activity_rows if r['activity_probability']==p]
        ax.plot([r['k'] for r in rr],[r['mean_ber_ideal_gaussian_proxy'] for r in rr],marker='o',label=f'Activity p={p}')
    ax.set(xlabel='Number of cochannel interferers',ylabel='Mean ideal BFSK BER (Gaussian interference proxy)',title='Synthetic multi-athlete shared-channel interference')
    ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'ber_vs_interferentes.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(9,6.6),sharex=True)
    axs[0].plot(t,arrays['snr_db'][0,:n],label='SNR without interference',lw=1.3)
    axs[0].plot(t,arrays['sinr_db'][0,:n],label='SINR with active cochannel devices',lw=1)
    axs[0].set(ylabel='dB',title='One synthetic channel trajectory');axs[0].legend(fontsize=8);axs[0].grid(alpha=.2)
    axs[1].semilogy(t,np.maximum(arrays['ber'][0,:n],1e-14),label='Conditional ideal BFSK BER',lw=1)
    axs[1].set(xlabel='Synthetic time (s)',ylabel='Conditional BER proxy');axs[1].grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'sinr_ber_trayectoria.png',dpi=170);plt.close(fig)
    # BER vs equivalent reference Eb/N0 for fixed interferer realization as an additional analytical check.
    # Simpler: gamma_b = reference gamma/(1+I/N) with fixed I/N values.
    ebs=np.arange(-5,31,1)
    rows=[]
    for eb in ebs:
        for inr in [0,3,10,20]:
            g=10**(eb/10)/(1+10**(inr/10))
            rows.append(dict(reference_ebn0_db=float(eb),interference_to_noise_ratio_db=float(inr),ideal_ber_gaussian_proxy=float(ndtr(-np.sqrt(g)))))
    rows_to_csv(out/'fixed_interference_ber.csv',rows)
    fig,ax=plt.subplots(figsize=(8,4.8))
    ebx=np.arange(-5,31,1)
    ax.semilogy(ebx,np.maximum(ndtr(-np.sqrt(10**(ebx/10))),1e-12),label='Noise-only')
    for inr in [0,3,10,20]:
        ax.semilogy(ebx,np.maximum(ndtr(-np.sqrt(10**(ebx/10)/(1+10**(inr/10)))),1e-12),label=f'I/N = {inr} dB')
    ax.set(xlabel='Reference Eb/N0 (dB) before adding interference',ylabel='Ideal coherent BFSK BER proxy',ylim=(1e-12,.6),title='Conditional Gaussian-equivalent interference reference')
    ax.grid(alpha=.25,which='both');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'fixed_interference_ber.png',dpi=170);plt.close(fig)
    all_={'main_case':main_result,'density_sweep':samples,'notes':['2.4 GHz reference only','No BLE GFSK/MAC/hopping/collisions','Co-channel interference treated as added Gaussian noise power','No calibration to athletes','Independent per-link static shadow with sigma 2 dB is assumed','At each 0.2s tick stationary Markov transmitter activity is modeled; not a true packet event'],'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__},'input_config_sha256':hashlib.sha256(Path(args.config).read_bytes()).hexdigest()}
    (out/'exploratory_interference_summary.json').write_text(json.dumps(all_,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('DONE: 6.1',json.dumps(main_result,indent=2))
if __name__=='__main__': main()
