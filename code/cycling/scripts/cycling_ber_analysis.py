#!/usr/bin/env python3
"""Ideal coherent orthogonal BFSK evaluation over a synthetic cycling channel.

NOT BLE GFSK. Noise-only AWGN conditional decision. No fading beyond slow Gaussian dB
shadowing, no measured cycling calibration, no MAC, hop, coding, timing or BLE PER.
"""
from __future__ import annotations
import argparse, csv, json, math, sys, platform
from pathlib import Path
import numpy as np
from scipy.special import ndtr, log_ndtr
from scipy.stats import t as student_t
from numpy.polynomial.hermite import hermgauss
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'shared'))
from body_channel import baseline,stationary,simulate,analytical_outage,all_episode_lengths
ROOT=Path(__file__).resolve().parents[1]

def linear_gamma(db):
    return np.power(10., np.asarray(db,dtype=float)/10.)

def ideal_ber(ebn0_db):
    """Coherent orthogonal BFSK: P_b = Q(sqrt(Eb/N0)) for AWGN (no coding)."""
    x=np.sqrt(linear_gamma(ebn0_db))
    return ndtr(-x)

def ideal_per(ber,bits):
    """Conditional independent bit decisions at constant channel; NOT BLE PER."""
    if int(bits)!=bits or bits<1:raise ValueError('bits must be a positive integer')
    p=np.asarray(ber,dtype=float)
    return -np.expm1(int(bits)*np.log1p(-p))

def moments_gh(ref_ebn0_db, cfg, n=120, bits=256):
    """Stationary mean over posture states and Gaussian marginal dB shadowing.
    Gauss-Hermite weighted quadrature: mean BER, mean conditional PER and BER exceedance.
    """
    ref=np.atleast_1d(ref_ebn0_db).astype(float)
    if n<4:raise ValueError('quadrature nodes too few')
    pi=stationary(np.array(cfg['posture_transition'],float))
    means=np.asarray(cfg['posture_mean_loss_db'],float)
    sigma=float(cfg['shadow_sigma_db'])
    nodes,weights=hermgauss(n);weights=weights/np.sqrt(np.pi)
    shadow=np.sqrt(2)*sigma*nodes
    bystate_ber=[];bystate_per=[]
    for mu in means:
        gamma=ref[:,None]-mu-shadow[None,:]
        pb=ideal_ber(gamma)
        bystate_ber.append(pb@weights)
        bystate_per.append(ideal_per(pb,bits)@weights)
    state_b=np.array(bystate_ber).T
    state_p=np.array(bystate_per).T
    return dict(ber=state_b@pi,per=state_p@pi,ber_by_state=state_b,per_by_state=state_p,pi=pi)

def physical_reference_ebn0(cfg):
    rx,sens,noise=baseline(cfg)
    b=cfg['budget']
    B=float(b['equivalent_noise_bandwidth_hz']); Rb=float(b['reference_bit_rate_bps'])
    return rx-noise+10*np.log10(B/Rb),rx,noise,sens

def ci_t(v):
    x=np.asarray(v,float);n=len(x)
    if n<2:return (np.nan,np.nan)
    d=student_t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)
    return (float(x.mean()-d),float(x.mean()+d))

def calculate_trajectory(cfg,n_runs=400,seed=20261113,bits=256):
    # Generate independent trajectories of the time-correlated channel model.
    summary,fractions,complete,threshold,states,rx=simulate(cfg,n_runs,seed)
    _,_,noise=baseline(cfg)
    B=cfg['budget']['equivalent_noise_bandwidth_hz'];Rb=cfg['budget']['reference_bit_rate_bps']
    ebn0=rx.astype(np.float64)-noise+10*np.log10(B/Rb)
    pb=ideal_ber(ebn0); per=ideal_per(pb,bits)
    traj_b=pb.mean(axis=1);traj_p=per.mean(axis=1)
    # A separate event from receiver sensitivity crossing: ideal BER above target.
    threshold_b=cfg['budget'].get('target_ideal_bfsk_ber',1e-3)
    bad=pb>threshold_b
    episodes,censored=all_episode_lengths(bad)
    return dict(summary=summary, ebn0=ebn0, pb=pb, per=per,rx=rx,states=states,
        bit_error_prediction_mean=float(traj_b.mean()),mean_ber_ci95_t=ci_t(traj_b),
        packet_error_prediction_mean=float(traj_p.mean()),mean_per_ci95_t=ci_t(traj_p),
        probability_ideal_ber_above_target=float(bad.mean()),
        probability_below_hardware_sensitivity=float(threshold.mean()),
        mean_complete_ber_exceedance_s=(float(episodes.mean()*cfg['dt_seconds']) if len(episodes) else None),
        ber_exceedance_episodes=censored)

def save_csv(path,rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def main(args=None):
    a=argparse.ArgumentParser();a.add_argument('--config',default=str(ROOT.parents[1]/'config'/'cycling_reference.json'));a.add_argument('--out',default=str(ROOT.parents[1]/'results'/ROOT.name));a.add_argument('--quick',action='store_true');ns=a.parse_args(args)
    cfg=json.loads(Path(ns.config).read_text())['configuration'];out=Path(ns.out);out.mkdir(parents=True,exist_ok=True)
    L=256;ref,rx0,noise,sens=physical_reference_ebn0(cfg)
    x=np.arange(-5.,46.,1.)
    gh=moments_gh(x,cfg,n=140,bits=L)
    gh2=moments_gh(x,cfg,n=180,bits=L)
    gh_error=float(np.max(abs(gh['ber']-gh2['ber'])))
    save_csv(out/'ber_curves.csv',[dict(reference_ebn0_db=float(g),reference_snr_db=float(g-10*np.log10(cfg['budget']['equivalent_noise_bandwidth_hz']/cfg['budget']['reference_bit_rate_bps'])),ideal_no_shadow_ber=float(ideal_ber(g)),mean_ber_ideal_bfsk=float(gh['ber'][j]),mean_conditional_per_256bits=float(gh['per'][j]),favorable_state_ber=float(gh['ber_by_state'][j,0]),partial_state_ber=float(gh['ber_by_state'][j,1]),strong_state_ber=float(gh['ber_by_state'][j,2])) for j,g in enumerate(x)])
    nsim=80 if ns.quick else 400
    result=calculate_trajectory(cfg,n_runs=nsim,seed=20261113,bits=L)
    main_anal=moments_gh([ref],cfg,n=180,bits=L)
    rows=[]
    for n in ([30,80] if ns.quick else [40,100,200,400]):
        for seed in ([20261113,1771] if ns.quick else [20261113,1771,87821]):
            r=calculate_trajectory(cfg,n_runs=n,seed=seed,bits=L)
            rows.append(dict(runs=n,seed=seed,mean_ber=r['bit_error_prediction_mean'],ci95_low=r['mean_ber_ci95_t'][0],ci95_high=r['mean_ber_ci95_t'][1],mean_conditional_per=r['packet_error_prediction_mean'],ideal_ber_exceedance_fraction=r['probability_ideal_ber_above_target'],power_below_sensitivity_fraction=r['probability_below_hardware_sensitivity']))
    save_csv(out/'ber_convergence.csv',rows)
    sensitivities=[]
    for label,modify in [('ref',None),('tx_-12',('budget','tx_power_dbm',-12.)),('tx_0',('budget','tx_power_dbm',0.)),('distance_0.6',('distance_m',.6)),('distance_1.0',('distance_m',1.0)),('distance_1.6',('distance_m',1.6)),('sigma_2',('shadow_sigma_db',2.)),('sigma_6',('shadow_sigma_db',6.)),('rho_0.2',('shadow_rho',.2)),('rho_0.97',('shadow_rho',.97)),('loss_half',('posture_mean_loss_db',[0.,5.,10.])),('loss_onehalf',('posture_mean_loss_db',[0.,15.,30.])),('NF_4',('budget','receiver_noise_figure_db',4.)),('NF_10',('budget','receiver_noise_figure_db',10.))]:
        from copy import deepcopy
        c=deepcopy(cfg)
        if modify is not None:
            if modify[0]=='budget':c['budget'][modify[1]]=modify[2]
            else:c[modify[0]]=modify[1]
        refg,_,_,_=physical_reference_ebn0(c)
        th=moments_gh([refg],c,n=180,bits=L)
        mc=calculate_trajectory(c,n_runs=(45 if ns.quick else 100),seed=1771,bits=L)
        sensitivities.append(dict(case=label,reference_ebn0_db=float(refg),analytical_mean_ber=float(th['ber'][0]),simulated_mean_ber=mc['bit_error_prediction_mean'],analytical_mean_per_256bits=float(th['per'][0]),simulated_mean_per_256bits=mc['packet_error_prediction_mean'],ber_exceedance_fraction=mc['probability_ideal_ber_above_target'],sensitivity_outage_fraction=mc['probability_below_hardware_sensitivity']))
    save_csv(out/'ber_sensitivity.csv',sensitivities)
    # Independent AWGN decision Monte Carlo (normalized binary decision statistic) and independent Gaussian-dB posture mixtures.
    rng=np.random.default_rng(8123); validation=[]
    for g in [0.,3.,6.,9.]:
        N=350000 if not ns.quick else 70000
        # event Z > sqrt(gamma), Z ~ N(0,1); independent draw per bit
        err=int(np.count_nonzero(rng.standard_normal(N)>np.sqrt(10**(g/10))))
        pb=float(ideal_ber(g)); observed=err/N
        se=math.sqrt(max(pb*(1-pb)/N,1/N**2))
        validation.append(dict(ebn0_db=g,theoretical_ber=pb,independent_decision_errors=err,bits=N,montecarlo_ber=observed,z_diff=(observed-pb)/se))
    save_csv(out/'awgn_detector_check.csv',validation)
    # State-static independent Monte Carlo control (not temporal) for mean BER/PER
    rng=np.random.default_rng(222);pi=stationary(cfg['posture_transition'])
    N=600000 if not ns.quick else 120000
    s=rng.choice(3,size=N,p=pi)
    z=rng.normal(0,cfg['shadow_sigma_db'],size=N)
    gamma=ref-np.asarray(cfg['posture_mean_loss_db'])[s]-z
    ber_i=ideal_ber(gamma)
    independent=float(ber_i.mean()); independent_per=float(ideal_per(ber_i,L).mean())
    # Plot axes reference Eb/N0 and SNR have same numerical values ONLY because B_eq=Rb in reference.
    fig,ax=plt.subplots(figsize=(8.4,5.1))
    for y,label in [(ideal_ber(x),'AWGN without body losses'),(gh['ber'],'Mean: posture + correlated shadowing (stationary)'),(gh['ber_by_state'][:,2],'Severe posture (conditional mean)')]:
        ax.semilogy(x,np.maximum(y,1e-14),label=label,lw=1.8)
    ax.axvline(ref,ls=':',color='black',label='Reference mean-link budget')
    ax.set(xlabel=r'Reference $E_b/N_0$ before body loss (dB)',ylabel='Expected ideal coherent BFSK BER',ylim=(1e-12,1),title='Synthetic cycling link: analytically averaged ideal BFSK BER')
    ax.grid(alpha=.25,which='both');ax.legend(fontsize=8)
    delta=10*np.log10(cfg['budget']['equivalent_noise_bandwidth_hz']/cfg['budget']['reference_bit_rate_bps'])
    top=ax.secondary_xaxis('top',functions=(lambda e:e-delta,lambda s:s+delta))
    top.set_xlabel('Reference SNR (dB), using stated equivalent noise bandwidth')
    fig.tight_layout();fig.savefig(out/'cycling_ber_diagnostic.png',dpi=175);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.4))
    axs[0].plot(np.arange(450)*cfg['dt_seconds'],result['ebn0'][0,:450],lw=.9)
    axs[0].set(xlabel='Synthetic time (s)',ylabel=r'Instantaneous ideal $E_b/N_0$ (dB)',title='Temporal cycling channel (one trajectory)')
    axs[1].semilogy(np.arange(450)*cfg['dt_seconds'],np.maximum(result['pb'][0,:450],1e-16),lw=.9,label='Ideal conditional BER')
    axs[1].axhline(1e-3,color='black',ls='--',label='Illustrative BER threshold')
    axs[1].set(xlabel='Synthetic time (s)',ylabel='Conditional BER',title='Non-BLE reference receiver',ylim=(1e-16,1))
    axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'ber_temporal_posturas_5_6.png',dpi=175);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.4))
    axs[0].semilogy(x,np.maximum(gh['ber'],1e-16),label='E[conditional BER]')
    axs[0].semilogy(x,np.maximum(gh['per'],1e-16),label='E[conditional PER], 256 independent bits')
    axs[0].set(xlabel=r'Reference $E_b/N_0$ before body loss (dB)',ylabel='Conditional-error expectation',title='Idealized packet calculation',ylim=(1e-14,1))
    axs[0].legend(fontsize=8);axs[0].grid(alpha=.25,which='both')
    rr=[r for r in sensitivities if r['case'] in ['ref','rho_0.2','rho_0.97','loss_half','loss_onehalf','NF_4','NF_10']]
    axs[1].barh([r['case'] for r in rr],[max(r['analytical_mean_ber'],1e-15) for r in rr])
    axs[1].set_xscale('log');axs[1].set(xlabel='Analytical mean ideal BER',title='Sensitivity; assumed parameters')
    fig.tight_layout();fig.savefig(out/'cycling_per_sensitivity_diagnostic.png',dpi=175);plt.close(fig)
    report=dict(source='Shared synthetic body-channel model',ideal_modulation='Orthogonal coherent BFSK in AWGN, NOT BLE GFSK',channel='Markov posture + lognormal-dB AR(1) temporal shadowing',reference_ebn0_db=ref,reference_snr_db=float(rx0-noise),rx_unshadowed_dbm=rx0,noise_dbm=noise,receiver_hardware_sensitivity_dbm=sens,equivalent_noise_bandwidth_hz=cfg['budget']['equivalent_noise_bandwidth_hz'],reference_bit_rate_bps=cfg['budget']['reference_bit_rate_bps'],analytical_ber=float(main_anal['ber'][0]),temporal_predicted_ber=result['bit_error_prediction_mean'],temporal_ber_ci95=result['mean_ber_ci95_t'],independent_mixture_ber=independent,analytical_conditional_PER_256bits=float(main_anal['per'][0]),temporal_conditional_PER_256bits=result['packet_error_prediction_mean'],independent_mixture_conditional_PER_256bits=independent_per,ber_exceedance_time_fraction=result['probability_ideal_ber_above_target'],receiver_sensitivity_crossing_fraction=result['probability_below_hardware_sensitivity'],ber_exceedance_episodes=result['ber_exceedance_episodes'],mean_complete_ber_exceedance_s=result['mean_complete_ber_exceedance_s'],GH_quadrature_diff_max_abs=gh_error,AWGN_decision_validation=validation,n_runs=nsim,steps=cfg['n_steps'],packet_length_bits=L,per_approximation='E[1-(1-Pb(t))^256] conditional independent errors given quasi-static Eb/N0; no coding/CRC/hopping/retries',not_modeled=['BLE GFSK PHY','fast fading','cochannel interference','measured cyclist channel','antenna polarization dynamics','packet scheduling','hopping','CRC','coding','retransmission','MAC','temperature drift'],environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    (out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({k:report[k] for k in ['reference_ebn0_db','analytical_ber','temporal_predicted_ber','independent_mixture_ber','analytical_conditional_PER_256bits','ber_exceedance_time_fraction','receiver_sensitivity_crossing_fraction','GH_quadrature_diff_max_abs']},indent=2))

if __name__=='__main__':main()
