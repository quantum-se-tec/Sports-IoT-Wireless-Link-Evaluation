#!/usr/bin/env python3
"""Synthetic body-channel model with Markov posture states and AR(1) shadowing.

All generated estimates are conditional on assumed parameters, not measured cycling
or observed BLE packet performance. Do not confuse threshold crossings with BER/PER.
"""
from __future__ import annotations
import copy, csv, json, math, platform, argparse
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm, beta, t as t_dist
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def stationary(P):
    P=np.asarray(P,float)
    if P.shape!=(3,3) or np.any(~np.isfinite(P)) or np.any(P<0) or not np.allclose(P.sum(1),1):
        raise ValueError('Invalid transition matrix')
    A=np.eye(3)-P.T
    A[-1,:]=1.
    b=np.array([0.,0.,1.])
    pi=np.linalg.solve(A,b)
    if np.any(pi < -1e-10) or not np.isclose(pi.sum(),1):
        raise ValueError('Invalid stationary distribution')
    return pi


def baseline(config):
    b=config['budget'];d=config['distance_m'];c=299792458.
    pl0=20*np.log10(4*np.pi*b['d0_m']*b['frequency_hz']/c)
    pl=pl0+10*b['path_loss_exponent']*np.log10(d/b['d0_m'])
    rx=b['tx_power_dbm']+b['tx_antenna_gain_dbi']+b['rx_antenna_gain_dbi']-b['extra_hardware_loss_db']-pl
    sens=b['reference_ble_le1m_sensitivity_dbm']
    k=1.380649e-23
    noise_dbm=10*np.log10(k*b['thermal_temperature_k']*b['equivalent_noise_bandwidth_hz']/1e-3)+b['receiver_noise_figure_db']
    return float(rx),float(sens),float(noise_dbm)


def analytical_outage(config):
    P=np.array(config['posture_transition'],float); pi=stationary(P)
    means=np.array(config['posture_mean_loss_db'],float); sig=float(config['shadow_sigma_db'])
    rx,sens,_=baseline(config)
    margin=rx-sens
    if sig==0:
        by_state=np.array([float(m>margin) for m in means])
    else:
        by_state=norm.sf((margin-means)/sig)
    return float(pi@by_state),pi,by_state


def wilson(k,n,alpha=.05):
    if not 0<=k<=n or n<1: raise ValueError('invalid binomial data')
    from scipy.stats import norm as N
    z=N.ppf(1-alpha/2); p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,center-radius),min(1.,center+radius)


def clopper_pearson(k,n,alpha=.05):
    if not 0<=k<=n or n<1: raise ValueError('invalid binomial data')
    lo=0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1))
    hi=1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))
    return lo,hi


def mean_t_ci(v,alpha=.05):
    v=np.asarray(v,float);n=len(v)
    if n<2: return [float('nan'),float('nan')]
    mean=v.mean(); sd=v.std(ddof=1)
    q=t_dist.ppf(1-alpha/2,n-1)
    return [float(max(0.,mean-q*sd/np.sqrt(n))),float(min(1.,mean+q*sd/np.sqrt(n)))]


def bootstrap_ci(v,seed=87654,B=1600,alpha=.05):
    v=np.asarray(v,float);rng=np.random.default_rng(seed)
    if len(v)<2: return [float('nan')]*2
    # independent trajectories are the resampling unit
    sums=np.empty(B)
    for i in range(B):
        sums[i]=rng.choice(v,len(v),replace=True).mean()
    return [float(x) for x in np.quantile(sums,[alpha/2,1-alpha/2])]


def all_episode_lengths(mask):
    """Lengths of complete below-threshold runs, with boundary-censored counts.
    Shape is (n_runs,n_steps); never concatenate independent trajectories.
    """
    mask=np.asarray(mask,bool)
    if mask.ndim!=2:raise ValueError('mask must be 2d')
    complete=[];left=0;right=0;both=0;total=0
    for x in mask:
        padded=np.r_[False,x,False].astype(np.int8)
        start=np.flatnonzero(np.diff(padded)==1)
        end=np.flatnonzero(np.diff(padded)==-1)
        total+=len(start)
        for a,b in zip(start,end):
            if a==0 and b==len(x): both+=1
            elif a==0: left+=1
            elif b==len(x):right+=1
            else: complete.append(int(b-a))
    return np.array(complete,dtype=int),dict(total_episodes=int(total),left_censored=left,right_censored=right,both_censored=both,
                                           complete_episodes=len(complete))


def simulate(c, n_runs, seed, steps=None):
    """Independent implementation: fully vectorized in runs, with time recursion.
    Synthetic Markov posture and AR(1) shadowing realization generator.
    """
    P=np.asarray(c['posture_transition'],float)
    means=np.asarray(c['posture_mean_loss_db'],float)
    pi=stationary(P)
    steps=int(steps or c['n_steps']);burn=int(c['burn_in_steps']);total=steps+burn
    sig=float(c['shadow_sigma_db']);rho=float(c['shadow_rho'])
    rng=np.random.default_rng(seed)
    n_runs=int(n_runs)
    state=rng.choice(3,size=n_runs,p=pi)
    z=rng.normal(0,sig,size=n_runs)
    outages=np.empty((n_runs,steps),bool)
    states=np.empty((n_runs,steps),np.int8)
    residuals=np.empty((n_runs,steps),np.float32)
    received=np.empty((n_runs,steps),np.float32)
    rx0,sens,noise=baseline(c)
    for j in range(total):
        u=rng.random(n_runs)
        state=np.sum(u[:,None] >= np.cumsum(P[state],axis=1),axis=1).astype(np.int8)
        z=rho*z+sig*np.sqrt(1-rho*rho)*rng.normal(size=n_runs)
        if j>=burn:
            k=j-burn
            states[:,k]=state
            residuals[:,k]=z
            received[:,k]=rx0-means[state]-z
            outages[:,k]=received[:,k] < sens
    fractions=outages.mean(axis=1)
    counts=outages.sum(axis=1)
    complete,censor=all_episode_lengths(outages)
    summary=dict(n_runs=n_runs,n_steps=steps,seed=int(seed),time_step_s=float(c['dt_seconds']),
        outage_fraction=float(fractions.mean()),outage_mean_ci95_t=mean_t_ci(fractions),
        outage_mean_ci95_bootstrap=bootstrap_ci(fractions,seed=seed+1234),
        trajectory_any_outage_rate=float(np.mean(counts>0)),trajectory_any_outage_count=int((counts>0).sum()),
        trajectory_any_outage_ci95_wilson=wilson(int((counts>0).sum()),n_runs),
        trajectory_any_outage_ci95_clopper_pearson=clopper_pearson(int((counts>0).sum()),n_runs),
        total_outage_samples=int(outages.sum()),total_samples=int(outages.size),
        mean_received_dbm=float(received.mean()),mean_margin_db=float(received.mean()-sens),
        empirical_posture=[float(np.mean(states==i)) for i in range(3)],
        stationary_posture=[float(x) for x in pi],
        empirical_residual_lag1=float(np.corrcoef(residuals[:,:-1].ravel(),residuals[:,1:].ravel())[0,1]),
        episode_counts=censor,
        complete_episode_mean_s=(float(complete.mean()*c['dt_seconds']) if len(complete)>0 else None),
        complete_episode_median_s=(float(np.median(complete)*c['dt_seconds']) if len(complete)>0 else None),
        complete_episode_p90_s=(float(np.quantile(complete,.9)*c['dt_seconds']) if len(complete)>0 else None),
        complete_episode_max_s=(float(complete.max()*c['dt_seconds']) if len(complete)>0 else None),
        analytical_outage=analytical_outage(c)[0],
        rx_reference_dbm=rx0,receiver_sensitivity_dbm=sens,noise_floor_dbm=noise)
    return summary, fractions, complete, outages, states, received


