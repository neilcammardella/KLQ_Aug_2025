"""
Create the reference signal, in kW
"""

import os
import parameters as p
import numpy as np
from scipy import signal

#%%
def reference_signal(p_avg_nom):
    
#%%    
    if p.ref_choice == 'duck':
        ref = np.loadtxt(os.path.join(os.getcwd(), "misc", "duck_curve.csv"))
        coarse = int(np.size(ref)/p.K)
        ref = ref[0::coarse]
        ref = ref[0:p.K]
        # ref = ref * 1e3
        
        
    elif p.ref_choice == 'duck_June1':
        duck = np.loadtxt(os.path.join(os.getcwd(), "misc", "duck_curve_June1_2019.csv"))
        
        # x = np.linspace(0,p.K-1, p.K)
        # xp = np.linspace(0,p.K-1,288)
        # y = np.interp(x,xp,duck)
        
        y = duck[0:p.K]
        ref = y * 1e3
    
    
    elif p.ref_choice == 'sine':
        # fixed frequency ref signal, 1 cycle every kk hours
        kk = 6
        # ref = 1 + 800*np.sin(p.delta*2*np.pi/kk*np.linspace(0,p.K-1,p.K))    
        ref = 1 + 400*np.sin(p.delta*2*np.pi/kk*np.linspace(0,p.K-1,p.K))    
        # kk = 24
        # ref = 1 + 1000*np.sin(p.delta*2*np.pi/kk*np.linspace(0,p.K-1,p.K))

        ref_bar = np.mean(ref)
        ref = ref - ref_bar + p_avg_nom * p.num_loads

    
    elif p.ref_choice == 'step':
        s = 2
        ref = 1900*np.r_[np.zeros(s), np.ones(int(p.K-s))]

    
    elif p.ref_choice == 'sine_step':
        # fixed frequency ref signal, 1 cycle every kk hours
        kk = 1
        sin = 1 + 4*np.cos(p.delta*2*np.pi/kk*np.linspace(0,p.K-1,p.K))
        s = 2
        step = 2*np.r_[np.zeros(s), np.ones(int(p.K-s))]
        ref = sin + step
        # ref[0:s]=1e2
    
    elif p.ref_choice == 'triangle':
         # fixed frequency ref signal, 1 cycle every kk hours
         kk = 0.5
         ref = 10*signal.sawtooth(p.delta*2*np.pi/kk*np.linspace(0, p.K-1, p.K), 0.5)
        
    else:
        # fixed frequency ref signal, 1 cycle every kk hours
        # kk = 2
        # ref = -10 - 0.5*np.sin(p.delta*2*np.pi/kk*np.linspace(0,p.K-1,p.K))
        ref = np.zeros(p.K)

    
    # ref[:int(0.05*p.K)] = p.p_avg_phys*p.num_loads
    # ref[int(0.9*p.K):] = 0
    # ref_bar = np.mean(ref)
    # ref2 = ref - ref_bar + p_avg_nom * p.num_loads
    # ref2 = ref

    
#%%
    return ref