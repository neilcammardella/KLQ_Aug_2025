"""
Create basis functions for the transform
"""

import parameters as p
import numpy as np
import math
import matplotlib.pyplot as plt


#%%
def transform_functions(ref):
    #%% For the tracking-error penalty
    
    if p.transform_choice == 'gauss':
    
        transform_track = np.zeros((int(p.N_track),p.K))
        width = 100
        transform_track[0] = np.exp(-(1/width)*(np.linspace(0,p.K-1,p.K))**2)
        for n in range(1,int(p.N_track)):     
            ctr = round(n*(p.K-1)/(int(p.N_track)-1))
            transform_track[n] = np.exp(-(1/width)*(np.linspace(0,p.K-1,p.K)-ctr)**2)
            
    elif p.transform_choice == 'fl_gauss':
        
        m = 20
        ts = np.zeros(int(p.N_track))
        delta_ts = np.zeros(int(p.N_track))
    
        epsy = (p.K-int(p.N_track))/(int(p.N_track)**m)
        
        for i in range(1,int(p.N_track)):
            delta_ts[i-1] = 1 + epsy*(i**m) - epsy*((i-1)**m)
            delta_ts[i-1] = np.floor(delta_ts[i-1])  
            ts[i] = ts[i-1] + delta_ts[i-1]
            
        delta_ts[int(p.N_track)-1] = 1 + epsy*(int(p.N_track)**m) - epsy*((int(p.N_track)-1)**m)
        delta_ts[int(p.N_track)-1] = np.floor(delta_ts[int(p.N_track)-1])
            
        plt.figure()
        ax1 = plt.subplot(211)
        ax1.set_title('t_k as a function of k')
        ax1.plot(ts, label = 't_k')
        ax1.plot(np.linspace(0,int(p.N_track)-1, int(p.N_track)), label='k')
        ax1.legend()
        ax2 = plt.subplot(212)
        ax2.plot(delta_ts)
        ax2.set_title('t_k - t_{k-1} as a function of k')
        plt.tight_layout()
        
        transform_track = np.zeros((int(p.N_track),p.K))
        transform_track[0] = np.zeros(int(p.K))
        transform_track[0,0] = 1
        for n in range(1,int(p.N_track)):     
            ctr = ts[n]
            if delta_ts[n] == 1:
                transform_track[n] = np.zeros(int(p.K))
                transform_track[n,n] = 1
            else:
                transform_track[n] = np.exp(-(1/delta_ts[n]**2)*(np.linspace(0,p.K-1,p.K)-ctr)**2)
    
    elif p.transform_choice == 'haar':
        transform_track = np.array([[1.0,1.0],[1.0,-1.0]])
        iter = int(math.log(p.K,2))
        for i in range (1,iter):            
#            z_top = np.kron(transform_track,np.array([1.0,1.0]))
#            z_bottom = np.kron(np.eye(2**i),np.array([1.0,-1.0]))
            transform_track = np.concatenate((np.kron(transform_track,np.array([1.0,1.0])),np.kron(np.eye(2**i),np.array([1.0,-1.0]))))
        transform_track = transform_track[0:int(p.N_track),:]    

    elif p.transform_choice == 'degenerate':
        transform_track = np.eye(int(p.N_track))

    else:    
        transform_track = np.ones((int(p.N_track),p.K))
        omega = 2*np.pi/p.K
        k=1
        for n in range(1,int(p.N_track)-1,2):     
            transform_track[n] = (np.sin((k)*omega*np.linspace(0,p.K-1,p.K)))
            transform_track[n+1] = (np.cos((k)*omega*np.linspace(0,p.K-1,p.K)))
            k=k+1
    
#%% Gram-Schmidt Orthonormalization
    
    onz_temp = transform_track
    onz_tfm_track = np.zeros((int(p.N_track),p.K))
    ON_test = 2 * np.eye(int(p.N_track))
    i=0
    while np.any(np.abs(ON_test - np.eye(int(p.N_track))) > 1e-5):
     
        onz_tfm_track[0] = onz_temp[0]/np.sqrt(np.dot(onz_temp[0],onz_temp[0]))
        for n in range(1,int(p.N_track)):
            onz_tfm_track[n] = onz_temp[n]
            for k in range(0,n):
                onz_tfm_track[n] = onz_tfm_track[n] - (np.dot(onz_tfm_track[n], onz_tfm_track[k])/np.dot(onz_tfm_track[k], onz_tfm_track[k]))*onz_tfm_track[k]
            onz_tfm_track[n] = onz_tfm_track[n]/np.sqrt(np.dot(onz_tfm_track[n], onz_tfm_track[n]))
          
        ON_test = onz_tfm_track @ np.transpose(onz_tfm_track)
        onz_temp = onz_tfm_track
        i=i+1
        print('Orthnz #', i)
    
    ref_transform = np.transpose(onz_tfm_track) @ np.linalg.inv(ON_test) @ onz_tfm_track @ ref


     #%% For the ramping penalty

    if p.ramp == 1:
        transform_rmp = -np.diff(np.c_[onz_tfm_track, np.zeros((p.N_ramp,1))], axis=1)
        transform_mtx = np.r_[onz_tfm_track, transform_rmp]
    else:
        transform_mtx = onz_tfm_track

    #%% Plots
     
    # plt.figure()    
    # ax1 = plt.subplot(211)
    # ax1.spines['right'].set_visible(False)
    # ax1.spines['top'].set_visible(False)    
    # ax1.set_xticklabels([])
    # ax1.set_xticks([])    
    # ax1.tick_params(labelsize = 15)
    # ax1.set_title('Transform Functions', fontsize=20)
    # ax1.plot(np.transpose(transform_track[[0,1,5,10], :]))
    # # ax1.set_ylim([-0.1, 1.1])    
    
    # ax2 = plt.subplot(212)
    # ax2.spines['right'].set_visible(False)
    # ax2.spines['top'].set_visible(False)
    # ax2.set_xticklabels([])
    # ax2.set_xticks([])
    # ax2.tick_params(labelsize = 15)
    # ax2.set_title('Orthonormalized Transform Functions', fontsize=20)
    # ax2.plot(np.transpose(transform_mtx[[0,1,5,10], :]))
    # # ax2.plot(np.transpose(transform_mtx[0,:]))
    # # ax2.set_ylim([-0.1, 1.1])
    # ax2.set_xlabel('Time-horizon $K$', fontsize=15)
    # plt.tight_layout()

    #%%

    return transform_mtx, ref_transform, ON_test

