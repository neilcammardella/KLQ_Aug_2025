"""
Compute nominal power consumptions, in kW
By nominal, we mean under P^0, e.g., lambda = 0
"""

import os
import parameters as p
import numpy as np
import matplotlib.pyplot as plt
# use LaTeX fonts in the plot
# plt.rc('text', usetex=True)
# plt.rc('font', family='serif')

# Configure Matplotlib to use LaTeX
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Computer Modern']

#%%
def nominal_power(P_nom_small):
    
    #%%
    
    Y_small = np.ravel([np.abs(p.p_rated)*np.ones(p.bins), np.zeros(p.bins)])
        
    # Average power from 'nominal' behavior - small state
    eigenValues, eigenVectors = np.linalg.eig(np.transpose(P_nom_small))
    idx = eigenValues.argsort()[::-1]   
    eigenValues_sort = eigenValues[idx]
    eigenVectors_sort = eigenVectors[:,idx]
    pi_nom_small = np.real(eigenVectors_sort[:,0]/np.sum(eigenVectors_sort[:,0]))
    p_avg_nom_small = pi_nom_small @ Y_small
    
    #%% Sample Power trajectory        
    U = np.r_[p.p_rated*np.ones(p.bins), np.zeros(p.bins)]
    temp_fcn = np.ravel([p.theta_vec, p.theta_vec])
    nu_0 = np.zeros(2*p.bins)
    nu_0[10]=1
    p_t = np.zeros(p.N_track)
    temp_t = np.zeros(p.N_track)
    p_t[0] = nu_0 @ U
    temp_t[0] = nu_0 @ temp_fcn
    state = int(np.argwhere(nu_0==1))
    t_on = 0
    t_off = 0
    
        
    for i in range(0, p.N_track):
        # marginal at time i+1
        nu = np.random.multinomial(1, P_nom_small[state,:])
        # index of state at time i+1
        state_plus = int(np.argwhere(nu==1))
        p_t[i] = nu @ U
        temp_t[i] = nu @ temp_fcn
        state = state_plus
    
    
    # # Verify avg on & off times, plot
    # t_on = np.count_nonzero(p_t)
    # t_off = (p.N_track - np.count_nonzero(p_t))
    # print('Calc & Exp on percent: {:.3f}, {:.3f}'.format(p.T_plus / (p.T_plus + p.T_minus), t_on / p.N_track))
    # print('Calc & Exp off percent: {:.3f}, {:.3f}'.format(p.T_minus / (p.T_plus + p.T_minus), t_off / p.N_track))
        
    # fig, ax1 = plt.subplots()
    # plt.title('Sample Nominal State Evolution')
    # color = 'tab:red'
    # ax1.set_xlabel('Time')
    # ax1.set_ylabel('kW', color=color)
    # ax1.plot(np.abs(p_t), color=color)
    # ax1.tick_params(axis='y', labelcolor=color)
    # ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis
    # color = 'tab:blue'
    # ax2.set_ylabel(r'$^\circ$C', color=color)  # we already handled the x-label with ax1
    # ax2.plot(temp_t, color=color)
    # ax2.tick_params(axis='y', labelcolor=color)
    # # fig.tight_layout()  # otherwise the right y-label is slightly clipped
    # fig.savefig(os.path.join("Figures", "nom_traj.pdf"), format='pdf')

    #%%
    return p_avg_nom_small, pi_nom_small