"""
Generate a sample power trajectory for stochastic gradient ascent
"""

import os
import parameters as p
import numpy as np
import random as rd

import matplotlib.pyplot as plt
# Configure Matplotlib to use LaTeX
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Computer Modern']



#%%
def sample_power(pi_nom, P_lambda):    
    #%%
    
    # Sample Power Trajectory
    Y = np.ravel([np.abs(p.p_rated)*np.ones(p.bins), np.zeros(p.bins)])
    temp_fcn = np.ravel([p.theta_vec, p.theta_vec])
    
    nu_0 = np.random.multinomial(1, pi_nom)
    state = int(np.argwhere(nu_0==1))
    
    p_t = np.zeros(p.K)
    temp_t = np.zeros(p.K)
    p_t[0] = nu_0 @ Y
    temp_t[0] = nu_0 @ temp_fcn

    # Was this the cause of my troubles?
    # p_t[0] = np.random.choice(Y)
    # temp_t[0] = np.random.choice(temp_fcn)

    for k in range(0, p.K-1):
        # state at time k+1
        nu = np.random.multinomial(1, P_lambda[state, :, k])
        # index of state at time k
        state_plus = int(np.argwhere(nu==1))
        p_t[k+1] = nu @ Y
        temp_t[k+1] = nu @ temp_fcn
        state = state_plus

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
    # fig.tight_layout()  # otherwise the right y-label is slightly clipped
    # fig.savefig(os.path.join("Figures", "nom_traj.pdf"), format='pdf')

    
    #%%
    return p_t
