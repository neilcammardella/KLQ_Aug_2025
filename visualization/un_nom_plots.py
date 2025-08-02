"""
Compute sample uncontrolled and nominal power trajectories
"""

import parameters as p
import numpy as np
import random as rd
import matplotlib.pyplot as plt
# use LaTeX fonts in the plot
plt.rc('text', usetex=True)
plt.rc('font', family='serif')

#%%
def un_nom_plots(P_nom):
    
    #%%

    for i in range(1, p.num_class):
        
        # # Sample uncontrolled state evolution
        # Y_un = np.ravel([np.abs(p.p_rated)*np.ones(p.bins), np.zeros(p.bins)])
        # theta_vec_un = np.linspace(p.setpoint-p.db/2, p.setpoint + p.db/2, p.bins)
        # temp_fcn_un = np.ravel([theta_vec_un, theta_vec_un])
        # # nu are the marginal distributions
        # nu_0_un = np.zeros(2*p.bins)
        # state_un = rd.randint(0, 2*p.bins-1)
        # nu_0_un[state_un] = 1    
        # p_t_un = np.zeros(p.K)
        # temp_t_un = np.zeros(p.K)
        # p_t_un[0] = nu_0_un @ Y_un
        # temp_t_un[0] = nu_0_un @ temp_fcn_un
        
        # # Count the number of cycles
        # if p_t_un[0] == 0:
        #     on_num = 0
        #     off_num = 1
        # else:
        #     on_num = 1
        #     off_num = 0            
        
        # for t in range(1, p.K):
            
        #     # marginal at time t
        #     nu_un = np.random.multinomial(1, P_un[state_un, :])
        #     p_t_un[t] = nu_un @ Y_un
        #     temp_t_un[t] = nu_un @ temp_fcn_un
            
        #     # Count the number of cycles
        #     switch = p_t_un[t] - p_t_un[t-1]
        #     if switch > 0:
        #         on_num = on_num + 1
        #     if switch < 0:
        #         off_num = off_num + 1                

        #     # index of state at time t+1
        #     state_plus_un = int(np.argwhere(nu_un==1))            
        #     state_un = state_plus_un    
        
        # on_avg = np.count_nonzero(p_t_un) / on_num
        # off_avg = (p.K - np.count_nonzero(p_t_un)) / off_num
        
        # print(p_t_un)
        # print(on_avg, off_avg)
        # print(on_num, off_num)
        
        # # Plot sample uncontrolled state evolution
        # fig, ax1 = plt.subplots()
        # plt.title(p.load_name + ', Sample UNCONTROLLED State Evolution')
        # color = 'tab:red'
        # ax1.set_xlabel('{:.0f} Hours'.format(p.thz))
        # ax1.set_ylabel('kW', color=color)
        # ax1.plot(p_t_un, color=color)
        # ax1.tick_params(axis='y', labelcolor=color)            
        # ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis            
        # color = 'tab:blue'
        # ax2.set_ylabel('$^\circ$C', color=color)  # we already handled the x-label with ax1
        # ax2.plot(temp_t_un, color=color)
        # ax2.tick_params(axis='y', labelcolor=color)#            
        # fig.tight_layout()  # otherwise the right y-label is slightly clipped
        # plt.show()
        
        
        # Sample nominal state evolution
        Y_nom = np.ravel([np.abs(p.p_rated)*np.ones(2*p.bins*p.bins), np.zeros(2*p.bins*p.bins)])
        theta_temp = np.linspace(p.setpoint-p.db/2, p.setpoint + p.db/2, p.bins)
        theta_vec_nom = np.repeat(theta_temp, p.bins)
        temp_fcn_nom = np.ravel([theta_vec_nom, theta_vec_nom, theta_vec_nom, theta_vec_nom])
        nu_0_nom = np.zeros(4*p.bins*p.bins)
        state_nom = rd.randint(0, 4*p.bins*p.bins-1)
        nu_0_nom[state_nom]=1     
        p_t_nom = np.zeros(p.K)
        temp_t_nom = np.zeros(p.K)
        p_t_nom[0] = nu_0_nom @ Y_nom
        temp_t_nom[0] = nu_0_nom @ temp_fcn_nom
        
        # Count the number of cycles
        if p_t_nom[0] == 0:
            on_num = 0
            off_num = 1
        else:
            on_num = 1
            off_num = 0  
        
        for t in range(1, p.K):            
            # state at time t+1
            nu_nom = np.random.multinomial(1, P_nom[state_nom, :])
            p_t_nom[t] = nu_nom @ Y_nom
            temp_t_nom[t] = nu_nom @ temp_fcn_nom
            
         # Count the number of cycles
            switch = p_t_nom[t] - p_t_nom[t-1]
            if switch > 0:
                on_num = on_num + 1
            if switch < 0:
                off_num = off_num + 1
                
            # index of state at time t+1
            state_plus_nom = int(np.argwhere(nu_nom==1))
            state_nom = state_plus_nom
  
        
        on_avg = np.count_nonzero(p_t_nom) / on_num
        off_avg = (p.K - np.count_nonzero(p_t_nom)) / off_num
        
        print(p_t_nom)
        print(on_avg, off_avg)
        print(on_num, off_num)
        
        # Plot sample nominal state evolution
        fig, ax1 = plt.subplots()
        plt.title(p.load_name + ', Sample NOMINAL State Evolution')
        color = 'tab:red'
        ax1.set_xlabel('{:.0f} Hours'.format(p.thz))
        ax1.set_ylabel('kW', color=color)
        ax1.plot(p_t_nom, color=color)
        ax1.tick_params(axis='y', labelcolor=color)            
        ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis            
        color = 'tab:blue'
        ax2.set_ylabel('$^\circ$C', color=color)  # we already handled the x-label with ax1
        ax2.plot(temp_t_nom, color=color)
        ax2.tick_params(axis='y', labelcolor=color)#            
        fig.tight_layout()  # otherwise the right y-label is slightly clipped
        plt.show()

    #%%
    return
