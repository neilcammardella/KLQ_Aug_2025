"""
Determine the 'nurture' component of the model, phi_k(u|s)
"""

import os
import parameters as p
import numpy as np
import matplotlib.pyplot as plt


#%%
def nurture(T_1, T_0):
    #%% Create CDFs       
    
    # for i in range(0, 0):
    #     print('Heating ' + p.load_name)
    
    #     F_plus = 1 - p.rho * np.maximum(p.theta_high - p.theta_vec, 0)**p.eta
    #     F_minus = p.rho * np.maximum(p.theta_vec - p.theta_low, 0)**p.eta
    #     F_plus[0] = 0
    #     F_minus[-1] = 1
                    
    #     with np.errstate(divide='ignore', invalid='ignore'):
        
    #         # phi(0|1)
    #         F_minus_theta_prime = np.tile(F_minus, (p.bins, 1))
    #         F_minus_theta = np.transpose(F_minus_theta_prime)
    #         temp_01 = np.maximum(F_minus_theta_prime - F_minus_theta, 0) / (1-F_minus_theta)
    #         phi_0_1_small = np.nan_to_num(temp_01,  copy=True, nan=1.0)
            
    #         # phi(1|1)
    #         phi_1_1_small = 1 - phi_0_1_small
            
    #         # phi(1|0)
    #         F_plus_theta_prime = np.tile(F_plus, (p.bins, 1))
    #         F_plus_theta = np.transpose(F_plus_theta_prime)
    #         temp_10 = np.maximum(F_plus_theta - F_plus_theta_prime, 0) / F_plus_theta
    #         phi_1_0_small = np.nan_to_num(temp_10,  copy=True, nan=1.0)

    #         # phi(0|0)
    #         phi_0_0_small = 1 - phi_1_0_small

                
    #     # phi for the new 'expanded' state
    #     temp2 = np.repeat(np.eye(p.bins), p.bins, axis=0)
    #     temp3 = np.tile(temp2, p.bins)
        
    #     temp_11 = np.repeat(np.repeat(phi_1_1_small, p.bins, axis = 0), p.bins, axis = 1)
    #     temp_01 = np.repeat(np.repeat(phi_0_1_small, p.bins, axis = 0), p.bins, axis = 1)
    #     temp_10 = np.repeat(np.repeat(phi_1_0_small, p.bins, axis = 0), p.bins, axis = 1)
    #     temp_00 = np.repeat(np.repeat(phi_0_0_small, p.bins, axis = 0), p.bins, axis = 1)
        
    #     phi_1_1 = np.c_[np.r_[temp3 * temp_11, temp3 * temp_11],
    #                     np.r_[np.zeros((p.bins*p.bins, p.bins*p.bins)), np.zeros((p.bins*p.bins, p.bins*p.bins))]]
        
    #     phi_0_1 = np.c_[np.r_[temp3 * temp_01, temp3 * temp_01],
    #                     np.r_[np.zeros((p.bins*p.bins, p.bins*p.bins)), np.zeros((p.bins*p.bins, p.bins*p.bins))]]
        
    #     phi_1_0 = np.c_[np.r_[np.zeros((p.bins*p.bins, p.bins*p.bins)), np.zeros((p.bins*p.bins, p.bins*p.bins))],
    #                     np.r_[temp3 * temp_10, temp3 * temp_10]]        
        
    #     phi_0_0 = np.c_[np.r_[np.zeros((p.bins*p.bins, p.bins*p.bins)), np.zeros((p.bins*p.bins, p.bins*p.bins))],
    #                     np.r_[temp3 * temp_00, temp3 * temp_00]]

    #     phi_11_small.append(phi_1_1_small)
    #     phi_01_small.append(phi_0_1_small)
    #     phi_10_small.append(phi_1_0_small)
    #     phi_00_small.append(phi_0_0_small)
    #     phi_11.append(phi_1_1)
    #     phi_01.append(phi_0_1)
    #     phi_10.append(phi_1_0)
    #     phi_00.append(phi_0_0)
    #     F_p.append(F_plus)
    #     F_m.append(F_minus)
    
    for i in range(1, 2):
        print('Cooling ' + p.load_name)

        F_minus = 1 - p.rho * np.maximum(p.theta_high - p.theta_vec, 0)**p.eta
        F_plus = p.rho * np.maximum(p.theta_vec - p.theta_low, 0)**p.eta
        F_minus[0] = 0
        F_plus[-1] = 1
        
        with np.errstate(divide='ignore', invalid='ignore'):
        
            # phi(0|1)
            F_minus_prime = np.concatenate((F_minus[0:1], F_minus[:-1]))
            temp_01 = np.maximum(F_minus - F_minus_prime, 0) / F_minus
            phi_01_small = np.nan_to_num(temp_01.reshape(-1, 1),  copy=True, nan=1.0)
            
            # phi(1|1)
            phi_11_small = 1 - phi_01_small
            
            # phi(1|0)
            F_plus_prime = np.concatenate((F_plus[1:], F_plus[-1:]))
            temp_10 = np.maximum(F_plus_prime - F_plus, 0) / (1 - F_plus)
            phi_10_small = np.nan_to_num(temp_10.reshape(-1, 1),  copy=True, nan=1.0)

            # phi(0|0)
            phi_00_small = 1 - phi_10_small
                

        F_p = F_plus
        F_m = F_minus
        
        P_nom_small = np.r_[np.c_[T_1 * phi_11_small, T_1 * phi_01_small],
                             np.c_[T_0 * phi_10_small, T_0 * phi_00_small]]
                        
        check_tr_mtx = np.sum(P_nom_small, axis = 1)
        if not np.isclose(check_tr_mtx, 1).all():
            print ('P_0 Error')

        
    #%% Plots
    
    # CDFs
    # fig, ax = plt.subplots()
    # ax.spines['right'].set_visible(False)
    # ax.spines['top'].set_visible(False)
    # ax.tick_params(labelsize = 15)
    # ax.set_title('CDF, ' + p.load_name, fontsize=20)
    # ax.plot(p.theta_vec, F_p, label = '$F^\oplus$', linestyle = '--')
    # # ax.plot(p.theta_vec, np.ones(p.bins), 'k--')
    # # ax.plot(p.theta_vec, np.zeros(p.bins), 'k--')
    # ax.set_ylim([-0.1, 1.1])     
    # ax.set_xlabel('Temperature ($^\circ$C)', fontsize=15)
    # # ax.set_ylabel('Cumulative Distribution Function', fontsize=15)
    # ax.plot(p.theta_vec, F_m, label = '$F^\ominus$')
    # ax.legend(frameon=False, fontsize=20)
    # fig.savefig(os.path.join("Figures", "CDF.pdf"), format='pdf')
    
    
    #%%    
    return phi_11_small, phi_01_small, phi_10_small, phi_00_small, F_m, F_p, P_nom_small

