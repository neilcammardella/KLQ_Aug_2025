"""
Compute the 'nature' component of the controlled model, T(x,s')
For event-triggered sampling, nature is deterministic
T_1: for s' = 1
T_0: for s' = 0
"""

import os
import parameters as p
import numpy as np

def nature():    
    
    row_1 = np.c_[1, np.zeros((1,p.bins-2))]
    coll = np.zeros((p.bins,1))
    T_1 = np.c_[np.r_[row_1, np.eye(p.bins-1)], coll]
    row_0 = np.c_[np.zeros((1,p.bins-2)), 1]
    T_0 = np.c_[coll, np.r_[np.eye(p.bins-1), row_0]]
    

    check_T_1 = np.sum(T_1, axis = 1)
    if not np.isclose(check_T_1, 1).all():
        print ('T_1 Error')
        
    check_T_0 = np.sum(T_0, axis = 1)
    if not np.isclose(check_T_0, 1).all():
        print ('T_0 Error')
        
    np.savetxt(os.path.join(os.getcwd(), "misc", "T_1.csv"), T_1, delimiter=",", fmt='%.1g')
    np.savetxt(os.path.join(os.getcwd(), "misc", "T_0.csv"), T_0, delimiter=",", fmt='%.1g')

    return T_1, T_0