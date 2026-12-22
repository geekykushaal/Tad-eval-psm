def point_adjust_k(y_true, y_pred, k):               
    y = np.asarray(y_true).reshape(-1).astype(int) 
    adj = np.asarray(y_pred).reshape(-1).astype(int).copy() 

    i = 0                                            
    while i < len(y):                               
        if y[i] == 1:                                
            j = i                                     
            while j < len(y) and y[j] == 1:           
                j += 1                               

            if (adj[i:j].sum() )/(j - i) * 100 > k  :    
                adj[i:j] = 1                          
            i = j                                     
        else:                                        
            i += 1                                   

    return adj  
