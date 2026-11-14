import os
import sys
from fs_fp16.mdataset2 import *
import FS_SpMM

import torch
import numpy as np

# 16x1
def fs_fp16_16_1(data, epoches, dimN, partsize_t, data_path,  window, wide):

    inputInfo = dataSet_fp16(data, dimN, partsize_t, data_path, window, wide)
    
    X_prime, spmm_ms_avg  = FS_SpMM.forward_fp16_16(   
        inputInfo.row_pointers, 
        inputInfo.column_index, 
        inputInfo.degrees, 
        inputInfo.x, 
        inputInfo.num_nodes, 
        inputInfo.x.size(1), 
        inputInfo.num_nodes_ori, epoches)

    spmm_ms_avg = spmm_ms_avg.item()  # unrounded
    print(str(dimN) + '-' + data + 'tcu_16_1' + '-' +str(spmm_ms_avg))
    return spmm_ms_avg


# 8x1
def fs_fp16_8_1(data, epoches, dimN, partsize_t, data_path,  window, wide):

    inputInfo = dataSet_fp16(data, dimN, partsize_t, data_path, window, wide)
    
    X_prime, spmm_ms_avg  = FS_SpMM.forward_fp16_test(   
        inputInfo.row_pointers, 
        inputInfo.column_index, 
        inputInfo.degrees, 
        inputInfo.x, 
        inputInfo.num_nodes, 
        inputInfo.x.size(1), 
        inputInfo.num_nodes_ori, epoches, 4)
    
    spmm_ms_avg = spmm_ms_avg.item()  # unrounded
    print(str(dimN) + '-' + data + 'tcu_8_1' + '-' +str(spmm_ms_avg))
    return spmm_ms_avg

def fs_fp16_8_1_map(data, epoches, dimN, partsize_t, data_path,  window, wide):

    inputInfo = dataSet_fp16(data, dimN, partsize_t, data_path, window, wide)
    
    X_prime, spmm_ms_avg  = FS_SpMM.forward_fp16_map(   
        inputInfo.row_pointers, 
        inputInfo.column_index, 
        inputInfo.degrees, 
        inputInfo.x, 
        inputInfo.num_nodes, 
        inputInfo.x.size(1), 
        inputInfo.num_nodes_ori, epoches, 4)
    
    spmm_ms_avg = spmm_ms_avg.item()  # unrounded
    print(str(dimN) + '-' + data + 'tcu_8_1_map' + '-' +str(spmm_ms_avg))
    return spmm_ms_avg

# 8x1_balance
def fs_fp16_8_1_balance(data, epoches, dimN, partsize_t, data_path,  window, wide):

    inputInfo = dataSet_fp16_balance(data, dimN, partsize_t, data_path, window, wide)
    
    X_prime, spmm_ms_avg  = FS_SpMM.forward_fp16_balance(   
        inputInfo.row_pointers, 
        inputInfo.column_index, 
        inputInfo.degrees, 
        inputInfo.t_window_rowTensor,
        inputInfo.t_atomicTensor,
        inputInfo.x, 
        inputInfo.num_nodes, 
        inputInfo.x.size(1), 
        inputInfo.num_nodes_ori, epoches)
    
    spmm_ms_avg = spmm_ms_avg.item()  # unrounded
    print(str(dimN) + '-' + data + 'tcu_8_1_balance' + '-' +str(spmm_ms_avg))
    return spmm_ms_avg

#### --------------------------------------------------------------------------------------
# 16x1
def fs_fp16_16_1(data, epoches, dimN, partsize_t, data_path,  window, wide, nPath):

    inputInfo = dataSet_fp16(data, dimN, partsize_t, data_path, window, wide, nPath + "hB.npy")
    
    X_prime, spmm_ms_avg  = FS_SpMM.forward_fp16_16(   
        inputInfo.row_pointers, 
        inputInfo.column_index, 
        inputInfo.degrees, 
        inputInfo.x, 
        inputInfo.num_nodes, 
        inputInfo.x.size(1), 
        inputInfo.num_nodes_ori, epoches)

    # print("hC", X_prime[0,:])
    print("hC2", X_prime[1,:])

    # X_prime = X_prime[:inputInfo.num_nodes_ori,:]    
    # hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    # hC = torch.reshape(hC, (-1, dimN)).half() 
    hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    hC = torch.reshape(hC, (-1, dimN)).float()  # fp32 reference, as for COBRA and SSpMM 
    X_prime = X_prime[:hC.shape[0],:]

    mse = torch.mean((X_prime.float() - hC.float()) ** 2)
    rmse = torch.sqrt(mse)

    print("RMSE:", rmse.item())        

    spmm_ms_avg = spmm_ms_avg.item()  # unrounded
    print(str(dimN) + '-' + data + 'tcu_16_1' + '-' +str(spmm_ms_avg))
    return spmm_ms_avg


# 8x1
def fs_fp16_8_1(data, epoches, dimN, partsize_t, data_path,  window, wide, nPath):

    inputInfo = dataSet_fp16(data, dimN, partsize_t, data_path, window, wide, nPath + "hB.npy")
    
    X_prime, spmm_ms_avg  = FS_SpMM.forward_fp16_test(   
        inputInfo.row_pointers, 
        inputInfo.column_index, 
        inputInfo.degrees, 
        inputInfo.x, 
        inputInfo.num_nodes, 
        inputInfo.x.size(1), 
        inputInfo.num_nodes_ori, epoches, 4)

    # print("hC", X_prime[1,:])
    # X_prime = X_prime[:inputInfo.num_nodes_ori,:]  
    # hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    # hC = torch.reshape(hC, (-1, dimN)).half() 
    hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    hC = torch.reshape(hC, (-1, dimN)).float()  # fp32 reference, as for COBRA and SSpMM 
    X_prime = X_prime[:hC.shape[0],:]

    mse = torch.mean((X_prime.float() - hC.float()) ** 2)
    rmse = torch.sqrt(mse)

    print("RMSE:", rmse.item())        
    
    spmm_ms_avg = spmm_ms_avg.item()  # unrounded
    print(str(dimN) + '-' + data + 'tcu_8_1' + '-' +str(spmm_ms_avg))
    return spmm_ms_avg

def fs_fp16_8_1_map(data, epoches, dimN, partsize_t, data_path,  window, wide, nPath):

    inputInfo = dataSet_fp16(data, dimN, partsize_t, data_path, window, wide, nPath + "hB.npy")
    
    X_prime, spmm_ms_avg  = FS_SpMM.forward_fp16_map(   
        inputInfo.row_pointers, 
        inputInfo.column_index, 
        inputInfo.degrees, 
        inputInfo.x, 
        inputInfo.num_nodes, 
        inputInfo.x.size(1), 
        inputInfo.num_nodes_ori, epoches, 4)

    # print("hC", X_prime[1,:])
    # X_prime = X_prime[:inputInfo.num_nodes_ori,:]  
    # hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    # hC = torch.reshape(hC, (-1, dimN)).half() 
    hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    hC = torch.reshape(hC, (-1, dimN)).float()  # fp32 reference, as for COBRA and SSpMM 
    X_prime = X_prime[:hC.shape[0],:]

    mse = torch.mean((X_prime.float() - hC.float()) ** 2)
    rmse = torch.sqrt(mse)

    print("RMSE:", rmse.item())        
    
    spmm_ms_avg = spmm_ms_avg.item()  # unrounded
    print(str(dimN) + '-' + data + 'tcu_8_1_map' + '-' +str(spmm_ms_avg))
    return spmm_ms_avg

# 8x1_balance
def fs_fp16_8_1_balance(data, epoches, dimN, partsize_t, data_path,  window, wide, nPath):

    inputInfo = dataSet_fp16_balance(data, dimN, partsize_t, data_path, window, wide, nPath + "hB.npy")
    
    X_prime, spmm_ms_avg  = FS_SpMM.forward_fp16_balance(   
        inputInfo.row_pointers, 
        inputInfo.column_index, 
        inputInfo.degrees, 
        inputInfo.t_window_rowTensor,
        inputInfo.t_atomicTensor,
        inputInfo.x, 
        inputInfo.num_nodes, 
        inputInfo.x.size(1), 
        inputInfo.num_nodes_ori, epoches)

    # print("hC", X_prime[0,:])
    # X_prime = X_prime[:inputInfo.num_nodes_ori,:]  
    # hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    # hC = torch.reshape(hC, (-1, dimN)).half() 
    hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    hC = torch.reshape(hC, (-1, dimN)).float()  # fp32 reference, as for COBRA and SSpMM 
    X_prime = X_prime[:hC.shape[0],:]

    mse = torch.mean((X_prime.float() - hC.float()) ** 2)
    rmse = torch.sqrt(mse)

    print("RMSE:", rmse.item())        
    
    spmm_ms_avg = spmm_ms_avg.item()  # unrounded
    print(str(dimN) + '-' + data + 'tcu_8_1_balance' + '-' +str(spmm_ms_avg))
    return spmm_ms_avg

# 8x1_balance
def fs_fp16_GNN(data, epoches, dimN, partsize_t, data_path,  window, wide, nPath):

    inputInfo = dataSet_fp16_balance(data, dimN, partsize_t, data_path, window, wide, nPath + "hB.npy")
    
    # X_prime, spmm_ms_avg  = FS_SpMM.forward_fp16_balance(   
    #     inputInfo.row_pointers, 
    #     inputInfo.column_index, 
    #     inputInfo.degrees, 
    #     inputInfo.t_window_rowTensor,
    #     inputInfo.t_atomicTensor,
    #     inputInfo.x, 
    #     inputInfo.num_nodes, 
    #     inputInfo.x.size(1), 
    #     inputInfo.num_nodes_ori)

    # X_prime = FS_SpMM.forward_fp16_gnn(   
    #     inputInfo.row_pointers, 
    #     inputInfo.column_index, 
    #     inputInfo.degrees, 
    #     inputInfo.t_window_rowTensor,
    #     inputInfo.t_atomicTensor,
    #     inputInfo.x,
    #     inputInfo.num_nodes, 
    #     inputInfo.x.size(1),
    #     inputInfo.num_nodes_ori)[0]    

    print("Sizes?", inputInfo.num_nodes, inputInfo.x.size(1))
    X_prime = FS_SpMM.forward_fp16_gnn_acc(   
        inputInfo.row_pointers, 
        inputInfo.column_index, 
        inputInfo.degrees, 
        inputInfo.t_window_rowTensor,
        inputInfo.t_atomicTensor,
        inputInfo.x, 
        inputInfo.num_nodes, 
        inputInfo.x.size(1),
        inputInfo.num_nodes_ori)[0]    

    # X_prime = X_prime[:inputInfo.num_nodes_ori,:]  
    # hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    # hC = torch.reshape(hC, (-1, dimN)).half() 
    hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    hC = torch.reshape(hC, (-1, dimN)).float()  # fp32 reference, as for COBRA and SSpMM 
    X_prime = X_prime[:hC.shape[0],:]
    torch.cuda.synchronize()    

    # print("hC", X_prime[0,:])
    dev = torch.device("cuda")
    # X_prime = X_prime[:inputInfo.num_nodes_ori,:].to(dev)  
    # hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    # hC = torch.reshape(hC, (-1, dimN)).half()
    hC = torch.from_numpy(np.load(nPath + "hC.npy"))
    hC = torch.reshape(hC, (-1, dimN)).float()  # fp32 reference, as for COBRA and SSpMM 
    X_prime = X_prime[:hC.shape[0],:]
    hC = hC.to(dev)

    print(hC.device, X_prime.device)

    mse = torch.mean((X_prime.float() - hC.float()) ** 2)
    rmse = torch.sqrt(mse)

    print("RMSE:", rmse.item())        
    
    # spmm_ms_avg = round((spmm_ms_avg.item()),2)
    # print(str(dimN) + '-' + data + 'tcu_8_1_balance' + '-' +str(spmm_ms_avg))
    return rmse.item()    