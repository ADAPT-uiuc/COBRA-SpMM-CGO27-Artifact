import torch
from scipy.sparse import *
import sys
from fs_fp16 import test_fs
import csv
import pandas as pd
import time
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"


'''
16x1
'''
def fs_fp16_16_1(dataset, dimN, epoches, partsize, data_path, window, wide, comp_path) :       
    spmm = test_fs.fs_fp16_16_1(dataset, epoches, dimN, partsize, data_path, window,wide, comp_path)
    return spmm
    
'''
8x1
'''
def fs_fp16_8_1(dataset, dimN, epoches, partsize, data_path, window, wide, comp_path) :     
    spmm = test_fs.fs_fp16_8_1(dataset, epoches, dimN, partsize, data_path, window,wide, comp_path)
    return spmm

def fs_fp16_8_1_map(dataset, dimN, epoches, partsize, data_path, window, wide, comp_path) :     
    spmm = test_fs.fs_fp16_8_1_map(dataset, epoches, dimN, partsize, data_path, window,wide, comp_path)
    return spmm
    
'''
8x1_balance
'''
def fs_fp16_8_1_balance(dataset, dimN, epoches, partsize, data_path, window, wide, comp_path) :     
    spmm = test_fs.fs_fp16_8_1_balance(dataset, epoches, dimN, partsize, data_path, window,wide, comp_path)
    return spmm

'''
GNN
'''
def fs_fp16_GNN_(dataset, dimN, epoches, partsize, data_path, window, wide, comp_path) :     
    spmm = test_fs.fs_fp16_GNN(dataset, epoches, dimN, partsize, data_path, window,wide, comp_path)
    return spmm    

             
if __name__ == "__main__":
    # default GPU 0
    gpu_device = torch.cuda.current_device()
    gpu = torch.cuda.get_device_name(gpu_device)
    print(gpu)

    dimN = int(sys.argv[1])
    print('dimN: ' + str(dimN))
 
    epoches = 10
    partsize_t = 32
    
    current_dir = os.path.dirname(__file__)
    project_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
    
    #Dataset path
    data_path = os.environ.get('FS_DATASET', '/results/flashsparse_data')

    # datasets = [
    # 'PubmedGraphDataset', 'com-Amazon', 'ogbn-arxiv', 'mycielskian17',
    # 'com-LiveJournal', 'ogbn-products', 'packing-500x100x100-b050', 'RedditDataset'
    # ]

    datasets = os.environ.get('MATRICES', 'PubmedGraphDataset packing-500x100x100-b050 com-LiveJournal '
                              'com-Amazon RedditDataset mycielskian17 ogbn-arxiv ogbn-products').split()
    
    #result path
    file_name = os.environ.get('RESULTS', '/results') + '/flashsparse_spmm_fp16_' + str(dimN) + '.csv'
    head = ['dataSet', 'error', '16_1', '8_1', '8_1_balance', '8_1_map']
    with open(file_name, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(head)

    start_time = time.time()
    # # Traverse each dataset
    # df = pd.read_csv(project_dir + '/dataset/data_filter.csv')
    # df = pd.read_csv(project_dir + '/result/ref/baseline_h100_spmm_256.csv')
    
    # for index, row in df.iterrows():
    for data in datasets:
        res_temp = []
        res_temp.append(data)
        # res_temp.append(row.iloc[1])
        # res_temp.append(row.iloc[2])

        comp_path = os.environ.get('DATA_DIR', '/data') + '/' + data + '/'

        # # gnn
        # spmm_tcu_gnn = fs_fp16_GNN_(data, dimN, epoches, partsize_t, data_path, 8, 8, comp_path)
        # res_temp.append(spmm_tcu_gnn)
        
        # 16x1
        spmm_tcu_16_1 = fs_fp16_16_1(data, dimN, epoches, partsize_t, data_path, 16, 8, comp_path)
        res_temp.append(spmm_tcu_16_1)
        
        # 8x1
        spmm_tcu_8_1 = fs_fp16_8_1(data, dimN, epoches, partsize_t, data_path, 8, 8, comp_path)
        res_temp.append(spmm_tcu_8_1)

        # 8x1_balance
        spmm_tcu_8_1_balance = fs_fp16_8_1_balance(data, dimN, epoches, partsize_t, data_path, 8, 8, comp_path)
        res_temp.append(spmm_tcu_8_1_balance)
        
        # test-map
        spmm_tcu_8_1_map= fs_fp16_8_1_map(data, dimN, epoches, partsize_t, data_path, 8, 8, comp_path)
        res_temp.append(spmm_tcu_8_1_map)

            
        with open(file_name, 'a', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(res_temp)
        print(data + ' is success')
        print()
    print('All is success')
    
    end_time = time.time()
    execution_time = end_time - start_time

    # Record execution time.
    with open(os.environ.get("RESULTS", "/results") + "/execution_time.txt", "a") as file:
        file.write("FP16-" + str(dimN) + "-" + str(round(execution_time/60,2)) + " minutes\n")