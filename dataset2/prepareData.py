import csv
import os
import torch as t
import numpy as np
from math import e
import pandas as pd
from scipy import io
import torch


def read_csv(path):
    with open(path, 'r', newline='') as csv_file:
        reader = csv.reader(csv_file)
        md_data = []
        md_data += [[float(i) for i in row] for row in reader]
        return t.FloatTensor(md_data)


def read_txt(path):
    with open(path, 'r', newline='') as txt_file:
        reader = txt_file.readlines()
        md_data = []
        md_data += [[float(i) for i in row.split()] for row in reader]
        return t.FloatTensor(md_data)


def read_mat(path, name):
    matrix = io.loadmat(path)
    matrix = t.FloatTensor(matrix[name])
    return matrix



def Calculate_Gauss_L(adj_matrix, N):
    GL = np.zeros((N, N))
    if sum(sum(adj_matrix * adj_matrix)) == 0:
        return GL

    rl = N * 1. / sum(sum(adj_matrix * adj_matrix))
    for i in range(N):
        for j in range(N):
            GL[i][j] = e ** (-rl * (np.dot(adj_matrix[i, :] - adj_matrix[j, :], adj_matrix[i, :] - adj_matrix[j, :])))
    return GL


def Calculate_Gauss_D(adj_matrix, M):
    GD = np.zeros((M, M))
    T = adj_matrix.transpose()
    if sum(sum(T * T)) == 0:
        return GD

    rd = M * 1. / sum(sum(T * T))
    for i in range(M):
        for j in range(M):
            GD[i][j] = e ** (-rd * (np.dot(T[i] - T[j], T[i] - T[j])))
    return GD


def prepare_data(opt):
    dataset = {}

    dd_data = np.loadtxt(opt.data_path + 'DSS.txt', dtype=np.float64)
    dataset['dd_mat'] = np.array(dd_data)

    ll_data = np.loadtxt(opt.data_path + 'LFS.txt', dtype=np.float64)
    dataset['ll_mat'] = np.array(ll_data)

    lnc_dis_data = np.loadtxt(opt.data_path + 'LDA.txt', dtype=np.float64)
    dataset['ld_p'] = t.FloatTensor(np.array(lnc_dis_data))
    dataset['ld_true'] = dataset['ld_p']

    all_zero_index = []
    all_one_index = []
    for i in range(dataset['ld_p'].size(0)):
        for j in range(dataset['ld_p'].size(1)):
            if dataset['ld_p'][i][j] < 1:
                all_zero_index.append([i, j])
            if dataset['ld_p'][i][j] >= 1:
                all_one_index.append([i, j])

    np.random.seed(0)
    np.random.shuffle(all_zero_index)
    np.random.shuffle(all_one_index)

    in_zero_index_test = np.loadtxt(opt.data_path + 'independent_negative.txt', dtype=np.int16)
    in_one_index_test = np.loadtxt(opt.data_path + 'independent_positive.txt', dtype=np.int16)

    in_zero_index_test = np.array(in_zero_index_test)
    in_one_index_test = np.array(in_one_index_test)
    all_zero_index = np.array(all_zero_index)
    all_one_index = np.array(all_one_index)

    # Exclude the independent test pairs from cross-validation.
    df_all_one_index = pd.DataFrame(all_one_index, columns=['Row', 'Col'])
    df_in_one_index_test = pd.DataFrame(in_one_index_test, columns=['Row', 'Col'])
    cross_one_index_temp = pd.merge(df_all_one_index, df_in_one_index_test, on=['Row', 'Col'], how='left',
                                    indicator=True)
    cross_one_index_temp = cross_one_index_temp[cross_one_index_temp['_merge'] == 'left_only']
    cross_one_index = cross_one_index_temp[['Row', 'Col']].to_numpy()

    df_all_zero_index = pd.DataFrame(all_zero_index, columns=['Row', 'Col'])
    df_in_zero_index_test = pd.DataFrame(in_zero_index_test, columns=['Row', 'Col'])
    cross_zero_index_temp = pd.merge(df_all_zero_index, df_in_zero_index_test, on=['Row', 'Col'], how='left',
                                     indicator=True)
    cross_zero_index_temp = cross_zero_index_temp[cross_zero_index_temp['_merge'] == 'left_only']
    cross_zero_index = cross_zero_index_temp[['Row', 'Col']].to_numpy()

    cross_one_index = t.LongTensor(cross_one_index)
    cross_zero_index = t.LongTensor(cross_zero_index)
    in_zero_index_test = t.LongTensor(in_zero_index_test)
    in_one_index_test = t.LongTensor(in_one_index_test)

    dataset['independent'] = []
    dataset['independent'].append({'test': [in_one_index_test, in_zero_index_test]})

    new_zero_index = cross_zero_index.split(int(cross_zero_index.size(0) / opt.validation), dim=0)
    new_one_index = cross_one_index.split(int(cross_one_index.size(0) / opt.validation), dim=0)

    dataset['ld'] = []
    loop_len = opt.validation

    for i in range(loop_len):
        temp1 = dataset['ld_p'].clone()

        temp3 = in_one_index_test
        temp1[temp3[:, 0], temp3[:, 1]] = 0

        if i == loop_len - 1 and int(cross_one_index.size(0) % opt.validation) != 0:
            val_idx = t.cat([new_one_index[j] for j in [-2, -1]])
            train_idx_list = [s for s in range(loop_len + 1)]
            del train_idx_list[i:i + 2]
            train_idx = t.cat([new_one_index[j] for j in train_idx_list])
            train_neg = t.cat([new_zero_index[j] for j in train_idx_list])
            val_neg = t.cat([new_zero_index[j] for j in [-2, -1]])
        else:
            val_idx = new_one_index[i]
            train_idx_list = [s for s in range(loop_len)]
            del train_idx_list[i]
            train_idx = t.cat([new_one_index[j] for j in train_idx_list])
            train_neg = t.cat([new_zero_index[j] for j in train_idx_list])
            val_neg = new_zero_index[i]

        # Mask validation positives to prevent information leakage.
        temp1[val_idx[:, 0], val_idx[:, 1]] = 0

        adj_numpy = temp1.numpy()
        G_L = Calculate_Gauss_L(adj_numpy, adj_numpy.shape[0])
        G_D = Calculate_Gauss_D(adj_numpy, adj_numpy.shape[1])


        IL = np.copy(dataset['ll_mat'])
        zero_mask_L = (IL == 0)
        # Complete missing similarities with interaction-profile kernels.
        IL[zero_mask_L] = G_L[zero_mask_L]

        ID = np.copy(dataset['dd_mat'])
        zero_mask_D = (ID == 0)
        ID[zero_mask_D] = G_D[zero_mask_D]


        dataset['ld'].append({
            'test': [val_idx, val_neg],
            'train': [train_idx, train_neg],
            'train_adj': temp1,
            'IL': t.FloatTensor(IL),
            'ID': t.FloatTensor(ID)
        })


    if 'ID' in dataset: del dataset['ID']
    if 'IL' in dataset: del dataset['IL']

    return dataset
