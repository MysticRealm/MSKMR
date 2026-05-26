import numpy as np
import scipy.sparse as sp
import torch


def get_use(behaviors_data):
    behaviors_data = (behaviors_data != 0) * 1
    behavior_mats = {
        'A':  matrix_to_tensor(to_coo(behaviors_data)),
        'AT': matrix_to_tensor(to_coo(behaviors_data.T)),
        
        'A_ori': None
    }
    return behavior_mats

def to_coo(adj):
    return sp.coo_matrix(adj)

def matrix_to_tensor(cur_matrix):
    if not isinstance(cur_matrix, sp.coo_matrix):
        cur_matrix = cur_matrix.tocoo()
    indices = torch.from_numpy(
        np.vstack((cur_matrix.row, cur_matrix.col)).astype(np.int64)
    )
    values = torch.from_numpy(cur_matrix.data)
    shape = torch.Size(cur_matrix.shape)
    return torch.sparse.FloatTensor(indices, values, shape).to(torch.float32).cuda()