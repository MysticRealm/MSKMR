import random
import torch
import numpy as np
from collections import defaultdict
from torch.utils.data import Dataset
from Params import args

class TestDataset(Dataset):
    def __init__(self, u2i):
        super(TestDataset, self).__init__()
        self.u2i = [[idx, i] for idx, i in enumerate(u2i) if i is not None]

    def __len__(self):
        return len(self.u2i)

    def __getitem__(self, idx):
        user = self.u2i[idx][0]
        item = self.u2i[idx][1]
        return user, item


class TrainDataset(Dataset):
    def __init__(self, u2i, behaviors, item_num):  
        super(TrainDataset, self).__init__()
        self.u2i = u2i

        self.item_num = item_num
        self.beh_num = len(behaviors)
        
        self.inter_users = u2i[-1].nonzero()[0]
        self.total_ints = self.inter_users.shape[0]
        
        self.pos_item = [[-1] * self.beh_num for _ in range(self.total_ints)]
        self.neg_item = [[-1] * self.beh_num for _ in range(self.total_ints)]

    def neg_sample(self):
        for beh in range(self.beh_num):
            u2i = self.u2i[beh]
            u2i_dok = u2i.todok()
            active_items = u2i.nonzero()[1]

            for i in range(self.total_ints):
                user = self.inter_users[i]

                if beh == (self.beh_num - 1):
                    self.pos_item[i][beh] = active_items[i]
                elif len(u2i[user].data) != 0:
                    iter_items = u2i[user].nonzero()[1]
                    self.pos_item[i][beh] = np.random.choice(iter_items)
                else:
                    self.pos_item[i][beh] = -1

                neg = np.random.randint(0, self.item_num)
                while (user, neg) in u2i_dok:
                    neg = np.random.randint(0, self.item_num)
                self.neg_item[i][beh] = neg

    def __len__(self):
        return self.total_ints

    def __getitem__(self, idx):
        user = self.inter_users[idx]
        pos = self.pos_item[idx]
        neg = self.neg_item[idx]
        return user, pos, neg


class TarDataset(Dataset):
    def __init__(self, tar_u2i, item_num):  
        super(TarDataset, self).__init__()
        self.tar_u2i = tar_u2i
        self.tar_u2i_dok = self.tar_u2i.todok()
        self.item_num = item_num

        self.all_users = tar_u2i.nonzero()[0]

    def __len__(self):
        return self.all_users.shape[0]

    def __getitem__(self, idx):
        user = self.all_users[idx]
        pos = self.tar_u2i.nonzero()[1][idx]
        neg = np.random.randint(0, self.item_num)
        while (user, neg) in self.tar_u2i_dok:
            neg = np.random.randint(0, self.item_num)
        return user, pos, neg

def load_txt_to_list(filename):
    with open(filename, 'r') as file:
        lines = file.readlines()
    data = []
    current_quad = [] 

    for line in lines:
        nums = [int(num) for num in line.strip().split(',')]
        if nums: 
            current_quad.extend(nums)
            if len(current_quad) == 4:
                data.append(current_quad)
                current_quad = []
    return data    


class KGDataset_user(Dataset):
    def __init__(self,metric='original'):
        kg = load_txt_to_list(f'{args.data_dir}/{args.dataset}/kg_data_user_{metric}.txt')
        kg = np.array(kg)
        self.entity_num = kg[:, -2].max() + 1
        self.kg_h2t = defaultdict(list)
        for h, r, t, temp in kg:
            # key: h, value: (r, t, temporal)
            self.kg_h2t[h].append((r, t, temp))
        self.heads = list(self.kg_h2t.keys())
        self.relations = [r for value in self.kg_h2t.values() for r, _, _ in value]
        self.tails = [t for value in self.kg_h2t.values() for _, t, _ in value]
        
    def __len__(self):
        return len(self.heads)
    
    
    def __getitem__(self, idx):
        h = self.heads[idx]
        r, pos_t, pos_temp = random.choice(self.kg_h2t[h])
        while True:
            neg_h = random.choice(self.heads)
            neg_t, neg_temp = random.choice(self.kg_h2t[neg_h])[1:]
            if (r, neg_t, neg_temp) not in self.kg_h2t[h]:
                break
        return h, r, pos_t, pos_temp, neg_t, neg_temp

class KGDataset_item(Dataset):
    def __init__(self,metric='original'):
        
        kg = load_txt_to_list(f'{args.data_dir}/{args.dataset}/kg_data_item_{metric}.txt')
        kg = np.array(kg)
        self.entity_num = kg[:, -2].max() + 1
        self.kg_h2t = defaultdict(list)
        for h, r, t, temp in kg:
            self.kg_h2t[h].append((r, t, temp))
        self.heads = list(self.kg_h2t.keys())
        self.relations = [r for value in self.kg_h2t.values() for r, _, _ in value]
        self.tails = [t for value in self.kg_h2t.values() for _, t, _ in value]
        
    def __len__(self):
        return len(self.heads)
    
    
    def __getitem__(self, idx):
        h = self.heads[idx]
        r, pos_t, pos_temp = random.choice(self.kg_h2t[h])
        while True:
            
            neg_h = random.choice(self.heads)
            neg_t, neg_temp = random.choice(self.kg_h2t[neg_h])[1:]
            # 其实这个包含着t和temp至少有一个不一样的理念
            # 对于某一个样本而言，那么它与它的负例不同，具体注重的哪一点不同，不太确定
            if (r, neg_t, neg_temp) not in self.kg_h2t[h]:
                break
        return h, r, pos_t, pos_temp, neg_t, neg_temp