import numpy as np
import pickle
import torch
from torch import nn
import torch.nn.init as init
from torch.utils.data import DataLoader
import torch.nn.functional as F

from dataloader import KGDataset_user
from dataloader import KGDataset_item

from kg_loss import *
from Params import args

import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class KG_user(nn.Module):
    def __init__(self, user_num, behavior_num):
        super(KG_user, self).__init__()
        self.user_num = user_num
        self.beh_num = behavior_num
        self.time_num = behavior_num
        self.emb_size = args.hidden_dim
        self._init_embeddings()

    
    def _init_embeddings(self,):
        self.head_emb = nn.Embedding(self.user_num, self.emb_size)
        self.relation_emb = nn.Embedding(self.beh_num, self.emb_size)
        self.tail_emb = nn.Embedding(self.user_num, self.emb_size)
        self.r_mat = nn.Parameter(torch.Tensor(self.beh_num, self.emb_size, self.emb_size))
        self.w_t = nn.Parameter(torch.Tensor(self.time_num, self.emb_size))
        
        init.normal_(self.head_emb.weight, std=0.1)
        init.normal_(self.relation_emb.weight, std=0.1)
        init.normal_(self.tail_emb.weight, std=0.1)
        init.xavier_uniform_(self.r_mat, gain=init.calculate_gain('relu'))
        init.xavier_uniform_(self.w_t, gain=init.calculate_gain('relu'))
    
    def project(self, emb, temp):
        w_t = F.normalize(self.w_t, p=2, dim=-1)[temp]
        proj_length = torch.sum(w_t * emb, dim=1, keepdim=True)
        proj_vector = proj_length.expand(-1, emb.shape[1]) * w_t
        proj = emb - proj_vector
        return proj

    
    def forward(self,):
        return self.head_emb.weight, \
               self.relation_emb.weight, \
               self.tail_emb.weight, \
               self.r_mat


class KG_item(nn.Module):
    def __init__(self, item_num, behavior_num):
        super(KG_item, self).__init__()
        self.beh_num = behavior_num
        self.item_num = item_num
        self.time_num = behavior_num
        self.emb_size = args.hidden_dim
        self._init_embeddings()

    
    def _init_embeddings(self,):
        self.head_emb = nn.Embedding(self.item_num, self.emb_size)
        self.relation_emb = nn.Embedding(self.beh_num, self.emb_size)
        self.tail_emb = nn.Embedding(self.item_num, self.emb_size)
        self.r_mat = nn.Parameter(torch.Tensor(self.beh_num, self.emb_size, self.emb_size))
        self.w_t = nn.Parameter(torch.Tensor(self.time_num, self.emb_size))
        
        init.normal_(self.head_emb.weight, std=0.1)
        init.normal_(self.relation_emb.weight, std=0.1)
        init.normal_(self.tail_emb.weight, std=0.1)
        init.xavier_uniform_(self.r_mat, gain=init.calculate_gain('relu'))
        init.xavier_uniform_(self.w_t, gain=init.calculate_gain('relu'))

    
    def project(self, emb, temp):
        w_t = F.normalize(self.w_t, p=2, dim=-1)[temp]
        proj_length = torch.sum(w_t * emb, dim=1, keepdim=True)
        proj_vector = proj_length.expand(-1, emb.shape[1]) * w_t
        proj = emb - proj_vector
        return proj

    
    def forward(self,):
        return self.head_emb.weight, \
               self.relation_emb.weight, \
               self.tail_emb.weight, \
               self.r_mat


def train(kg_loader, kg, kg_opt):
    epoch_loss = 0
    for h, r, pos_t, pos_temp, neg_t, neg_temp in kg_loader:
        head_emb, relation_emb, tail_emb, r_mat = kg()
        h_emb = head_emb[h.long().to(device)]
        r_emb = relation_emb[r.long().to(device)]
        pos_t_emb = tail_emb[pos_t.long().to(device)]
        neg_t_emb = tail_emb[neg_t.long().to(device)]
        r_mat = r_mat[r]
        pos_h = kg.project(h_emb, pos_temp).unsqueeze(-1)
        neg_h = kg.project(h_emb, neg_temp).unsqueeze(-1)
        pos_r = kg.project(r_emb, pos_temp).unsqueeze(-1)
        neg_r = kg.project(r_emb, neg_temp).unsqueeze(-1)
        pos_t = kg.project(pos_t_emb, pos_temp).unsqueeze(-1)
        neg_t = kg.project(neg_t_emb, neg_temp).unsqueeze(-1)
        Kg_loss1 = temp_transR(pos_h, neg_h, pos_r, neg_r, pos_t, neg_t, r_mat) / args.batch
        Kg_loss2 = temp_TATEC(pos_h, neg_h, pos_r, neg_r, pos_t, neg_t, r_mat) / args.batch
        Kg_loss = Kg_loss1 + Kg_loss2
        epoch_loss += Kg_loss.item()
        kg_opt.zero_grad()
        Kg_loss.backward()
        kg_opt.step()
    return epoch_loss

def kg_pretrain_user(user_num, behavior_num, metric='original'):
    kg_dataset_user = KGDataset_user(metric)
    kg_loader_user = DataLoader(kg_dataset_user, shuffle=False, batch_size=args.batch)
    
    kg = KG_user(user_num, behavior_num).to(device)
    kg_opt = torch.optim.Adam(kg.parameters(), lr=args.lr)
    
    kg.train()
    best_loss = np.inf
    for epoch in range(1, 501):
        print(f"\nTrainning KG Epoch {epoch}:")
        loss = train(kg_loader_user, kg, kg_opt)
        print(f"loss = {loss:.6f}")
        if loss < best_loss:
            print(f'Best loss, save checkpoint..')
            best_loss = loss
            torch.save(kg.state_dict(), f'{args.data_dir}/{args.dataset}/user_{metric}.pth')
    print(f"KG (user) Trainning Finish.")
    kg.eval()

def kg_pretrain_item(item_num, behavior_num, metric='original'):
    kg_dataset_item = KGDataset_item(metric)
    kg_loader_item = DataLoader(kg_dataset_item, shuffle=False, batch_size=args.batch)
    
    kg = KG_item(item_num, behavior_num).to(device)
    kg_opt = torch.optim.Adam(kg.parameters(), lr=args.lr)
    
    kg.train()
    best_loss = np.inf
    for epoch in range(1, 501):
        print(f"\nTrainning KG Epoch {epoch}:")
        loss = train(kg_loader_item, kg, kg_opt)
        print(f"loss = {loss:.6f}")
        if loss < best_loss:
            print(f'Best loss, save checkpoint..')
            best_loss = loss
            torch.save(kg.state_dict(), f'{args.data_dir}/{args.dataset}/item_{metric}.pth')
    print(f"KG (item) Trainning Finish.")
    kg.eval()


if __name__ == "__main__":
    train_file = args.data_dir + args.dataset + '/trn_'
    
    if args.dataset == 'Tmall':
        behaviors = ['pv', 'fav', 'cart', 'buy']
    
    elif args.dataset == 'IJCAI_15':
        behaviors = ['click', 'fav', 'cart', 'buy']

    elif args.dataset == 'retailrocket':
        behaviors = ['fav', 'cart', 'buy']
    
    with open(train_file + behaviors[-1], 'rb') as f:
        u2i = pickle.load(f)
        item_num = u2i.get_shape()[1]
        user_num = u2i.get_shape()[0]
    
    metrics = ['original', 'jaccard', 'cosine', 'ppmi']
    metric = 'jaccard'
    print(f"\n{'='*50}")
    print(f"Start training with metric: {metric}")
    print(f"{'='*50}")
    kg_pretrain_user(user_num, len(behaviors), metric=metric)
    kg_pretrain_item(item_num, len(behaviors), metric=metric)
    
