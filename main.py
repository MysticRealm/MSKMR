import numpy as np
from numpy import random
import pickle
import gc
import random
import datetime
import multiprocessing
import torch as t
import torch.nn as nn
import torch.utils.data as dataloader
import torch.nn.functional as F
import heapq
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import graph_utils
import DataHandler
import warnings
import torch
warnings.filterwarnings("ignore", category=DeprecationWarning)
cores = multiprocessing.cpu_count() // 2
import BGNN
from sklearn.metrics import roc_auc_score
from Params import args
import Params
from Utils.TimeLogger import log
from tqdm import tqdm
import scipy.sparse as sp
t.backends.cudnn.benchmark = True
import kg
import os

GPU = torch.cuda.is_available()
device = torch.device('cuda' if GPU else "cpu")
from contrast import Contrast
if t.cuda.is_available():
    use_cuda = True
else:
    use_cuda = False
from collections import defaultdict
MAX_FLAG = 0x7FFFFFFF

now_time = datetime.datetime.now()
modelTime = datetime.datetime.strftime(now_time, '%Y_%m_%d__%H_%M_%S')


t.autograd.set_detect_anomaly(True)

class Model():
    def __init__(self):
        self.trn_file = args.path + args.dataset + '/trn_'
        self.tst_file = args.path + args.dataset + '/tst_int'
        self.time_number = -1
        self.user_num = -1
        self.item_num = -1
        self.behavior_mats = {}
        self.behaviors = []
        self.behaviors_data = {}
        # history
        self.train_loss = []
        self.train_loss2 = []
        self.his_hr = []
        self.his_ndcg = []
        gc.collect()
        self.relu = t.nn.ReLU()
        self.sigmoid = t.nn.Sigmoid()
        self.curEpoch = 0
        self.tstDicts = dict()
        self.trnDicts = [dict()]
        
        if args.dataset == 'Tmall':
            self.behaviors_SSL = ['pv', 'fav', 'cart', 'buy']
            self.behaviors = ['pv', 'fav', 'cart', 'buy']
        elif args.dataset == 'IJCAI_15':
            self.behaviors = ['click', 'fav', 'cart', 'buy']
            self.behaviors_SSL = ['click', 'fav', 'cart', 'buy']
        elif args.dataset == 'JD':
            self.behaviors = ['review', 'browse', 'buy']
            self.behaviors_SSL = ['review', 'browse', 'buy']
        elif args.dataset == "Taobao":
            self.behaviors = ['pv', 'cart', 'buy']
            self.behaviors_SSL = ['pv', 'cart', 'buy']
        elif args.dataset == "Beibei":
            self.behaviors = ['pv', 'cart', 'buy']
            self.behaviors_SSL = ['pv', 'cart', 'buy']
        elif args.dataset == 'retailrocket':
            self.behaviors = ['view', 'cart', 'buy']
            self.behaviors_SSL = ['view', 'cart', 'buy']
        
        with open(args.path + args.dataset + '/train.txt', 'r', encoding='utf-8', errors='ignore') as f:
            for l in f.readlines():
                if len(l) == 0: break
                l = l.strip('\n')
                items = [int(i) for i in l.split(' ')]
                uid, train_items = items[0], items[1:]
                
                self.trnDicts[-1][uid] = train_items
        
        with open(args.path + args.dataset + '/test.txt', 'r', encoding='utf-8', errors='ignore') as f:
            for l in f.readlines():
                if len(l) == 0: break
                l = l.strip('\n')
                try:
                    items = [int(i) for i in l.split(' ')]
                except Exception:
                    continue
                uid, test_items = items[0], items[1:]
                self.tstDicts[uid] = test_items

        for i in range(0, len(self.behaviors)):
            with open(self.trn_file + self.behaviors[i], 'rb') as fs:
                data = pickle.load(fs)
                self.behaviors_data[i] = data
                
                if data.get_shape()[0] > self.user_num:
                    self.user_num = data.get_shape()[0]
                if data.get_shape()[1] > self.item_num:
                    self.item_num = data.get_shape()[1]
                
                if self.behaviors[i] == args.target:
                    self.trainMat = data
                    self.trainLabel = 1 * (self.trainMat != 0)
                    
                    self.labelP = np.squeeze(np.array(np.sum(self.trainLabel, axis=0)))
        
        time = datetime.datetime.now()
        
        self.trnMats = [sp.dok_matrix((self.user_num, self.item_num), dtype=np.float32) for i in range(len(self.behaviors))]
        
        for i in range(len(self.behaviors)):
            mat = self.behaviors_data[i]
            self.trnMats[i] = (mat != 0).astype(np.float32).todok()
        
        create_kg_graph = False
        
        if create_kg_graph :
            for metric in ['original', 'jaccard', 'cosine', 'ppmi']:
                print(f"\n=== Metric: {metric} ===")
                _, kg_data_item = self.compute_kg_data(metric=metric, save=True)
                self.analyze_kg_structure(kg_data_item)
        
        self.R0=self.create_adj_mat(self.trnMats[0])
        self.R1=self.create_adj_mat(self.trnMats[1])
        self.R2=self.create_adj_mat(self.trnMats[2])
        self.R3=self.create_adj_mat(self.trnMats[3])
        
        self.all_h_list0, self.all_t_list0, self.all_v_list0 = self.load_adjacency_list_data(self.R0)
        self.all_h_list1, self.all_t_list1, self.all_v_list1 = self.load_adjacency_list_data(self.R1)
        self.all_h_list2, self.all_t_list2, self.all_v_list2 = self.load_adjacency_list_data(self.R2)
        self.all_h_list3, self.all_t_list3, self.all_v_list3 = self.load_adjacency_list_data(self.R3)
        
        print("Start building:  ", time)
        for i in range(0, len(self.behaviors)):
            self.behavior_mats[i] = graph_utils.get_use(self.behaviors_data[i])
        time = datetime.datetime.now()
        print("End building:", time)
        
        print("\n")
        
        train_u, train_v = self.trainMat.nonzero()
        train_data = np.column_stack((train_u, train_v)).tolist()
        
        train_dataset = DataHandler.RecDataset_beh(self.behaviors, train_data, self.item_num, self.behaviors_data, True)
        self.train_loader = dataloader.DataLoader(train_dataset, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
        
        # test_data
        with open(self.tst_file, 'rb') as fs:
            data = pickle.load(fs)
        
        valid = [(idx, i) for idx, i in enumerate(data) if i is not None]
        test_user, test_item = zip(*valid)
        test_data = np.column_stack((test_user, test_item)).tolist()
        
        test_dataset = DataHandler.RecDataset(test_data, self.item_num, self.trainMat, 0, False)
        self.test_loader = dataloader.DataLoader(test_dataset, batch_size=args.batch, shuffle=False, num_workers=4,
                                                 pin_memory=True)
    
    
    def load_adjacency_list_data(self,adj_mat):
        tmp = adj_mat.tocoo()
        all_h_list = list(tmp.row)
        all_t_list = list(tmp.col)   
        all_v_list = list(tmp.data)  
        return all_h_list, all_t_list, all_v_list
    
    def compute_kg_data(self, metric='original', save=False):
        kg_data_user = []
        kg_data_item = []

        def save_list_to_txt(data, filename):
            with open(filename, 'w') as file:
                for sublist in data:
                    for quad in sublist:
                        if not isinstance(quad, (list, tuple)):
                            quad = [quad]
                        file.write(','.join(map(str, quad)) + '\n')

        for i in range(len(self.behaviors)):
            u_i = defaultdict(list)
            i_u = defaultdict(list)
            for key in self.trnMats[i].keys():
                u_i[key[0]].append(key[1])
                i_u[key[1]].append(key[0])

            total_interactions = sum(len(v) for v in i_u.values())

            def compute_score(set1, set2, metric):
                inter = len(set1.intersection(set2))
                if inter == 0:
                    return 0
                if metric == 'original':
                    return inter / len(set1)
                elif metric == 'jaccard':
                    return inter / len(set1.union(set2))
                elif metric == 'cosine':
                    return inter / (len(set1) * len(set2)) ** 0.5
                elif metric == 'ppmi':
                    return max(0, np.log(
                        inter * total_interactions / (len(set1) * len(set2))
                    ))
                return 0

            # user-user
            users = list(u_i.keys())
            for u1 in users:
                set1 = set(u_i[u1])
                for u2 in users:
                    if u1 == u2:
                        continue
                    set2 = set(u_i[u2])
                    if compute_score(set1, set2, metric) > args.p_user:
                        kg_data_user.append([u1, i, u2, i])

            # item-item
            items = list(i_u.keys())
            for i1 in items:
                set1 = set(i_u[i1])
                for i2 in items:
                    if i1 == i2:
                        continue
                    set2 = set(i_u[i2])
                    if compute_score(set1, set2, metric) > args.p_user:
                        kg_data_item.append([i1, i, i2, i])

        if save:
            save_list_to_txt(kg_data_user, f'{args.data_dir}/{args.dataset}/kg_data_user_{metric}.txt')
            save_list_to_txt(kg_data_item, f'{args.data_dir}/{args.dataset}/kg_data_item_{metric}.txt')
        
        return kg_data_user, kg_data_item
    
    
    def analyze_kg_structure(self, kg_data_item, top_ratio=0.2):
        
        target_idx = self.behaviors.index(args.target)
        item_degree = defaultdict(int)
        for key in self.trnMats[target_idx].keys():
            item_degree[key[1]] += 1
        
        all_items = list(item_degree.keys())
        degrees = np.array([item_degree[i] for i in all_items])
        threshold_high = np.percentile(degrees, (1 - top_ratio) * 100)
        threshold_low  = np.percentile(degrees, top_ratio * 100)

        hot_items  = set(i for i in all_items if item_degree[i] >= threshold_high)
        cold_items = set(i for i in all_items if item_degree[i] <= threshold_low)
        
        head_counter = defaultdict(int)
        tail_counter = defaultdict(int)
        for entry in kg_data_item:
            head_counter[entry[0]] += 1
            tail_counter[entry[2]] += 1

        def mean_count(item_set, counter):
            counts = [counter[i] for i in item_set if i in counter]
            return np.mean(counts) if counts else 0.0

        cold_as_head = mean_count(cold_items, head_counter)
        hot_as_head  = mean_count(hot_items,  head_counter)
        cold_as_tail = mean_count(cold_items, tail_counter)
        hot_as_tail  = mean_count(hot_items,  tail_counter)

        hot_cold_head_ratio = hot_as_head  / cold_as_head if cold_as_head > 0 else float('inf')
        hot_cold_tail_ratio = hot_as_tail  / cold_as_tail if cold_as_tail > 0 else float('inf')

        print(f"Cold as Head:        {cold_as_head:.2f}")
        print(f"Hot  as Head:        {hot_as_head:.2f}")
        print(f"Hot/Cold Head Ratio: {hot_cold_head_ratio:.2f}")
        print(f"Cold as Tail:        {cold_as_tail:.2f}")
        print(f"Hot  as Tail:        {hot_as_tail:.2f}")
        print(f"Hot/Cold Tail Ratio: {hot_cold_tail_ratio:.2f}")

        return {
            'cold_head': cold_as_head, 'hot_head': hot_as_head,
            'head_ratio': hot_cold_head_ratio,
            'cold_tail': cold_as_tail, 'hot_tail': hot_as_tail,
            'tail_ratio': hot_cold_tail_ratio,
        }
    
    
    def create_adj_mat(self, which_R):
        R = which_R.tocsr()
        
        adj_mat = sp.bmat([
            [None, R],
            [R.T,  None]
        ], format='csr')
        
        rowsum = np.array(adj_mat.sum(1)).flatten()
        d_inv = np.power(rowsum, -0.5)
        d_inv[np.isinf(d_inv)] = 0.
        d_mat_inv = sp.diags(d_inv)
        
        norm_adj = d_mat_inv.dot(adj_mat).dot(d_mat_inv)
        print('generate pre adjacency matrix.')
        return norm_adj.tocsr()

    
    def prepareModel(self):
        self.modelName = self.getModelName()
        self.setRandomSeed()
        self.gnn_layer = eval(args.gnn_layer)     
        self.hidden_dim = args.hidden_dim
        if args.isload:
            self.loadModel(args.loadModelPath)
        else:
            self.model = BGNN.myModel(self.user_num, self.item_num, self.behaviors, self.behavior_mats,self.R0,self.R1,self.R2,self.R3,self.R0,self.all_h_list0,self.all_h_list1,self.all_h_list2,self.all_h_list3,self.all_t_list0,self.all_t_list1,self.all_t_list2,self.all_t_list3).cuda()
        self.opt = t.optim.AdamW(self.model.parameters(), lr=args.lr)
        self.scheduler = t.optim.lr_scheduler.CyclicLR(self.opt, args.opt_base_lr, args.opt_max_lr, step_size_up=5,
                                                       step_size_down=10, mode='triangular', gamma=0.99, scale_fn=None,
                                                       scale_mode='cycle', cycle_momentum=False, base_momentum=0.8,
                                                       max_momentum=0.9, last_epoch=-1)
        self.precompute_similar_users()
    
    def innerProduct(self, u, i, j):
        pred_i = t.sum(t.mul(u, i), dim=1) * args.inner_product_mult
        pred_j = t.sum(t.mul(u, j), dim=1) * args.inner_product_mult
        return pred_i, pred_j
    
    
    def SSL1(self, user_embeddings, user_step_index, similar_user_indices, contrast_instance):
        user_con_loss_list = []
        target_emb = user_embeddings[-1][user_step_index]

        for i in range(len(self.behaviors_SSL)):
            pos_indices = similar_user_indices[:, 1]
            pos_emb = user_embeddings[i][pos_indices]
            loss = contrast_instance.grace_loss(target_emb, pos_emb)
            user_con_loss_list.append(loss)

        return user_con_loss_list, user_step_index
    
    def run(self):
        self.prepareModel()
        if args.isload:
            print("----------------------pre test:")
            HR, NDCG = self.testEpoch(self.test_loader)
            print(f"HR: {HR} , NDCG: {NDCG}")
        log('Model Prepared')
        cvWait = 0
        self.best_HR = 0
        self.best_NDCG = 0
        self.user_embed = None
        self.item_embed = None
        self.user_embeds = None
        self.item_embeds = None
        
        print("Test before train:")        
        for e in range(self.curEpoch, args.epoch + 1):
            self.curEpoch = e
            self.meta_flag = int(e % args.meta_slot == 0)
            log("*****************Start epoch: %d ************************" % e)
            
            if not args.isJustTest:
                epoch_loss, user_embed, item_embed, user_embeds, item_embeds = self.trainEpoch()
                
                self.train_loss.append(epoch_loss)
                print(f"epoch {e / args.epoch},  epoch loss{epoch_loss}")
            
            else:
                break

            HR, NDCG = self.testEpoch(self.test_loader)
            self.his_hr.append(HR)
            self.his_ndcg.append(NDCG)         
            
            self.scheduler.step()
            
            improved = False
            if HR > self.best_HR:
                self.best_HR = HR
                self.best_epoch = self.curEpoch
                cvWait = 0
                improved = True
                print(
                    "--------------------------------------------------------------------------------------------------------------------------best_HR",
                    self.best_HR)

            if NDCG > self.best_NDCG:
                self.best_NDCG = NDCG
                self.best_epoch = self.curEpoch
                cvWait = 0
                improved = True
                print(
                    "--------------------------------------------------------------------------------------------------------------------------best_NDCG",
                    self.best_NDCG)

            if improved:
                self.item_embed = item_embed
                self.user_embeds = user_embeds
                self.item_embeds = item_embeds

            else:
                cvWait += 1

            if cvWait == args.patience:
                print(f"Early stop at {self.best_epoch} :  best HR: {self.best_HR}, best_NDCG: {self.best_NDCG} \n")
                break

        HR, NDCG = self.testEpoch(self.test_loader)
        self.his_hr.append(HR)
        self.his_ndcg.append(NDCG)
    
    
    def precompute_similar_users(self, K=5):
        all_topk = []
        for b in range(len(self.behaviors)):
            mat = self.trnMats[b]
            score = (mat @ mat.T).toarray()
            np.fill_diagonal(score, 0)
            topk = np.argsort(-score, axis=1)[:, :K]
            all_topk.append(topk)

        num_users = self.user_num
        similar_users = []
        target_topk = all_topk[-1]

        for u in range(num_users):
            sets = [set(all_topk[b][u]) for b in range(len(self.behaviors))]
            S_u = set.intersection(*sets)

            if len(S_u) >= K:
                final = list(S_u)[:K]
            elif len(S_u) == 0:
                final = list(target_topk[u])[:K]
            else:
                supplement = [v for v in target_topk[u] if v not in S_u]
                final = list(S_u) + supplement[:K - len(S_u)]

            similar_users.append(final)
        
        max_len = max(len(s) for s in similar_users)
        for u in range(num_users):
            while len(similar_users[u]) < max_len:
                similar_users[u].append(u)

        self.similar_users = np.array(similar_users)  # shape: (num_users, max_len)
    
    def _load_kg_embeddings(self):
        kg_user = kg.KG_user(self.user_num, len(self.behaviors)).to(device)
        kg_user.load_state_dict(torch.load(os.path.join(args.data_dir, args.dataset, 'user.pth')))
        kg_user.eval()

        kg_item = kg.KG_item(self.item_num, len(self.behaviors)).to(device)
        kg_item.load_state_dict(torch.load(os.path.join(args.data_dir, args.dataset, 'item.pth')))
        kg_item.eval()

        with torch.no_grad():
            _, _, tail_emb_u, _ = kg_user()
            _, _, tail_emb_i, _ = kg_item()

        return tail_emb_u, tail_emb_i
    
    def _compute_bpr_loss(self, user, item_i, item_j, user_embed, item_embed):
        loss_list = []
        for index in range(len(self.behaviors)):
            not_zero_index = np.where(item_i[index].cpu().numpy() != -1)[0]
            uid = user[not_zero_index].long().cuda()
            pos = item_i[index][not_zero_index].long().cuda()
            neg = item_j[index][not_zero_index].long().cuda()

            u_emb = user_embed[uid]
            pos_emb = item_embed[pos]
            neg_emb = item_embed[neg]

            pred_i, pred_j = self.innerProduct(u_emb, pos_emb, neg_emb)
            loss = -((pred_i.view(-1) - pred_j.view(-1)) + 1e-5).sigmoid().log()
            loss_list.append(loss)
        return loss_list
    
    def trainEpoch(self):
        # 1. ng_sample
        self.train_loader.dataset.ng_sample()
        
        # 2. load KG
        tail_emb_u, tail_emb_i = self._load_kg_embeddings()
        
        contrast_instance = Contrast(tau=Params.kgc_temp)
        epoch_loss = 0

        for user, item_i, item_j in tqdm(self.train_loader):
            user = user.long().cuda()
            
            # 3. propagate
            meta_user_embed, meta_item_embed, meta_user_embeds, meta_item_embeds = self.model()
            
            # 4. BPR loss
            meta_behavior_loss_list = self._compute_bpr_loss(
                user, item_i, item_j, meta_user_embed, meta_item_embed)
            
            similar_users = torch.tensor(self.similar_users[user.cpu().numpy()]).cuda()
            meta_infoNCELoss_list, _ = self.SSL1(meta_user_embeds, user, similar_users, contrast_instance)
            # 6. KG  loss
            l_user = contrast_instance.grace_loss(tail_emb_u, meta_user_embed)
            l_item = contrast_instance.grace_loss(tail_emb_i, meta_item_embed)
            
            # 7.  loss
            meta_bprloss = sum(l.sum() for l in meta_behavior_loss_list) / len(self.behaviors)
            meta_infoNCELoss = sum(l.sum() for l in meta_infoNCELoss_list) / len(self.behaviors)
            meta_regLoss = t.norm(meta_user_embed)**2 + t.norm(meta_item_embed)**2
            
            meta_loss = (meta_bprloss + args.reg * meta_regLoss 
                        + args.beta * meta_infoNCELoss 
                        + args.beta * (l_user + l_item)) / args.batch
            
            epoch_loss += meta_loss.item()
            self.opt.zero_grad(set_to_none=True)
            meta_loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=20)
            self.opt.step()

        return epoch_loss, meta_user_embed, meta_item_embed, meta_user_embeds, meta_item_embeds
    
    def dcg_at_k(self, r, k, method=1):
        """Score is discounted cumulative gain (dcg)
        Relevance is positive real values.  Can use binary
        as the previous methods.
        Returns:
            Discounted cumulative gain
        """
        r = np.asfarray(r)[:k]
        if r.size:
            if method == 0:
                return r[0] + np.sum(r[1:] / np.log2(np.arange(2, r.size + 1)))
            elif method == 1:
                return np.sum(r / np.log2(np.arange(2, r.size + 2)))
            else:
                raise ValueError('method must be 0 or 1.')
        return 0.

    def ndcg_at_k(self, r, k, method=1):
        """Score is normalized discounted cumulative gain (ndcg)
        Relevance is positive real values.  Can use binary
        as the previous methods.
        Returns:
            Normalized discounted cumulative gain
        """
        dcg_max = self.dcg_at_k(sorted(r, reverse=True), k, method)
        if not dcg_max:
            return 0.
        return self.dcg_at_k(r, k, method) / dcg_max

    def recall_at_k(self, r, k, all_pos_num):
        r = np.asfarray(r)[:k]
        return np.sum(r) / all_pos_num

    def hit_at_k(self, r, k):
        r = np.array(r)[:k]
        if np.sum(r) > 0:
            return 1.
        else:
            return 0.

    def precision_at_k(self, r, k):
        """Score is precision @ k
        Relevance is binary (nonzero is relevant).
        Returns:
            Precision @ k
        Raises:
            ValueError: len(r) must be >= k
        """
        assert k >= 1
        r = np.asarray(r)[:k]
        return np.mean(r)

    def get_performance(self, user_pos_test, r, auc, Ks):
        precision, recall, ndcg, hit_ratio = [], [], [], []

        for K in Ks:
            precision.append(self.precision_at_k(r, K))
            recall.append(self.recall_at_k(r, K, len(user_pos_test)))
            ndcg.append(self.ndcg_at_k(r, K))
            hit_ratio.append(self.hit_at_k(r, K))

        return {'recall': np.array(recall), 'precision': np.array(precision),
                'ndcg': np.array(ndcg), 'hit_ratio': np.array(hit_ratio), 'auc': auc}

    def auc(self, ground_truth, prediction):
        try:
            res = roc_auc_score(y_true=ground_truth, y_score=prediction)
        except Exception:
            res = 0.
        return res

    def get_auc(self, item_score, user_pos_test):
        item_score = sorted(item_score.items(), key=lambda kv: kv[1])
        item_score.reverse()
        item_sort = [x[0] for x in item_score]
        posterior = [x[1] for x in item_score]

        r = []
        for i in item_sort:
            if i in user_pos_test:
                r.append(1)
            else:
                r.append(0)
        auc = self.auc(ground_truth=r, prediction=posterior)
        return auc

    def ranklist_by_sorted(self, user_pos_test, test_items, rating, Ks):
        item_score = {}
        for i in test_items:
            item_score[i] = rating[i]

        K_max = max(Ks)
        K_max_item_score = heapq.nlargest(K_max, item_score, key=item_score.get)

        r = []
        for i in K_max_item_score:
            if i in user_pos_test:
                r.append(1)
            else:
                r.append(0)
        auc = self.get_auc(item_score, user_pos_test)
        return r, auc

    def ranklist_by_heapq(self, user_pos_test, test_items, rating, Ks):
        item_score = {}
        for i in test_items:
            item_score[i] = rating[i]

        K_max = max(Ks)
        K_max_item_score = heapq.nlargest(K_max, item_score, key=item_score.get)

        r = []
        for i in K_max_item_score:
            if i in user_pos_test:
                r.append(1)
            else:
                r.append(0)
        auc = 0.
        return r, auc

    def test_one_user(self, x):
        # user u's ratings for user u
        rating = x[0]  # [1, N]
        # uid
        u = x[1]  # [1, ]
        # user u's items in the training set
        try:
            training_items = self.trnDicts[-1]
        except Exception:
            training_items = []
        # user u's items in the test set
        user_pos_test = self.tstDicts

        all_items = set(range(self.item_num))

        test_items = list(all_items - set(training_items))

        r, auc = self.ranklist_by_heapq(user_pos_test, test_items, rating, [10, 50])

        return self.get_performance(user_pos_test, r, auc, [10, 50])
    
    def testEpoch(self, data_loader, save=False):
        
        epochHR, epochNDCG = [0] * 2
        
        with t.no_grad():
            user_embed, item_embed, user_embeds, item_embeds= self.model()
        
        cnt = 0
        tot = 0
        for user, item_i in data_loader:
            user_compute, item_compute, user_item1, user_item100 = self.sampleTestBatch(user, item_i)
            userEmbed = user_embed[user_compute] 
            itemEmbed = item_embed[item_compute]

            pred_i = t.sum(t.mul(userEmbed, itemEmbed), dim=1)
            hit, ndcg = self.calcRes(t.reshape(pred_i, [user.shape[0], 100]), user_item1, user_item100)
            epochHR = epochHR + hit
            epochNDCG = epochNDCG + ndcg  
            cnt += 1
            tot += user.shape[0]
        
        result_HR = epochHR / tot
        result_NDCG = epochNDCG / tot
        print(f"Step {cnt}:  hit:{result_HR}, ndcg:{result_NDCG}")
        
        return result_HR, result_NDCG

    def calcRes(self, pred_i, user_item1, user_item100):

        hit = 0
        ndcg = 0

        for j in range(pred_i.shape[0]):

            _, shoot_index = t.topk(pred_i[j], args.shoot)
            shoot_index = shoot_index.cpu()
            shoot = user_item100[j][shoot_index]
            shoot = shoot.tolist()

            if type(shoot) != int and (user_item1[j] in shoot):
                hit += 1
                ndcg += np.reciprocal(np.log2(shoot.index(user_item1[j]) + 2))
            elif type(shoot) == int and (user_item1[j] == shoot):
                hit += 1
                ndcg += np.reciprocal(np.log2(0 + 2))

        return hit, ndcg  # int, float
    
    def sampleTestBatch(self, batch_user_id, batch_item_id):
        batch = len(batch_user_id)
        tmplen = (batch * 100)
        sub_trainMat = self.trainMat[batch_user_id].toarray()
        user_item1 = batch_item_id
        
        user_compute = [None] * tmplen
        item_compute = [None] * tmplen
        user_item100 = [None] * (batch)
        
        cur = 0
        for i in range(batch):
            pos_item = user_item1[i]
            
            negset = np.reshape(np.argwhere(sub_trainMat[i] == 0), [-1])
            
            pvec = self.labelP[negset]
            pvec = pvec / np.sum(pvec)
            random_neg_sam = np.random.permutation(negset)[:99]
            user_item100_one_user = np.concatenate((random_neg_sam, np.array([pos_item])))
            user_item100[i] = user_item100_one_user
            for j in range(100):
                user_compute[cur] = batch_user_id[i]
                item_compute[cur] = user_item100_one_user[j]
                cur += 1
        
        return user_compute, item_compute, user_item1, user_item100

    def setRandomSeed(self):
        np.random.seed(args.seed)
        t.manual_seed(args.seed)
        t.cuda.manual_seed(args.seed)
        random.seed(args.seed)
    
    def getModelName(self):
        title = args.title
        ModelName = \
            args.point + \
            "_" + title + \
            "_" + args.dataset + \
            "_" + modelTime + \
            "_lr_" + str(args.lr) + \
            "_reg_" + str(args.reg) + \
            "_batch_size_" + str(args.batch) + \
            "_gnn_layer_" + str(args.gnn_layer)

        return ModelName

    def saveHistory(self):
        history = dict()
        history['loss'] = self.train_loss
        history['HR'] = self.his_hr
        history['NDCG'] = self.his_ndcg
        ModelName = self.modelName

        with open(r'./History/' + args.dataset + r'/' + ModelName + '.his', 'wb') as fs:
            pickle.dump(history, fs)

    def saveModel(self):
        ModelName = self.modelName

        history = dict()
        history['loss'] = self.train_loss
        history['HR'] = self.his_hr
        history['NDCG'] = self.his_ndcg
        savePath = r'./Model/' + args.dataset + r'/' + ModelName + r'.pth'
        params = {
            'epoch': self.curEpoch,
            'model': self.model,
            'history': history,
            'user_embed': self.user_embed,
            'user_embeds': self.user_embeds,
            'item_embed': self.item_embed,
            'item_embeds': self.item_embeds,
        }
        t.save(params, savePath)

    def loadModel(self, loadPath):
        ModelName = self.modelName
        loadPath = loadPath
        checkpoint = t.load(loadPath)
        self.model = checkpoint['model']
        self.curEpoch = checkpoint['epoch'] + 1
        history = checkpoint['history']
        self.train_loss = history['loss']
        self.his_hr = history['HR']
        self.his_ndcg = history['NDCG']


if __name__ == '__main__':
    print(args)
    my_model = Model()
    my_model.run()
    