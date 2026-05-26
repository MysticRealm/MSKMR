from random import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import Params

class Contrast(nn.Module):
    def __init__(self, tau=Params.kgc_temp):
        super(Contrast, self).__init__()
        self.tau = tau
    
    def pair_sim(self, z1, z2):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())
    
    def semi_loss(self, z1: torch.Tensor, z2: torch.Tensor, batch_size: int =1024):
        f = lambda x: torch.exp(x / self.tau)
        num_batches = (z1.size(0) + batch_size - 1) // batch_size
        loss = 0
        for i in range(num_batches):
            start = i * batch_size
            end = min((i + 1) * batch_size, z1.size(0))
            
            between_sim = f(self.pair_sim(z1[start:end], z2))
            pos_sim = between_sim.diag()
            neg_sim = between_sim.sum(dim=1) - pos_sim
            loss += torch.sum(-torch.log(pos_sim / neg_sim))
        return loss
    
    
    def grace_loss(self, z1: torch.Tensor, z2: torch.Tensor, batch_size: int = 1024):
        return self.semi_loss(z1, z2, batch_size = batch_size)
    