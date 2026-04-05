import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from datetime import datetime
from tqdm import tqdm
from torch.optim.lr_scheduler import CosineAnnealingLR

from models import EmbeddingNetWithAttention, ProtoNetWithFeatureAttention, Electrodes, Zones
from utils import load_all_subject_data, set_seed, seed_worker, EEGDataset, BalancedBatchSampler, calculate_prototypical_uniformity_loss



def main():

    epochs = 800                
    lambda_u = 0.5               
    attention_temperature =   
    feature_scale_init =      
    if any(p is None for p in [epochs, lambda_u, attention_temperature, feature_scale_init]):
        print("WARNING: Core parameters are not set! Please configure the hyperparameters before running.")
        return


    GLOBAL_SEED = 42
    N_SPLITS = 5 
    subjects_to_run = list(range(1, 16)) 
    learning_rate = 
    weight_decay =  
    main_batch_size = 35
    lambda_p =  
    
    BASE_DIR = os.path.join('publication_suite', f'run_open_source_{datetime.now().strftime("%Y%m%d")}')
    os.makedirs(BASE_DIR, exist_ok=True)

    for subject in subjects_to_run:
        print(f"\n===== Running Subject {subject:02d} =====")


if __name__ == "__main__":
    main()