import os
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def set_seed(seed):
    if seed is None: return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed); random.seed(worker_seed)

def log(message, log_file):
    print(message)
    with open(log_file, 'a', encoding='utf-8') as f: f.write(message + '\n')

class EEGDataset(Dataset):
    def __init__(self, d, l): 
        self.data = torch.FloatTensor(d)
        self.labels = torch.LongTensor(l)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx], self.labels[idx]

class BalancedBatchSampler(torch.utils.data.Sampler):
    def __init__(self, lbl, n_cls, k_smp):
        super().__init__()
        self.lbl=np.array(lbl); self.n_cls=n_cls; self.k_smp=k_smp; self.bs=n_cls*k_smp
        self.ipc={}; ul=np.unique(self.lbl)
        for l in ul: self.ipc[l]=np.where(self.lbl==l)[0]
        self.nb=len(self.lbl)//self.bs
    def __iter__(self):
        for _ in range(self.nb):
            bi=[]; c2s=list(self.ipc.keys())
            for c in c2s: bi.extend(np.random.choice(self.ipc[c],self.k_smp,replace=True))
            yield bi
    def __len__(self): return self.nb

def load_all_subject_data(root, subject, selected_classes, log_file):
    all_X, all_y = [], []
    log(f"Loading data for Subject {subject:02d}...", log_file)
    data_types = ['train', 'val', 'test']
    for data_type in data_types:
        for cls in selected_classes:
            file_path = os.path.join(root, f'subject{subject:02d}_class{cls}_{data_type}.npy')
            if os.path.exists(file_path):
                data = np.load(file_path)
                if len(data.shape) == 3 and data.shape[1] == 795 and data.shape[2] == 64: 
                    data = np.transpose(data, (0, 2, 1))
                all_X.append(data); all_y.append(np.full(data.shape[0], cls))
    if not all_X: 
        raise ValueError(f"No valid data found for Subject {subject:02d}")
    X = np.concatenate(all_X, axis=0); y = np.concatenate(all_y, axis=0)
    return X, y

def calculate_prototypical_uniformity_loss(prototypes: torch.Tensor):
    if prototypes.size(0) <= 1: return torch.tensor(0.0, device=prototypes.device)
    normalized_prototypes = F.normalize(prototypes, p=2, dim=1, eps=1e-12)
    cosine_similarity_matrix = torch.matmul(normalized_prototypes, normalized_prototypes.t())
    mask = torch.eye(prototypes.size(0), device=prototypes.device, dtype=torch.bool)
    cosine_similarity_matrix.masked_fill_(mask, -1.0)
    max_cosine_similarity, _ = torch.max(cosine_similarity_matrix, dim=1)
    return torch.mean(max_cosine_similarity)

def plot_and_save_confusion_matrix(y_true, y_pred, class_names, save_path, title_prefix=""):
    if len(y_true) == 0: return
    cm = confusion_matrix(y_true, y_pred, labels=class_names, normalize='true') * 100
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{title_prefix}")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()