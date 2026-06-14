%%writefile model4.py


from datetime import datetime
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import random
from torch.utils.data import DataLoader,Dataset
import random
from tqdm import tqdm
from scipy.signal import butter,filtfilt
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
from sklearn.covariance import LedoitWolf
from pathlib import Path
from scipy.signal import iirnotch
from collections import defaultdict

from torch.utils.data import random_split

from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm
import argparse
from typing import Counter

from data_cleaner import Datacleaner
from features import extract_all_features_fast

time_now = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")



EEG_CHANNELS = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4',
                'O1','O2','F7','F8','T3','T4','T5','T6','Fz','Cz','Pz']
LABLE_MAP = {"A":0,"C":1,"F":2}
FS= 500
WIN_LEN = 2.0
STRIDE = 1.0
WIN_SAMPLES = int(WIN_LEN*FS)
STRIDE_SAMPLES = int(STRIDE*FS)



class CSE(torch.nn.Module):
    """
    channel squeeze nd excitation

    squeenze time dimension, excite channel dim
    """

    def __init__(self,n_channels,red_ratio,*args,**kwargs):

        super().__init__(*args,**kwargs)

        self.n_channels = n_channels
        self.red_channels = self.n_channels // red_ratio
        self.fc1 = torch.nn.Linear(self.n_channels,self.red_channels,bias=False)
        self.fc2 = torch.nn.Linear(self.red_channels,self.n_channels,bias=False)
        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self,x):

        b,c,t = x.size()

        z = x.mean(dim=2) # b,c,1

        f1_out = self.fc1(z) # b,red_c,
        f2_out = self.fc2(self.relu(f1_out)) # b,c,
        f2_out = self.sigmoid(f2_out)  # b,c,1

        return torch.mul(x,f2_out.unsqueeze(2))
    
class SSE(torch.nn.Module):

    """
    spatial( time in this case) squeeze and excitation
    squeeze the channels, exvite the time
    """

    def __init__(self,n_channels,*args, **kwargs) -> None:
        super().__init__(*args, **kwargs)


        self.conv1d = torch.nn.Conv1d(n_channels,1,kernel_size=1)
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self,x):

        b,c,t = x.size()

        out = self.sigmoid(self.conv1d(x)) # b,1,t

        return torch.mul(x,out)

class CS_SE(torch.nn.Module):

    def __init__(self,n_channels,red_ratio,*args,**kwargs):

        super().__init__(*args,**kwargs)

        self.cs = CSE(n_channels=n_channels,red_ratio=red_ratio)
        self.ss = SSE(n_channels=n_channels)

    def forward(self,x):

        return self.cs(x)+self.ss(x)

class Convmodule(torch.nn.Module):

    def __init__(self,in_channels=1,n_channels=22,red_ratio=2,dropout=0.25,t_max=1000,*args,**kwargs):

        super().__init__(*args,**kwargs)
        self.n_channels = n_channels
        self.dropout = dropout
        self.layer1 = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels,16,(1,64),bias=False),
            torch.nn.BatchNorm2d(16),
            torch.nn.ELU(),
            torch.nn.Dropout(self.dropout)
        )

        self.dw_conv = torch.nn.Sequential(
            torch.nn.Conv2d(16,32,(self.n_channels,1),groups=16,bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.ELU(),
        )

        self.layer2 = torch.nn.Sequential(
            torch.nn.ZeroPad2d((16,17,0,0)),
            torch.nn.Conv2d(32,32,(1,32),bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.ELU(),
            torch.nn.AvgPool2d((1,4)),
            torch.nn.Dropout(self.dropout),
        )

        self.layer3 = torch.nn.Sequential(
            torch.nn.ZeroPad2d((2,0,0,0)),

            torch.nn.Conv2d(32,32,(1,4),bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.ELU(),
            torch.nn.AvgPool2d((1,16)),
            torch.nn.Dropout(self.dropout),
            )
        
        self.cse = CS_SE(32,red_ratio)
        
        

        with torch.no_grad():

            dummy = torch.zeros(1, in_channels, n_channels, t_max)
            out = self._forward_features(dummy)
            self.flatten_sz = out.shape[1] 
    
    

    def _forward_features(self,x):

        y = x # b,c,t

        y = self.layer1(y) # b,16,c,t-63
        y = self.dw_conv(y) # b,32,1,t-63
        y = self.layer2(y) # b,32,1,(t-61)//4
        y = self.layer3(y)# b,32,1,16 
        y=y.squeeze(2) # b,32,16
        y=self.cse(y) # b,32,16


        return y.reshape(y.size(0),-1) # b,32*16
    
    def forward(self, x):
        return self._forward_features(x)

def bandpass_filter(data,low,high,fs,order):

    nyq = fs/2.0

    b,a = butter(order,[low/nyq,high/nyq],btype="band")

    axis = -1 if data.ndim==1 else 1

    return filtfilt(b,a,data,axis=axis).astype(np.float32)

def notch_filter(data,freq,fs):

    b,a = iirnotch(freq,Q=30,fs=fs)

    return filtfilt(b,a,data,axis=1).astype(np.float32)

def slide_windows(signal,win=WIN_SAMPLES,stride=STRIDE_SAMPLES):

    c,t = signal.shape

    starts = range(0,t-win+1,stride)

    return np.stack([signal[:,s:s+win] for s in starts],axis=0)

def compute_reg_covar(epochs):

    lw=LedoitWolf()

    covs = np.array([lw.fit(ep.T).covariance_ for ep in epochs])

    return covs

def compute_epoch_covar(epochs,regularization = 'ledoit_wolf',reg_param = 0.001):

    cov_est = LedoitWolf().fit
    covs = np.array([cov_est(epoch.T).covariance_ for epoch in epochs])
    return covs

def fit_reimann_mean(train_windows):

    covs = compute_reg_covar(train_windows) # N,C,C 

    eps = 1e-6
        
    n_channels=covs.shape[1]
    covs = covs+eps * np.eye(n_channels)
    M_star = mean_riemann(covs)

    return M_star # C,C

def reimann_whiten(windows,M_star):

    w = invsqrtm(M_star)
    whitened = np.einsum('ij,njt->nit',w,windows).astype(np.float32)
    return whitened

def split_sub_uni(x,fs=250):

    x_motor = bandpass_filter(x,8.0,30.0,fs,4)
    x_uni = bandpass_filter(x,1.0,40.0,fs,4)

    return x_motor,x_uni

class OpenNeurodataset(Dataset):

    def __init__(self,windows,feats,labels,*args,**kwargs) :

        super().__init__(*args,**kwargs)

        self.x = torch.tensor(windows,dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(labels,dtype=torch.long)
        self.f = torch.tensor(feats,dtype=torch.float32)

    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, index) :

        return self.x[index],self.f[index],self.y[index]
    
      
def load_subject(source,label,apply_bandpass=True,apply_notch=True):

    if isinstance(source,pd.DataFrame):
        df = source
    else:
        df = pd.read_csv(source)

    signal = df[EEG_CHANNELS].values.T.astype(np.float32) # 19,T

    if apply_notch:
        signal = notch_filter(signal,50.0,FS)
    
    if apply_bandpass:
        signal = bandpass_filter(signal,1.0,40.0,FS,4)

    windows = slide_windows(signal) # N,19,1000
    # feats = np.stack([extract_all_features_fast(w,FS) for w in windows]).astype(np.float32)
    labels = np.full(len(windows),label,dtype=np.int64)

    return windows,labels

class BandpowerBranch(torch.nn.Module):
  

    BANDS = {
        "delta": (1,  4),
        "theta": (4,  8),
        "alpha": (8,  13),
        "beta":  (13, 30),
        "gamma":(31,50),
    }

    def __init__(self, n_channels: int = 19, fs: float = 500.0):
        super().__init__()
        self.n_channels = n_channels
        self.fs         = fs
        self.n_bands    = len(self.BANDS)
        self.n_out      = self.n_bands * n_channels   #  76

        # small network to learn which band-channel combinations matter
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(self.n_out, self.n_out),
            torch.nn.LayerNorm(self.n_out),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
        )

    def _bandpower(self, x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
     
        T   = x.shape[-1]
        fft = torch.fft.rfft(x, dim=-1)          # b,c,t//2+1
        psd = fft.abs() ** 2 / T                  # power spectral density

        freqs    = torch.fft.rfftfreq(T, d=1.0/self.fs).to(x.device)
        band_idx = (freqs >= lo) & (freqs < hi)   # boolean mask

        band_power = psd[:, :, band_idx].mean(dim=-1)   # b,c
        return band_power

    def forward(self, x: torch.Tensor) -> torch.Tensor:
     
        x = x.squeeze(1)   # (B, C, T)

        band_feats = []
        for band_name, (lo, hi) in self.BANDS.items():
            bp = self._bandpower(x, lo, hi)          #  b,c
            bp = torch.log(bp + 1e-8)                # log power
            band_feats.append(bp)

        feats = torch.cat(band_feats, dim=-1)        #  b,n_bands,c
        feats = self.mlp(feats)                      #  b,n_bands,c
        return feats

class Featurebranch(torch.nn.Module):

    def __init__(self,n_feats = 1095,out_dim =128,dropout=0.3):

        super().__init__()

        self.n_out = out_dim
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(n_feats, 256),
            torch.nn.LayerNorm(256),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(256, out_dim),
            torch.nn.LayerNorm(out_dim),
            torch.nn.GELU(),
        )

    def forward(self, feats):
        return self.mlp(feats)


class Mamba_block(torch.nn.Module):

    def __init__(self,d_model,d_state=16,d_conv=4,expand=2):

        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model*expand

        self.in_proj = torch.nn.Linear(d_model,2*self.d_inner,bias=False)

        self.conv1d = torch.nn.Conv1d(in_channels=self.d_inner,out_channels=self.d_inner,kernel_size=d_conv,
                                      groups=self.d_inner,padding=d_conv-1,bias=True)
        
        self.x_proj = torch.nn.Linear(self.d_inner,d_state*2,bias=False)

        self.dt_proj = torch.nn.Linear(self.d_inner,self.d_inner,bias=True)

        A = torch.arange(1,d_state+1,dtype=torch.float32).unsqueeze(0)
        A =A.expand(self.d_inner,-1)
        self.log_A = torch.nn.Parameter(torch.log(A))

        self.D = torch.nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = torch.nn.Linear(self.d_inner,d_model,bias=False)

        self.norm = torch.nn.LayerNorm(d_model)

        self.dropout = torch.nn.Dropout(0.5)

    def ssm(self,x):

        B,L,d = x.shape

        BC = self.x_proj(x) # b,l,2*d_state
        B_t = BC[:,:,:self.d_state] # b,l,d_state
        C_t = BC[:,:,self.d_state:] # b,l,d_state


        dt = torch.nn.functional.softplus(self.dt_proj(x)) # b,l,d_inner

        A = -torch.exp(self.log_A) # d_inner,d_state

        h = torch.zeros(B,d,self.d_state,device=x.device,dtype=x.dtype) # B,d_inner,d_state

        ys=[]

        for t in range(L):

            dt_t = dt[:,t,:].unsqueeze(-1) # b,d_inner,1
            A_bar = torch.exp(dt_t*A) # b,d_inner,d_state
            B_bar = dt_t*B_t[:,t,:].unsqueeze(1) # b,d_inner,d_state
            x_t = x[:,t,:].unsqueeze(-1)    # b,d_inner,1

            h = A_bar *h +B_bar*x_t

            y_t = (h*C_t[:,t,:].unsqueeze(1)).sum(-1)

            ys.append(y_t)

        y = torch.stack(ys,dim=1)
        y = y+x*self.D

        return y
    
    def forward(self,x):

        residual = x
        x = self.norm(x)

        xz = self.in_proj(x) # b,l,2*d_inner
        x_b = xz[:,:,:self.d_inner] # ssm
        z = xz[:,:,self.d_inner:] # gate

        x_b = x_b.transpose(1, 2) # (b, d_inner, l)
        x_b = self.conv1d(x_b)[:, :, :x.shape[1]]  
        x_b = x_b.transpose(1, 2) # (b, l, d_inner)
        x_b = torch.nn.functional.silu(x_b)

        x_b=self.ssm(x_b)

        z=torch.nn.functional.silu(z)
        out = x_b*z

        out = self.out_proj(out)
        out = self.dropout(out)

        return out+residual
    
class MambaModule(torch.nn.Module):

    def __init__(self, d_input: int, d_model: int = 64,
                 n_layers: int = 2, d_state: int = 16, seq_len: int = 8):
        
        super().__init__()

        self.d_model = d_model
        self.seq_len = seq_len
        self.n_out   = d_model

        self.input_proj = torch.nn.Sequential(
            torch.nn.Linear(d_input, d_model * seq_len),
            torch.nn.GELU(),
        )

        self.blocks = torch.nn.ModuleList([
            Mamba_block(d_model=d_model, d_state=d_state) for _ in range(n_layers)
        ])

        self.norm = torch.nn.LayerNorm(d_model)

    def forward(self,x) :
     
        
        x = self.input_proj(x) #(b, d_model * seq_len)
        x = x.view(x.size(0), self.seq_len,self.d_model)# (b, seq_len, d_model)

        for block in self.blocks:
            x = block(x) # (b, seq_len, d_model)

        x = self.norm(x)

        x = x.mean(dim=1) # (b, d_model)
        return x
    
class MAMBANET(torch.nn.Module):

    def __init__(self,n_classes = 3,n_feats=1095,feat_dim=128, n_channels = 19,dropout = 0.25, red_ratio = 2,
                 in_channels = 1, d_model = 64,n_layers = 2, d_state = 16,
                 seq_len = 8, t_max = 1000,lambda_reg = 0.01,*args,**kwargs):
        
        super().__init__(*args,**kwargs)

        self.lambda_reg=lambda_reg

        self.cnn = Convmodule(in_channels,n_channels,red_ratio,dropout,t_max=t_max)
        self.bandpower = BandpowerBranch(n_channels=n_channels, fs=500.0)
        self.feat_branch = Featurebranch(n_feats=n_feats,out_dim=feat_dim,dropout=dropout)
        combined_dim = self.cnn.flatten_sz + self.bandpower.n_out+self.feat_branch.n_out
        self.mamba = MambaModule(d_input=combined_dim,d_model=d_model,n_layers=n_layers,d_state=d_state,seq_len=seq_len)
        
        self.final_head = torch.nn.Linear(d_model,n_classes)

    def forward(self,x,feats):

        cnn_feats = self.cnn(x) # b,flatten_sz
        # print("feats shape:", feats.shape)
        band_feats = self.bandpower(x)
        add_feats = self.feat_branch(feats)
                                                      
        feats  = torch.cat([cnn_feats, band_feats,add_feats], dim=-1)
        feats = self.mamba(feats) # b,d_model
        logits = self.final_head(feats) # b,n_classes

        return logits,feats 


class FocalLoss(torch.nn.Module):

    def __init__(self,weight=None,gamma=2.0):
        super().__init__()
        self.weight=weight
        self.gamma=gamma

    def forward(self,logits,targets):

        ce_loss = torch.nn.functional.cross_entropy(
            logits, targets, weight=self.weight, reduction='none')
        pt      = torch.exp(-ce_loss)
        focal   = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()
        

def loss_fn(logits,feats,targets,criteria,lambda_reg):

    cross_entro_loss = criteria(logits,targets)
   
    return cross_entro_loss,cross_entro_loss.item(),0.0

def loso_singleloader(train_map,subject_map, test_sub, batch_sz=32, use_reimann=True,
                apply_bandpass=True, apply_notch=True):

    M_star = None

    if use_reimann:
        print(" pass 1 computing covariances...")
        all_covs = []
        for sub_id, (df, label) in train_map.items():
            w,l = load_subject(df, label, apply_bandpass, apply_notch)
            all_covs.append(compute_reg_covar(w))
            del w
        all_covs = np.concatenate(all_covs, axis=0)
        all_covs = all_covs + 1e-6 * np.eye(all_covs.shape[1])
        M_star   = mean_riemann(all_covs)
        del all_covs
        print("  M_star fitted.")

    print(" pass 2 loading and whitening...")
    train_win_list, train_labels_list ,train_feats_list= [], [],[]

    for sub_id, (source, label) in train_map.items():
        w,l = load_subject(source, label, apply_bandpass, apply_notch)
        if M_star is not None:
            w = reimann_whiten(w, M_star)
        train_win_list.append(w)
        train_labels_list.append(l)
        train_feats_list.append(f)
        del w

    test_win_list, test_labels_list,test_feat_list = [], [],[]

    test_source,test_label = subject_map[test_sub]
    w,l = load_subject(test_source,test_label,apply_bandpass,apply_notch)

    if M_star is not None:

        w = reimann_whiten(w,M_star)
    
    test_win_list.append(w)
    test_labels_list.append(l)
    test_feat_list.append(f)
    del w

    train_windows = np.concatenate(train_win_list,    axis=0)
    train_labels  = np.concatenate(train_labels_list, axis=0)
    train_feats = np.concatenate(train_feats_list,axis=0)
    test_windows  = np.concatenate(test_win_list,     axis=0)
    test_labels   = np.concatenate(test_labels_list,  axis=0)
    test_feats = np.concatenate(test_feat_list,axis=0)
    del train_win_list, train_labels_list, test_win_list, test_labels_list,train_feats_list

    counts  = Counter(train_labels.tolist())
    n_total = len(train_labels)
    n_cls   = len(LABLE_MAP)
    weights = torch.tensor(
        [n_total / (n_cls * counts[c]) for c in range(n_cls)],
        dtype=torch.float32,
    )

    print("train windows stats — mean:", train_windows.mean(), "std:", train_windows.std())
    print("test windows stats  — mean:", test_windows.mean(),  "std:", test_windows.std())
    print("train labels distribution:", Counter(train_labels.tolist()))
    print("test  labels distribution:", Counter(test_labels.tolist()))


    train_ds = OpenNeurodataset(train_windows,train_feats, train_labels)
    test_ds  = OpenNeurodataset(test_windows,test_feats, test_labels)
    del train_windows, test_windows

    train_loader = DataLoader(train_ds, batch_size=batch_sz, shuffle=True,
                              num_workers=4, pin_memory=True,  drop_last=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_sz, shuffle=False,
                              num_workers=4, pin_memory=False, drop_last=False)

    return train_loader, test_loader, weights

def loso_multi_loader(train_map,test_subs,subject_map,batch_sz=32,
                      use_reimann=True,apply_bandpass=True,apply_notch=True):
    
    M_star = None

    if use_reimann:

        print(f"pass 1 start ")

        all_covs=[]

        for sub_id,(df,label) in train_map.items():

            w,l = load_subject(df,label,apply_bandpass,apply_notch)

            all_covs.append(compute_reg_covar(w))

            del w

        all_covs = np.concatenate(all_covs,axis=0)
        all_covs = all_covs + 1e-6 * np.eye(all_covs.shape[1])

        M_star = mean_riemann(all_covs)

        del all_covs
        print(f"M_star fitted ")

    print("pass 2")

    train_wins,train_labels_list,train_feats_list =[],[],[]

    for sub_id,(df,label) in train_map.items():

        w,l = load_subject(df,label,apply_bandpass,apply_notch)

        if M_star is not None:

            w= reimann_whiten(w,M_star)

        train_wins.append(w)
        train_labels_list.append(l)
        train_feats_list.append(f)

        del w
    test_wins,test_labels_list,test_feat_list = [],[],[]

    for sub_id in test_subs:

        df,label = subject_map[sub_id]

        w,l = load_subject(df,label,apply_bandpass,apply_notch)

        if M_star is not None:

            w = reimann_whiten(w,M_star)
        
        test_wins.append(w)
        test_labels_list.append(l)
        test_feat_list.append(f)
        del w
    
    train_windows = np.concatenate(train_wins,axis=0)
    train_labels = np.concatenate(train_labels_list,axis=0)
    train_feats = np.concatenate(train_feats_list,axis=0)
    test_windows = np.concatenate(test_wins,axis=0)
    test_labels = np.concatenate(test_labels_list,axis=0)
    test_feats=np.concatenate(test_feat_list,axis=0)

    counts = Counter(train_labels.tolist())

    n_total = len(train_labels)
    n_cls = len(LABLE_MAP)

    weights = torch.tensor([n_total/(n_cls*counts[cls]) for cls in range(n_cls)],dtype=torch.float32)

    print(f"training set : {Counter(train_labels.tolist())} | test set : {Counter(test_labels.tolist())}")

    train_ds = OpenNeurodataset(train_windows,train_feats,train_labels)
    test_ds = OpenNeurodataset(test_windows,test_feats,test_labels)

    del train_windows,test_windows,train_feats,test_feats

    train_loader = DataLoader(train_ds,batch_sz,shuffle=True,num_workers=4,pin_memory=True,drop_last=False)
    test_loader = DataLoader(test_ds,batch_sz,shuffle=False,num_workers=4,pin_memory=False,drop_last=False)

    return train_loader,test_loader,weights

def loop_train_loader(train_map,batch_sz,M_star_ref=None,use_reimann=True,apply_bandpass=True, apply_notch=True):

    if M_star_ref is not None:
        M_star = M_star_ref
        
    else:
        
        M_star = None  
        if use_reimann:
    
            print(f"pass 1 start ")
    
            all_covs=[]
    
            for sub_id,(df,label) in train_map.items():
    
                w,l = load_subject(df,label,apply_bandpass,apply_notch)
    
                all_covs.append(compute_reg_covar(w))
    
                del w
    
            all_covs = np.concatenate(all_covs,axis=0)
            all_covs = all_covs + 1e-6 * np.eye(all_covs.shape[1])
    
            M_star = mean_riemann(all_covs)
    
            del all_covs
            print(f"M_star fitted ")

    print("pass 2")

    train_wins,train_labels_list,train_feats_list =[],[],[]

    for sub_id,(df,label) in train_map.items():

        w,l = load_subject(df,label,apply_bandpass,apply_notch)

        if M_star is not None:
            w= reimann_whiten(w,M_star)
            
        f = np.stack([extract_all_features_fast(win, FS) for win in w])
        train_wins.append(w)
        train_labels_list.append(l)
        train_feats_list.append(f)

        del w,f

    train_windows = np.concatenate(train_wins,axis=0)
    train_labels = np.concatenate(train_labels_list,axis=0)
    train_feats = np.concatenate(train_feats_list,axis=0)

    counts = Counter(train_labels.tolist())

    n_total = len(train_labels)
    n_cls = len(LABLE_MAP)

    weights = torch.tensor([n_total/(n_cls*counts[cls]) for cls in range(n_cls)],dtype=torch.float32)

    train_ds = OpenNeurodataset(train_windows,train_feats,train_labels)

    del train_windows,train_feats

    train_loader = DataLoader(train_ds,batch_sz,shuffle=True,num_workers=4,pin_memory=True,drop_last=False)

    return train_loader,weights,M_star




@torch.no_grad()
def evaluate_subject(model,loader,device):

    model.eval()
    all_probs = []
    true_label=None

    for x,feat,y in loader:
        x=x.to(device)
        feat = feat.to(device)

        logits,_ = model(x,feat)

        probs = torch.softmax(logits,dim=1)
        all_probs.append(probs.cpu())

        if true_label is None:
            true_label = y[0].item()
        
    mean_probs = torch.cat(all_probs,dim=0).mean(dim=0)
    pred_label = mean_probs.argmax().item()
    confidence= mean_probs.max().item()

    return pred_label,true_label,confidence

def run(model,loader,criterion,optimizer,device,is_training):

    model.train() if is_training else model.eval()

    total_loss = 0.0
    ce_sum = 0.0
    var_sum = 0.0
    correct = 0
    total = 0

    grad_flow = torch.enable_grad() if is_training else torch.no_grad()

    with grad_flow:

        for batch in loader:

            # sz = len(batch)

            # if sz==3 : # this means we used split_stream
            #     x_s,x_u,y = batch

            #     x= torch.cat([x_s,x_u],dim=1).to(device)
            #     y=y.to(device)
            
            # else:
            x,feat,y = batch
            x= x.to(device)
            y=y.to(device)
            feat = feat.to(device)

            if is_training:

                optimizer.zero_grad()
            
            logits,z_vals = model(x,feat)
            loss,ce_val,var_val = loss_fn(logits,z_vals,y,criterion,model.lambda_reg)

            if is_training:

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
                optimizer.step()

            batch_sz =len(y)

            total_loss += loss.item() * batch_sz
            ce_sum+=ce_val*batch_sz
            var_sum+=var_val*batch_sz

            correct += (logits.argmax(1)==y).sum().item()

            total+=batch_sz

    return total_loss/total,ce_sum/total,var_sum/total,correct/total

def train_model(model,train_loader,val_loader,device,class_weights,epochs=200,lr=3e-4,weight_decay=1e-5,patience=25):

    criterion  = FocalLoss(weight=class_weights.to(device), gamma=2.0)

    cnn_params = list(model.cnn.parameters())
    bandpower_params = list(model.bandpower.parameters())
    mamba_params = list(model.mamba.parameters()) + list(model.final_head.parameters())

    optimizer = torch.optim.AdamW([
        {'params':cnn_params,'lr':lr,'weight_decay':weight_decay},
        {'params': bandpower_params, 'lr': lr,   'weight_decay': weight_decay},
        {'params':mamba_params,'lr':lr*2,'weight_decay':weight_decay}
    ] )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer,T_max=epochs,eta_min=lr*0.001)

    history = {
        "train_l":[],
        "train_ce":[],
        "train_var":[],
        "train_accu":[],
        "val_l":[],
        "val_ce":[],
        "val_var":[],
        "val_accu":[]
    }

    hist_keys = [ "train_l","train_ce","train_var","train_accu","val_l","val_ce","val_var","val_accu"]

    best_val_accu = 0.0
    best_val_loss=float('inf')
    best_model = None
    wait = 0

    for epoch in tqdm(range(1,epochs+1),desc="training"):

        tl,tc,tv,ta = run(model,train_loader,criterion,optimizer,device,True)
        vl,vc,vv,va = run(model,val_loader,criterion,None,device,False)

        scheduler.step()

        for k,v in zip(hist_keys,[tl,tc,tv,ta,vl,vc,vv,va]):

            history[k].append(v)

        if vl<best_val_loss:
            best_val_loss=vl
            best_model = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            wait = 0

        else:
            wait+=1

        print(f"EPOCH NO : {epoch:>3} , train_accu :{ta:5.4f} , val_accur : {va:5.4f} , train_loss : {tl:5.4f} , val_loss : {vl:5.4f}")


        if wait>=patience:
            print("early stop")
            break


    model.load_state_dict(best_model)
    return history,best_val_accu

@torch.no_grad()
def testing(model,loader,device):

    model.eval()

    y_true=[]
    y_pred=[]

    total_loss = 0.0
    total = 0
    criterion = torch.nn.CrossEntropyLoss()

    for batch in loader:

        # if len(batch)==3:
        #     x_m,x_y,y = batch
        #     x= torch.cat([x_m,x_y],dim=1).to(device)
        #     y = y.to(device)

        # else:
        x,feat,y = batch
        x=x.to(device)
        y = y.to(device)
        feat=feat.to(device)

        logits,_ = model(x,feat)
        total_loss += criterion(logits,y).item()*len(y)
        total+=len(y)

        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())

    accuracy = sum(p==t for p,t in zip(y_pred,y_true))/total

    print(f"TEST LOSS : {total_loss/total:.4f}| TEST AACCURACY : {accuracy:.2f}")
    return y_true,y_pred

def plots(history, y_true, y_pred, out_dir, fold="", test_sub=None,classes=("AD","CN","FTD")):
    """
    Saves a 3-panel plot per LOSO fold:
      Panel 1 — train/val loss curves
      Panel 2 — train/val accuracy curves  
      Panel 3 — window-level confusion matrix for this fold's test subject
    
    Parameters
    ----------
    history : dict with keys train_l, val_l, train_accu, val_accu
    y_true  : window-level true labels for test subject
    y_pred  : window-level predicted labels for test subject
    out_dir : root results directory
    fold    : subject id string e.g. "sub-003"
    classes : class names for confusion matrix
    """
    os.makedirs(out_dir, exist_ok=True)

    eps = range(1, len(history["train_l"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ── Panel 1: Loss ─────────────────────────────────────────────────────────
    axes[0].plot(eps, history["train_l"], label="train")
    axes[0].plot(eps, history["val_l"],   label="val")
    axes[0].set_title(f"Loss — fold {fold}")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()

    # ── Panel 2: Accuracy ─────────────────────────────────────────────────────
    axes[1].plot(eps, history["train_accu"], label="train")
    axes[1].plot(eps, history["val_accu"],   label="val")
    axes[1].set_title(f"Accuracy — fold {fold}")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    # ── Panel 3: Window-level confusion matrix ────────────────────────────────
    # Note: this is window-level for one subject — use only for debugging.
    # The scientifically meaningful confusion matrix is the post-LOSO
    # subject-level one computed in the main block after all folds finish.
    if len(y_true) > 0 and len(y_pred) > 0:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(
            ax=axes[2], cmap="Blues")
        axes[2].set_title(f"Window predictions — fold {fold}")
    else:
        axes[2].axis("off")
        axes[2].text(0.5, 0.5, "no window predictions",
                     ha="center", va="center", transform=axes[2].transAxes)

    plt.suptitle(f"Fold: {fold}", fontsize=13, y=1.01)
    plt.tight_layout()

    # ── Save ──────────────────────────────────────────────────────────────────
    fold_dir = os.path.join(out_dir, f"{fold}_{time_now}")
    os.makedirs(fold_dir, exist_ok=True)
    path = os.path.join(fold_dir, f"{fold}_{test_sub}_{time_now}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  plot saved → {path}")


def plots_loso_summary(results_df, out_dir, classes=("AD","CN","FTD")):
    """
    Called ONCE after all LOSO folds finish.
    Saves a 2-panel summary:
      Panel 1 — subject-level confusion matrix across all 88 subjects
      Panel 2 — per-subject correct/wrong bar chart

    Parameters
    ----------
    results_df : DataFrame with columns: subject, true_label, pred_label, correct
    out_dir    : root results directory
    classes    : class names
    """
    os.makedirs(out_dir, exist_ok=True)

    y_true_all  = results_df["true_label"].tolist()
    y_pred_all  = results_df["pred_label"].tolist()
    overall_acc = results_df["correct"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # ── Panel 1: Subject-level confusion matrix ───────────────────────────────
    cm = confusion_matrix(y_true_all, y_pred_all, labels=list(range(len(classes))))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=axes[0], cmap="Blues")
    axes[0].set_title(f"Subject-Level Confusion Matrix\n"
                      f"Overall accuracy: {overall_acc:.3f} "
                      f"({results_df['correct'].sum()}/{len(results_df)})")

    # ── Panel 2: Per-subject bar chart ────────────────────────────────────────
    subjects = results_df["subject"].tolist()
    corrects = results_df["correct"].tolist()
    true_labels = results_df["true_label"].tolist()

    # colour by disease group so you can see if errors cluster in one class
    color_map = {0: "#E53935", 1: "#43A047", 2: "#1E88E5"}  # AD=red, CN=green, FTD=blue
    bar_colors = [color_map[t] if c else "#BDBDBD"
                  for t, c in zip(true_labels, corrects)]
    # correct → disease colour, wrong → grey

    axes[1].bar(range(len(subjects)), corrects, color=bar_colors, width=0.7)
    axes[1].axhline(overall_acc, ls="--", color="black", lw=1.2,
                    label=f"mean {overall_acc:.3f}")
    axes[1].set_xticks(range(len(subjects)))
    axes[1].set_xticklabels(subjects, rotation=90, fontsize=6)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("correct (1) / wrong (0)")
    axes[1].set_title("Per-Subject Result\n"
                      "colour = true class (grey = wrong prediction)\n"
                      "red=AD  green=CN  blue=FTD")
    axes[1].legend()

    plt.suptitle("LOSO Summary", fontsize=14)
    plt.tight_layout()

    path = os.path.join(out_dir, f"loso_summary_{time_now}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  LOSO summary plot saved → {path}")
    print("graphs plotted and saved!")
     

def single_loader(subject_map,sub_id,M_star=None,batch_sz=32):

    df,label = subject_map[sub_id]

    w,l = load_subject(df,label)
    
    if M_star is not None:
        w = reimann_whiten(w, M_star)
    f = np.stack([extract_all_features_fast(win, FS) for win in w]).astype(np.float32)

    ds = OpenNeurodataset(w,f,l)

    return DataLoader(ds,batch_sz,False,num_workers=2)


def get_args():

    p = argparse.ArgumentParser(description="argument parsing for multiple experiments")

    p.add_argument("--data_path",type=str,default="dataset/BCICIV_2a_all_patients.csv")
    p.add_argument("--fs",type=float,default=500.0,help="sampling  freq")
    p.add_argument("--n_channels",type=int,default=19)
    p.add_argument("--n_classes",type=int,default=3)
    p.add_argument("--batch_sz",type=int,default=32)
    p.add_argument("--train_frac",type=float,default=0.80,help="fraction used for training,intrasubject")
    p.add_argument("--dropout",type=float,default=0.50)
    p.add_argument("--red_ratio",type=int,default=2)
    p.add_argument("--in_channels",type=int,default=1)
    p.add_argument("--n_qubits",type=int,default=4)
    p.add_argument("--use_hamil",action="store_true")
    p.add_argument("--n_layers",type=int,default=3,help="no of mamba layers")
    p.add_argument("--band_freqs",type=float,nargs="+",default=None)
    p.add_argument("--lambda_reg",type=float,default=0.01)
    p.add_argument("--n_epochs",type=int,default=50)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--dataset",type=str,default="/home/ganeshka/MICCAI/ds004504-download/derivatives")
    p.add_argument("--weight_decay",type=float,default=1e-3)
    p.add_argument("--subject_specific",action="store_true")
    p.set_defaults(subject_specific=True)
    p.add_argument("--split_stream",action="store_true")
    p.set_defaults(split_stream=False)
    p.add_argument("--patience",type=int,default=10)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out_dir",type=str,default="results")
    p.add_argument("--device",type=str,choices=["cpu","cuda"],default='cpu')
    p.add_argument("--use_riemann",action="store_true")
    p.set_defaults(use_riemann=True)
    p.add_argument("--data_match",type=str,default="/home/ganeshka/MICCAI/ds004504-download/parts.tsv")
    p.add_argument("--file_tree",type=str,default="/home/ganeshka/MICCAI/ds004504-download/derivatives")
    p.add_argument("--d_model",type=int,default=64)
    p.add_argument("--d_state",type=int,default=16)
    p.add_argument("--seq_len",type=int,default=8)
    return p.parse_args()


if __name__ =="__main__":

    args = get_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = args.device

    print("using device is : ",device)

    parts = pd.read_csv(args.data_match,sep="\t")

    data_dir = Path(args.file_tree)

    cleaner = Datacleaner(args.data_match,args.file_tree)

    sub_list = cleaner.get_subjects_list()

    subset_subjects = random.sample(sub_list,len(sub_list)//4)

    print(subset_subjects)

    global subject_csv_map

    subject_csv_map={}

    for sub_id,merged_df in cleaner.process(sub_list):

        group = merged_df["Group"].iloc[0]

        if group not in LABLE_MAP:
            print("this group is not there in the map : ",group)
            continue
        
        label = LABLE_MAP[group]
        subject_csv_map[sub_id]= (merged_df,label)

    
    class_buckets = defaultdict(list)

    for sub_id,(df,label) in subject_csv_map.items():

        class_buckets[label].append(sub_id)

    min_subs = min(len(v) for v in class_buckets.values())

    print(f"total subjects : {sub_list} ")
    print(f"subjects in each class : { {k:len(v) for k,v in class_buckets.items()}}")
    print(f"safe possible number to sample  : {min_subs} ")


    model_args = dict(
        n_classes   = 3,
    n_channels  = 19,
    dropout     = args.dropout,
    red_ratio   = args.red_ratio,
    in_channels = 1,
    d_model     = 32,   
    n_layers    = 1,     
    d_state     = 16,    
    seq_len     = 4,     
    t_max       = WIN_SAMPLES,
    lambda_reg  = args.lambda_reg,
    n_feats = 1095,
    feat_dim=128,
    )

    train_args= dict(
        epochs       = args.n_epochs,
        lr           = args.lr,
        weight_decay = args.weight_decay,
        patience     = args.patience,
    )



    balanced_bucket = {} 

    for k,v in class_buckets.items():

        sample = random.sample(v,min_subs)

        balanced_bucket[k]= sample

    
    n_folds = min_subs

    folds = []

    for i in range(n_folds):

        test_subs = [balanced_bucket[cls][i] for cls in sorted(balanced_bucket)]

        folds.append(test_subs)

    
    all_subjects = list(subject_csv_map.keys())

    subjects_subset = random.sample(all_subjects,len(all_subjects)//4)

    print(len(all_subjects))

    loso_res = []

    
    for fold_idx,test_subs in enumerate(folds):
        model =MAMBANET(**model_args).to(device)


        fold_sub_map = {k:v for k,v in  subject_csv_map.items() if k not in test_subs} 

        


        train_subs = list(fold_sub_map.keys())
        val_subjects   = []
        inner_class_buckets = defaultdict(list)
        for s in train_subs:
            _, lbl = subject_csv_map[s]
            inner_class_buckets[lbl].append(s)

        for cls, subs in inner_class_buckets.items():
            val_subjects.append(random.choice(subs))

        train_only_map = {k: v for k, v in fold_sub_map.items()
                          
                  if k not in val_subjects}
        val_only_map   = {k: v for k, v in fold_sub_map.items()
                          if k in val_subjects}

        train_load,train_weights,M_star = loop_train_loader(train_only_map,args.batch_sz,None,args.use_riemann,True,True)
        val_load,val_weights,_ = loop_train_loader(val_only_map,args.batch_sz,M_star,args.use_riemann,True,True)
        # train_ds = train_load.dataset
        # n_val = int(0.15 * len(train_ds))
        # n_train = len(train_ds)- n_val
        # train_split,val_split = random_split(train_ds,[n_train,n_val])

        # inner_train_loader = DataLoader(train_split,batch_size=32,shuffle=True,num_workers=4)
        # inner_val_loader = DataLoader(val_split,batch_size=32,shuffle=False,num_workers=4)

        history,best_val_acc = train_model(model,train_load,val_load,device,train_weights,**train_args)
        
        for test_sub in test_subs:

            print(f" current fold {fold_idx+1}/{len(folds)} and test sub now is {test_sub}")

            # training only map
            
            sing_loader = single_loader(subject_csv_map,test_sub,M_star=M_star)
            pred,true,conf = evaluate_subject(model,sing_loader,device)
             
            correct = int(pred==true)
            

            y_true_windows,y_pred_windows = testing(model,sing_loader,device)
            plots(history=history,y_true=y_true_windows,y_pred=y_pred_windows,out_dir=args.out_dir,fold=str(test_sub),test_sub=test_sub)

            loso_res.append({"fold": fold_idx+1, "subject": test_sub ,"true_label": true, "pred_label": pred,
                 "correct": correct, "best_window_accu": best_val_acc})
            
            print(f" sub : {test_sub} | true = {true} | pred = {pred} ==> {'YES' if true==pred else 'NO'}")

        os.makedirs(args.out_dir,exist_ok=True)

        pd.DataFrame(loso_res).to_csv(os.path.join(args.out_dir,f"FOLD_{fold_idx}_loso_{test_subs}.csv"),index=False,mode='w')

    results_df = pd.DataFrame(loso_res)
    plots_loso_summary(results_df=results_df,out_dir=args.out_dir)

    print("pipeline completed !!")






