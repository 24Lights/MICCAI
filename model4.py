from datetime import datetime
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from torch.nn.modules.module import Module
from torch.utils.data import DataLoader,Dataset
import random
import pennylane as qml
from tqdm import tqdm
from scipy.signal import butter,filtfilt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
from sklearn.covariance import LedoitWolf
import time


from pyriemann.estimation import Covariances
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm
import argparse

time_now = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")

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

class Hamil_embed(torch.nn.Module):

    def __init__(self, n_qubits,band_freqs=None,*args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.n_qubits = n_qubits
        self.default_freqs = torch.tensor(
            [10.0,10.0,12.0,20.0,25.0,8.0,4.0,35.0,50.0],dtype=torch.float32
        )

        if band_freqs is None:

            freqs = self.default_freqs[:n_qubits]
            # e^(-i*H*X[)k])
            # e^*(i*x[k]/2)+e^(-I.x[k])/2
            #


        else:
            freqs = torch.tensor(band_freqs,dtype=torch.float32)

        self.freqs = torch.nn.Parameter(freqs)

        self.phi = torch.nn.Parameter(torch.zeros(n_qubits))

    def forward(self,x):
        for k in range(self.n_qubits):
            angle = 2.0*self.freqs[k]*x[k]
            qml.Rot(self.phi[k],angle,-self.phi[k],wires=k) # 3 rotations , rz(tita),ry(beta),rz(alpha)

class CS_SE(torch.nn.Module):

    def __init__(self,n_channels,red_ratio,*args,**kwargs):

        super().__init__(*args,**kwargs)

        self.cs = CSE(n_channels=n_channels,red_ratio=red_ratio)
        self.ss = SSE(n_channels=n_channels)

    def forward(self,x):

        return self.cs(x)+self.ss(x)

class QVC(torch.nn.Module):

    def __init__(self,n_qubits,n_layers,*args,**kwargs):


        super().__init__(*args,**kwargs)

        self.n_qubits = n_qubits
        self.n_layers = n_layers

        self.hamil_embed = Hamil_embed(self.n_qubits)

        self.weights = torch.nn.Parameter(torch.randn(self.n_layers,self.n_qubits))

    def forward(self,x):

        self.hamil_embed(x)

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

    nyq = fs/2

    b,a = butter(order,[low/nyq,high/nyq],btype="band")

    axis = -1 if data.ndim==1 else 1

    return filtfilt(b,a,data,axis=axis).astype(np.float32)

def compute_epoch_covar(epochs,regularization = 'ledoit_wolf',reg_param = 0.001):

    

    cov_est = LedoitWolf().fit
    covs = np.array([cov_est(epoch.T).covariance_ for epoch in epochs])
    return covs

def fit_reimann_mean(train_epochs, regularization='ledoit_wolf', reg_param=0.001):

    covs = compute_epoch_covar(train_epochs,regularization,reg_param)

    eps = 1e-6

    n_channels=covs.shape[1]
    covs = covs+eps * np.eye(n_channels)
    M_star = mean_riemann(covs)

    return M_star

def reimann_whiten(epochs,M_star):

    w = invsqrtm(M_star)
    whitened = np.einsum('ij,njt->nit',w,epochs).astype(np.float32)
    return whitened

def split_sub_uni(x,fs=250):

    x_motor = bandpass_filter(x,8.0,30.0,fs,4)
    x_uni = bandpass_filter(x,1.0,40.0,fs,4)

    return x_motor,x_uni

class BCICdataset(Dataset):
    


    def __init__(self,df,fs=200,split_stream=False,M_star=None,*args,**kwargs):

        super().__init__(*args,**kwargs)

        map = {"left":0,"right":1,"foot":2,"tongue":3}
        data = df.copy()

        self.eeg_cols = [c for c in data.columns if c.startswith("EEG")]
        self.n_channels = len(self.eeg_cols)

        self.split_stream = split_stream

        data["label_int"] = data["label"].map(map)

        grouped = data.groupby(['patient','epoch'])

        self.t_max = grouped.size().min()

        motor,univ,raw,y,p = [],[],[],[],[]

        raw_epochs=[]


        for (id,epoch),temp in grouped:

            if epoch < 0:
                continue

            temp = temp.sort_values("time")
            x = temp[self.eeg_cols].values.T.astype(np.float32) # C,T

            x = x[:,:self.t_max]

            if self.split_stream:
                xm,xu = split_sub_uni(x,fs)
                motor.append(xm)
                univ.append(xu)
            else:
                raw.append(x)


            y.append(temp["label_int"].iloc[0])
            p.append(id)

        raw_epochs = np.array(raw,dtype=np.float32)

        if M_star is not None:

            print(f"reiman appllying")

            normed_epochs = reimann_whiten(raw_epochs,M_star)
        
        else:
            mean = raw_epochs.mean(axis=2,keepdims=True)
            std = raw_epochs.std(axis=2,keepdims=True)+1e-8

            normed = ((raw_epochs-mean)/std).astype(np.float32)
        y_arr = np.array(y,dtype=np.float32)
        self.y = torch.tensor(y_arr,dtype=torch.long)
        self.patient_ids = np.array(p)

        if self.split_stream:

            self.x_sub = torch.tensor(np.array(motor)).unsqueeze(1)
            self.x_univ = torch.tensor(np.array(univ)).unsqueeze(1)

        else:
            self.x_raw = torch.tensor(np.array(raw)).unsqueeze(1)

    def __len__(self):

        return len(self.y)
    
    def __getitem__(self, key):
        
        if self.split_stream:
            return self.x_sub[key],self.x_univ[key],self.y[key]
        return self.x_raw[key],self.y[key]


def extract_raw_epochs(df,eeg_cols,t_max):

    epochs = []
    grouped = df.groupby(['patient','epoch'])

    for (_,epoch),temp in grouped:

        if epoch<0:
            continue
        
        temp = temp.sort_values("time")
        x=temp[eeg_cols].values.T.astype(np.float32)
        x=x[:,:t_max]
        epochs.append(x)

    return np.array(epochs,dtype=np.float32)


class HamilEmbed(torch.nn.Module):

    def __init__(self,n_qubits,band_freqs=None,*args,**kwargs):
        super().__init__(*args,**kwargs)

        def_freqs = [10.0,10.0,12.0,20.0,8.0,4.0,35.0,50.0]
        def_freqs = [f*0.1 for f in def_freqs]
        self.n_qubits = n_qubits

        if band_freqs is None:

            freqs=def_freqs
        else:
            freqs = band_freqs

        self.register_buffer("freqs",torch.tensor(freqs,dtype=torch.float32))

        self.phi = torch.nn.Parameter(torch.randn(self.n_qubits)*0.1)

    # def embed(self,x):

    #     for k in range(self.n_qubits):

    #         angle = 2*self.freqs[k]*x[k]

    #         qml.Rot(self.phi[k],angle,-self.phi[k],wires=k)

class VQC(torch.nn.Module):

    def __init__(self,n_qubits,n_layers,use_hamil,band_freqs=None,*args,**kwargs):
        super().__init__(*args,*kwargs)

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.use_hamil = use_hamil

        n_pairs = self.n_qubits*(self.n_qubits-1)//2

        self.n_out = self.n_qubits + n_pairs

        self.weights = torch.nn.Parameter(torch.randn(self.n_layers,self.n_qubits)*2*np.pi)
        self.weights2 = torch.nn.Parameter(torch.randn(self.n_layers,self.n_qubits,3)*2*np.pi)


        self.ham_emb = HamilEmbed(self.n_qubits,band_freqs)

        dev = qml.device('default.qubit',wires=self.n_qubits)


        @qml.qnode(dev,interface="torch",diff_method="backprop")

        def circuit(inputs,weights,phi,freqs):

            if use_hamil:

                for k in range(self.n_qubits):
                    angle = 2*freqs[k]*inputs[k]
                    qml.Rot(phi[k],angle,-phi[k],wires=k)
            
            else:

                for k in range(self.n_qubits):
                    qml.RY(inputs[k],wires=k)

            

            for l in range(self.n_layers):

                # for i in range(self.n_qubits):

                #     qml.CNOT(wires=[i,(i+1)%self.n_qubits])

                for i in range(self.n_qubits-1):

                    qml.CNOT(wires=[i,(i+1)])
                    

                # for i in range(self.n_qubits):

                #     qml.RY(weights[l,i],wires=i)

                for i in range(self.n_qubits):
                    qml.RZ(weights[l,i,0],wires=i)
                    qml.RY(weights[l,i,1],wires=i)
                    qml.RX(weights[l,i,2],wires=i)


            single = [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

            pairs = [qml.expval(qml.PauliZ(i)@qml.PauliZ(j)) for i in range(self.n_qubits) for j in range(i+1,self.n_qubits)]

            return tuple(single+pairs)
        

        self.circuit = circuit

    def forward(self,x):

        raw = self.circuit(x,self.weights2,self.ham_emb.phi,self.ham_emb.freqs)
        out = torch.stack(list(raw)).float()
        # print("out shape : ",out.shape)

        return out
 
class QEEGNET(torch.nn.Module):

    def __init__(self,n_qubits=9,n_classes=4,n_layers=4,n_channels=22,dropout=0.25
                 ,red_ratio=2,in_channels=1,use_hamil=True,band_freqs=None,lambda_reg=0.01,t_max=1000,*args,**kwargs):
        
        super().__init__(*args,**kwargs)

        self.lambda_reg=lambda_reg
        self.n_qubits = n_qubits

        self.cnn = Convmodule(in_channels,n_channels,red_ratio,dropout,t_max=t_max)

        self.pre_quant = torch.nn.Sequential(torch.nn.Linear(self.cnn.flatten_sz,n_qubits)
                                             ,torch.nn.Tanh())
        
        self.vqc = VQC(n_qubits,n_layers,use_hamil,band_freqs)

        self.final_head = torch.nn.Linear(self.vqc.n_out,n_classes)

    def forward(self,x):

        feats = self.cnn(x)
        # print("feats shape:", feats.shape)

        encoding = self.pre_quant(feats)
        # print("ENCODING STATS (MIN,MAX,STD) ", encoding.min(), encoding.max(), encoding.std())
        # encoding_cpu=encoding.cpu()
        all_rows = [self.vqc(encoding[i]) for i in range(encoding.shape[0])]
        # q_out = torch.stack(all_rows,dim=0).float().to(feats.device) # b,n_out
        q_out = torch.stack(all_rows,dim=0).float()
        print("q_out shape : ",q_out.shape)
        # q_out = self.vqc(encoding).float()

        logits = self.final_head(q_out)

        z_vals = q_out[:,:self.n_qubits]

        return logits,z_vals   

def loss_fn(logits,z_vals,targets,criteria,lambda_reg):

    cross_entro_loss = criteria(logits,targets)
    avg_variance = z_vals.var(dim=0).mean()

    # total = cross_entro_loss - lambda_reg*avg_variance
    total = cross_entro_loss

    return total,cross_entro_loss.item(),avg_variance.item()

def set_loader_insubject(path,sub_id,batch_sz=32,train_frac=0.75,split_stream=False,fs=200,use_reimann=True):

    data = pd.read_csv(path)

    pat_df = data[(data["patient"]==sub_id) & (data["epoch"]>=0)].copy()

    epochs = sorted(pat_df["epoch"].unique())

    n_train = int(len(epochs)*train_frac)

    train_df = pat_df[pat_df["epoch"].isin(epochs[:n_train])]
    test_df = pat_df[pat_df["epoch"].isin(epochs[n_train:])]

    t_max = pat_df.groupby(["patient","epoch"]).size().min()

    eeg_cols = [c for c in data.columns if c.startswith("EEG")]

    M_star = None

    if use_reimann:
        train_raw = extract_raw_epochs(train_df,eeg_cols,t_max)

        M_star=fit_reimann_mean(train_raw)

    

    train_set = BCICdataset(train_df,fs,split_stream,M_star)
    test_set = BCICdataset(test_df,fs,split_stream,M_star)

    train_loader = DataLoader(train_set,batch_size=batch_sz,shuffle=True,num_workers=4,drop_last=False)
    test_loader = DataLoader(test_set,batch_size=batch_sz,shuffle=False,num_workers=4,drop_last=False)

    return train_loader,test_loader

def set_loaders_multi_sub(path,batch_sz,split_stream=False,fs=200,use_reimann=True):

    random.seed(42)

    data = pd.read_csv(path)

    pat_ids = list(data["patient"].unique())
    
    train_ids = random.sample(pat_ids,7)
    remain = [p for p in pat_ids if p not in train_ids]

    val_ids = [remain[0]]
    test_ids = [remain[1]]


    eeg_cols = [c for c in data.columns if c.startswith("EEG")]
    train_raw_df = data[data["patient"].isin(train_ids)]
    t_max = train_raw_df.groupby(["patient","epochs"]).size().min()

    M_star = None

    if use_reimann:

        train_raw = extract_raw_epochs(train_raw_df,eeg_cols,t_max)
        M_star=fit_reimann_mean(train_raw)


    train_ds = BCICdataset(data[data["patient"].isin(train_ids)],fs=fs,split_stream=split_stream,M_star=M_star)
    val_ds = BCICdataset(data[data["patient"].isin(val_ids)],fs=fs,split_stream=split_stream,M_star=M_star)
    test_ds=BCICdataset(data[data["patient"].isin(test_ids)],fs=fs,split_stream=split_stream,M_star=M_star)

    train_loader = DataLoader(train_ds,batch_size=batch_sz,num_workers=4,shuffle=True,drop_last=False)
    val_loader = DataLoader(val_ds,batch_size=batch_sz,num_workers=4,shuffle=False,drop_last=False)
    test_loader = DataLoader(test_ds,batch_size=batch_sz,num_workers=4,shuffle=False,drop_last=False)

    return train_loader,val_loader,test_loader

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

            sz = len(batch)

            if sz==3 : # this means we used split_stream
                x_s,x_u,y = batch

                x= torch.cat([x_s,x_u],dim=1).to(device)
                y=y.to(device)
            
            else:
                x,y = batch
                x= x.to(device)
                y=y.to(device)

            if is_training:

                optimizer.zero_grad()
            
            logits,z_vals = model(x)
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


def train_model(model,train_loader,val_loader,device,epochs=200,lr=3e-4,weight_decay=1e-5,patience=25):

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    cnn_params =list(model.cnn.parameters()) + list(model.pre_quant.parameters())
    vqc_params= list(model.vqc.parameters())
    optimizer = torch.optim.AdamW(
        [{'params':cnn_params,'lr':lr,'weight_decay':weight_decay},
         {'params':vqc_params,'lr':5e-2,'weight_decay':weight_decay}] )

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
    best_model = None
    wait = 0

    for epoch in tqdm(range(1,epochs+1),desc="training"):

        tl,tc,tv,ta = run(model,train_loader,criterion,optimizer,device,True)
        vl,vc,vv,va = run(model,val_loader,criterion,None,device,False)

        scheduler.step()

        for k,v in zip(hist_keys,[tl,tc,tv,ta,vl,vc,vv,va]):

            history[k].append(v)

        if va>best_val_accu:
            best_val_accu=va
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

        if len(batch)==3:
            x_m,x_y,y = batch
            x= torch.cat([x_m,x_y],dim=1).to(device)
            y = y.to(device)

        else:
            x,y = batch
            x=x.to(device)
            y = y.to(device)

        logits,_ = model(x)
        total_loss += criterion(logits,y).item()*len(y)
        total+=len(y)

        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())

    accuracy = sum(p==t for p,t in zip(y_pred,y_true))/total

    print(f"TEST LOSS : {total_loss/total:.4f}| TEST AACCURACY : {accuracy:.2f}")
    return y_true,y_pred


def plots(history,y_true,y_pred,out_dir):

    os.makedirs(out_dir,exist_ok=True)

    classes = ["left", "right", "foot", "tongue"]
    sub = history['sub']
    eps = range(1,len(history["train_l"])+1)

    fig,axes = plt.subplots(1,3,figsize=(18,5))

    axes[0].plot(eps,history["train_l"],label="train")
    axes[0].plot(eps,history["val_l"],label="val")
    axes[0].set_title(f"total loss sub {sub} ")
    axes[0].legend()

    axes[1].plot(eps,history["train_accu"],label="train")
    axes[1].plot(eps,history["val_accu"],label="val")
    axes[1].set_title(f"total accuracy sub {sub} ")
    axes[1].legend()

    cm = confusion_matrix(y_true,y_pred)
    ConfusionMatrixDisplay(cm,display_labels=classes).plot(ax=axes[2],cmap="Blues")
    axes[2].set_title(f"confusion matrixx sub  {sub}")


    plt.tight_layout()


    sub_dir_name = f"{sub}_{time_now}"
    sub_dir_path = os.path.join(out_dir,sub_dir_name)
    os.makedirs(sub_dir_path,exist_ok=True)
    file_name = f"subject_specific_{sub}_{time_now}.png"
    path = os.path.join(sub_dir_path,file_name)
    plt.savefig(path,dpi=300)
    plt.close()

    print("graphs plotted and saved!")

       

def get_args():

    p = argparse.ArgumentParser(description="argument parsing for multiple experiments")

    p.add_argument("--data_path",type=str,default="dataset/BCICIV_2a_all_patients.csv")
    p.add_argument("--fs",type=int,default=250,help="sampling  freq")
    p.add_argument("--n_channels",type=int,default=22)
    p.add_argument("--n_classes",type=int,default=4)
    p.add_argument("--batch_sz",type=int,default=32)
    p.add_argument("--train_frac",type=float,default=0.80,help="fraction used for training,intrasubject")
    p.add_argument("--dropout",type=float,default=0.50)
    p.add_argument("--red_ratio",type=int,default=2)
    p.add_argument("--in_channels",type=int,default=1)
    p.add_argument("--n_qubits",type=int,default=4)
    p.add_argument("--use_hamil",action="store_true")
    p.add_argument("--n_layers",type=int,default=2,help="no of quantum layers")
    p.add_argument("--band_freqs",type=float,nargs="+",default=None)
    p.add_argument("--lambda_reg",type=float,default=0.01)
    p.add_argument("--n_epochs",type=int,default=300)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--weight_decay",type=float,default=1e-5)
    p.add_argument("--subject_specific",action="store_true")
    p.set_defaults(subject_specific=True)
    p.add_argument("--split_stream",action="store_true")
    p.set_defaults(split_stream=False)
    p.add_argument("--patience",type=int,default=50)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out_dir",type=str,default="results")
    p.add_argument("--device",type=str,choices=["cpu","cuda"],default='cpu')
    p.add_argument("--use_riemann",action="store_true")
    p.set_defaults(use_riemann=True)

    return p.parse_args()


if __name__ =="__main__":

    args = get_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = args.device

    print("using device is : ",device)

    split_stream = (args.in_channels==2)

    model_args = dict(
        n_qubits= args.n_qubits,
        n_classes= args.n_classes,
        n_layers  = args.n_layers,
        n_channels= args.n_channels,
        dropout = args.dropout,
        red_ratio = args.red_ratio,
        in_channels= args.in_channels,
        use_hamil= args.use_hamil,
        band_freqs = args.band_freqs,
        lambda_reg= args.lambda_reg,
    )

    train_args= dict(
        epochs       = args.n_epochs,
        lr           = args.lr,
        weight_decay = args.weight_decay,
        patience     = args.patience,
    )

    if args.subject_specific:

        data = pd.read_csv(args.data_path)
        subjects = sorted(data["patient"].unique())

        rows = []
        first_loader, _ = set_loader_insubject(args.data_path, subjects[0], args.batch_sz,
                                           args.train_frac, split_stream, args.fs,args.use_riemann)
        model = QEEGNET(t_max=first_loader.dataset.t_max, **model_args).to(device)

        for sub in subjects:

            print("subject bno ",sub)

            train_loader,val_loader = set_loader_insubject(args.data_path,sub,args.batch_sz
                                                           ,args.train_frac,split_stream,args.fs)
            
            # model = QEEGNET(t_max=train_loader.dataset.t_max,**model_args).to(device)

            history,best_accu = train_model(model,train_loader,val_loader,device,**train_args)
            history['sub']=sub
            y_true,y_pred = testing(model,val_loader,device)

            plots(history,y_true,y_pred,args.out_dir)

            rows.append({"subj":sub,"best_accu":best_accu})

            train_args["lr"]= args.lr*0.1

        total_sumary = pd.DataFrame(rows)
        print("overall mean accuracy :",f"{total_sumary['best_accu'].mean():.2f}")
        os.makedirs(args.out_dir,exist_ok=True)
        total_sumary.to_csv(os.path.join(args.out_dir,"summary.csv"),index=False)

        model_ckpt = os.path.join(args.out_dir, "SubSpec_Apr_15_4.pt")
        torch.save(model.state_dict(), model_ckpt)

        

    else:

        dummy_loader,_ ,_ =set_loaders_multi_sub(args.data_path,args.batch_sz,True,)
        
        train_loader,val_loader,test_loader =set_loaders_multi_sub(
            args.data_path,args.batch_sz,split_stream,args.fs,
        )

        model = QEEGNET(t_max=train_loader.dataset.t_max,**model_args).to(device)

        history,_=train_model(model,train_loader,val_loader,device,**train_args)
        y_true,y_pred = testing(model,test_loader,device)
        plots(history,y_true,y_pred,args.out_dir)

        model_ckpt = os.path.join(args.out_dir, "NOSubSpec_Apr_15_1.pt")
        torch.save(model.state_dict(), model_ckpt)

    print("pipeline completed !!")




            








