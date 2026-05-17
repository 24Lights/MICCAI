import numpy as np
import pandas as pd
import pennylane as qml
import torch
import os
from torch.utils.data import DataLoader,Dataset
import random
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
import tqdm
from tqdm import tqdm
import time


class CSE(torch.nn.Module):

    """
    channel se, squeeze timea nd excite channels
    """
    def __init__(self,red_ratio,n_channels):

        super().__init__()

        self.red_channels = n_channels//red_ratio
        self.fc1 = torch.nn.Linear(n_channels,self.red_channels)
        self.fc2 = torch.nn.Linear(self.red_channels,n_channels)
        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self,x):



        b,c,t = x.size()

        # squeeze time
        z = x.mean(dim=2) # b,c
        f1_out = self.fc1(z) # b,red_c
   
        f2_out = self.sigmoid(self.fc2(self.relu(f1_out))) # b,c

        return torch.mul(x, f2_out.unsqueeze(2)) # b,c,t
    
class SSE(torch.nn.Module):

    """
    spatial se , squeeze channel, excite time
    """

    def __init__(self,channels):

        super().__init__()

        self.conv1d = torch.nn.Conv1d(channels,1,kernel_size=1)
        self.sigmoid= torch.nn.Sigmoid()

    def forward(self,x):
        


        b,c,t = x.size()

        y = self.sigmoid(self.conv1d(x)) # b,1,t

        return x*y # b,c,t
    

class CS_SE(torch.nn.Module):

    def __init__(self,channels,red_ratio):

        super().__init__()

        self.cse = CSE(red_ratio,channels)
        self.sse = SSE(channels)

    def forward(self,x):

        return self.cse(x)+self.sse(x) # b,c,t + b,c,t = b,c,t
    
class Hamil_embedding(torch.nn.Module):

    def __init__(self,n_qubits=9,band_freqs=None):

        super().__init__()

        self.n_qubits = n_qubits


        default_freqs = torch.tensor(
            [10.0,12.0,20.0,25.0,8.0,4.0,35.0,50.0,10.0],
            dtype=torch.float32
        )

        if band_freqs is None:
            freqs = default_freqs[:self.n_qubits]
        else:
            freqs = torch.tensor(band_freqs, dtype=torch.float32)

        self.register_buffer("freqs", freqs)

        self.phi = torch.nn.Parameter(torch.zeros(n_qubits))

    def forward(self, x):

        for k in range(self.n_qubits):

            angle = 2.0 * self.freqs[k] * x[k]

            #   Rot follows (x,y,z) = Rz(z),Ry(y),Rz(x)
            qml.Rot(self.phi[k], angle, -self.phi[k], wires=k)



class CNN(torch.nn.Module):


    def __init__(self,inp_channels,out_channels):
        super().__init__()

        self.layer1 = torch.nn.Sequential(
            torch.nn.Conv2d(inp_channels,out_channels,(1,64),bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ELU(), )
        
        self.dw_conv= torch.nn.Sequential(
            torch.nn.Conv2d(out_channels,2*out_channels,())
        )

    def forward(self):
        pass

class QEEGNET(torch.nn.Module):

    def __init__(self,n_qubits=9,n_classes=4,n_layers=4,n_channels=22,
                 dropout=0.25,band_freqs=None,lambda_reg=0.01):
        
        super().__init__()

        self.lambda_reg = lambda_reg
        self.n_qubits   = n_qubits        

        self.layer1=torch.nn.Sequential(
            torch.nn.Conv2d(1,16,(1,64),bias=False),
            torch.nn.BatchNorm2d(16),
            torch.nn.ELU(),)
        
        self.dw_con = torch.nn.Sequential(
            torch.nn.Conv2d(16,32,(n_channels,1),groups=16,bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.ELU(),
        )

        self.layer2 = torch.nn.Sequential(
            torch.nn.ZeroPad2d((16,17,0,0)),
            torch.nn.Conv2d(32,32,(1,32),bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.ELU(),
            torch.nn.MaxPool2d((1,4)),
            torch.nn.Dropout(dropout),
        )

        self.layer3 = torch.nn.Sequential(
            torch.nn.ZeroPad2d((2,0,0,0)),

            torch.nn.Conv2d(32,32,(1,4),bias=False),
            torch.nn.ELU(),
            torch.nn.AdaptiveAvgPool2d((1,16)),
            torch.nn.Dropout(dropout),
        )

        self.cs_se = CS_SE(32,2)

        self.flatten = 32*16

        self.pre_quantum = torch.nn.Sequential(
            torch.nn.Linear(self.flatten,n_qubits),
            torch.nn.Tanh(),)
        
        self.ham_emb = Hamil_embedding(n_qubits, band_freqs)

       
        self.n_layers = n_layers

        dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _vqc_single(inputs, weights, phi):
            """Runs the circuit for ONE sample. inputs: (n_qubits,)"""
            for k in range(n_qubits):
                angle = 2.0 * self.ham_emb.freqs[k] * inputs[k]
                qml.Rot(phi[k], angle, -phi[k], wires=k)
            for l in range(n_layers):
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i+1) % n_qubits])
                for i in range(n_qubits):
                    qml.RY(weights[l, i], wires=i)
            single = [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
            pairs  = [qml.expval(qml.PauliZ(i) @ qml.PauliZ(j))
                      for i in range(n_qubits) for j in range(i+1, n_qubits)]
            return tuple(single + pairs)

        self._vqc_single = _vqc_single

        # Trainable weights registered as nn.Parameters so they appear in
        # model.parameters() and are updated by the optimizer normally.
        self.vqc_weights = torch.nn.Parameter(
            torch.randn(n_layers, n_qubits) * 0.01
        )
        self.vqc_phi = torch.nn.Parameter(torch.zeros(n_qubits))

        n_pairs     = n_qubits * (n_qubits - 1) // 2
        n_measures  = n_qubits + n_pairs
        self.n_measures = n_measures

        self.head = torch.nn.Linear(n_measures, n_classes)


    def forward(self,x):

        y = self.layer1(x)
        y = self.dw_con(y)
        y = self.layer2(y)
        y = self.layer3(y)
        y = y.squeeze(2)
        y = self.cs_se(y)
        y = y.reshape(y.size(0),-1)
        y = self.pre_quantum(y)


        rows = []
        for i in range(y.shape[0]):
            out = self._vqc_single(y[i], self.vqc_weights, self.vqc_phi)
            rows.append(torch.stack(list(out)))
        q_out = torch.stack(rows, dim=0).float()   # (B, n_measures)

        z_vals = q_out[:, :self.n_qubits]

        logits = self.head(q_out)

        return logits, z_vals

class MainModel(torch.nn.Module);
    
    def __init__(self,use_quantum=True):
        super().__init__()

        # initialisse CNN


    def forward(self,x):
        pass



# DATASET and LOADERS


class BCIC(Dataset):

    def __init__(self,data,t_max=None):

        df = data.copy()
        eeg_cols = [c for c in df.columns if c.startswith("EEG")]
        self.n_channels = len(eeg_cols)

        map = {"left":0,"right":1,"foot":2,"tongue":3}

        df["label_int"] = df["label"].map(map)

        grouped = df.groupby(["patient","epoch"])

        if t_max is None:
            t_max = grouped.size().min()
        
        self.t_max = t_max

        x_list = []
        y_list = []
        p_list = []

        for (pat_id,epoch),temp in grouped:

            if epoch < 0:
                continue

            temp = temp.sort_values("time")
                  
            x = temp[eeg_cols].values.T.astype(np.float32)
            x = (x - x.mean(1,keepdims=True)) / (x.std(1,keepdims=True) + 1e-8)

            x_list.append(x[:, :self.t_max])
            y_list.append(temp["label_int"].iloc[0])
            p_list.append(pat_id)

        self.x = torch.tensor(np.array(x_list), dtype=torch.float32).unsqueeze(1)  
        self.y = torch.tensor(np.array(y_list), dtype=torch.long)
        self.patient_ids = np.array(p_list)

    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, index):
        return self.x[index], self.y[index]
    

def set_loaders_1(path, batch_sz):

    random.seed(42)

    data = pd.read_csv(path)

    pat_ids = list(data["patient"].unique())   

    train_nums = random.sample(pat_ids, 7)

    remain = [p for p in pat_ids if p not in train_nums]

    val_nums  = [remain[0]]
    test_nums = [remain[1]]

    train_data = data[data["patient"].isin(train_nums)]
    val_data   = data[data["patient"].isin(val_nums)]
    test_data  = data[data["patient"].isin(test_nums)]

    train_dataset = BCIC(train_data)
    val_dataset   = BCIC(val_data)
    test_dataset  = BCIC(test_data)

    kw = dict(batch_size=batch_sz, num_workers=4, drop_last=False)

    train_loader = DataLoader(train_dataset, shuffle=True,batch_size=batch_sz,num_workers=4,drop_last=False)
    val_loader   = DataLoader(val_dataset,   shuffle=False,batch_size=batch_sz,num_workers=4,drop_last=False)
    test_loader  = DataLoader(test_dataset,  shuffle=False, batch_size=batch_sz,num_workers=4,drop_last=False)

    return train_loader, val_loader, test_loader

def set_loaders2(path,batch_sz,train_percent):

    df = pd.read_csv(path)

    patients = list(df['patient'].unique())

    for p in patients:

        pat_df = df[df['patient']==p]

        pat_df = pat_df[pat_df['time']>=0] 

        duration = len(list(pat_df['time']))

        train_mark = duration * train_percent


        train_df = pat_df.iloc[:train_mark,:]
        test_df = pat_df.iloc[train_mark:,:]


        






def loss_fn(logits, z_vals, targets, criterion, lambda_reg):

    ce_loss= criterion(logits, targets)
    avg_var_channels= z_vals.var(dim=0).mean()

    return ce_loss - lambda_reg * avg_var_channels, ce_loss.item(), avg_var_channels.item()


def run(model, loader, criterion, optimizer, device,epoch ,training=True):

    model.train() if training else model.eval()
    print("epoch number : ",epoch)
    total_loss, ce_sum, var_sum = 0.0, 0.0, 0.0
    correct, total = 0, 0

    grad = torch.enable_grad() if training else torch.no_grad()

    with grad:

        for x, y in loader:

            x = x.to(device)
            y = y.to(device)

            if training:
                optimizer.zero_grad()
            
            logits, z_vals = model(x)
            loss, ce_val, var_val = loss_fn(logits, z_vals, y, criterion, model.lambda_reg)

            if training:
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            batch_sz = len(y)

            total_loss += loss.item() * batch_sz
            ce_sum     += ce_val * batch_sz
            var_sum    += var_val * batch_sz
            correct    += (logits.argmax(1) == y).sum().item()
            total      += batch_sz

    print("epoch no ",epoch," is completed")
    return (total_loss/total, ce_sum/total, var_sum/total, correct/total)









def train(model, train_loader, val_loader, device,
          epochs=200, lr=3e-4, weight_decay=1e-5, patience=25):

    criterion    = torch.nn.CrossEntropyLoss()
    optimizer    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr*0.001
    )

    record_dict = {k: [] for k in ["train_loss","train_ce","train_var","train_acc",
                                   "val_loss","val_ce","val_var","val_acc"]}
    
    wait      = 0
    best_va   = 0
    best_model = None
    
    with tqdm(range(1,epochs+1),unit="epoch",desc="Training") as pbar:
        for epoch in pbar:
            

            tl,tc,tv,ta = run(model, train_loader, criterion, optimizer, device, epoch,True)
            vl,vc,vv,va = run(model, val_loader,   criterion, None,      device, epoch,False)

            lr_scheduler.step()

            for k, v in zip(["train_loss","train_ce","train_var","train_acc",
                            "val_loss","val_ce","val_var","val_acc"],
                            [tl,tc,tv,ta,vl,vc,vv,va]):
                record_dict[k].append(v)

            if va > best_va:
                best_va    = va
                best_model = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1

            curr_lr = lr_scheduler.get_last_lr()[0]
            if epoch % 5 == 0:

                print(f"  {epoch:>3} | train_loss: {tl:>8.4f} | train_acc: {ta:>6.4f} | "
                    f"val_loss: {vl:>8.4f} | val_acc: {va:>6.4f} | lr: {curr_lr:>8.6f}")

            if wait >= patience:
                print("early stopping")
                break
    
    model.load_state_dict(best_model)
    print(f"best accuracy is : {best_va:6.4f}")

    return record_dict


@torch.no_grad()
def validation(model, val_loader, device):

    model.eval()
    y_true, y_pred = [], []
    criterion = torch.nn.CrossEntropyLoss()
    total_loss, counts = 0.0, 0

    for x, y in val_loader:
        
        x, y = x.to(device), y.to(device)

        logits, _ = model(x)

        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        counts     += len(y)

        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())

    print(f"test loss     : {total_loss/counts:.4f}")

    print(f"test accuracy : {sum(p==t for p,t in zip(y_pred,y_true))/counts*100:.2f}%")

    return y_true, y_pred


def plots(record, y_true, y_pred):

    classes = ["left","right","foot","tongue"]

    eps = range(1, len(record["train_loss"])+1)


    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(eps, record["train_loss"], label="train")
    axes[0].plot(eps, record["val_loss"],   label="val")
    axes[0].set_title("loss curves - total")
    axes[0].legend()

   
    axes[1].plot(eps, record["train_acc"], label="train")
    axes[1].plot(eps, record["val_acc"],   label="val")
    axes[1].set_title("accuracies")
    axes[1].legend()

    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=axes[2], cmap="Blues")
    axes[2].set_title("confusion matrix")

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)   
    plt.tight_layout()
    path = os.path.join(out_dir, "plots_2.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")


if __name__ == "__main__":

    start = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("loading data ")
    train_l, val_l, test_l = set_loaders(
        "/home/ganeshka/MICCAI/dataset/BCICIV_2a_all_patients.csv", 32
    )
    print("loading data done ")
    print("model init ")
    model = QEEGNET(9, 4, 4, 22, 0.25)
    model = model.to(device)   

    print("train start")
    history = train(model, train_l, val_l, device)

    y_true, y_pred = validation(model, test_l, device)
    print("generate plots")
    plots(history, y_true, y_pred)

    out_dir   = "results"
    os.makedirs(out_dir, exist_ok=True)
    model_ckpt = os.path.join(out_dir, "best_model_april12_2.pt")
    torch.save(model.state_dict(), model_ckpt)
    end = time.perf_counter()
    print(f"TOTAL TIME TAKEN IS {end-start:.4f} seconds")