import pandas as pd
import os
import mne

shapes = []

label_set = pd.read_csv("/home/ganeshka/MICCAI/ds004504-download/participants.tsv",sep="\t")


for root,dir,files in os.walk("/home/ganeshka/MICCAI/ds004504-download/derivatives"):

    # print("root is : ",root)
    # print("dir is : ",dir)
    # print("files is : ",files)
    os.makedirs(f"/home/ganeshka/MICCAI/ds004504-download//separated",exist_ok=True)


    for file in files:

    

        if file.endswith(".set"):
            

            path = os.path.join(root,file)

            data_raw = mne.io.read_raw_eeglab(path) 

            data = data_raw.to_data_frame()
            # print(f"{root}/separated/{file}_upd.csv")

            merged = data
        
            data.to_csv(f"/home/ganeshka/MICCAI/ds004504-download//separated/{file}_upd.csv",index=False)







