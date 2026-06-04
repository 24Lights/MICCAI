from pathlib import Path
import os
import mne
import warnings
import pandas as pd


warnings.filterwarnings("ignore",category=RuntimeWarning,message=".*boundary.*")
class Datacleaner:

    def __init__(self,path2,file_tree):

        self.second = self.load_second(path2)
        self.file_tree = file_tree

    def load_second(self,path2):

        df = pd.read_csv(path2,sep="\t")
        df.columns = df.columns.str.strip()
        df["participant_id"]=df["participant_id"].astype(str).str.strip().str.zfill(3)
        return df

        # f_dir={}
        # data2 = pd.read_csv(path2,sep="\t")
        # data2.columns = data2.columns.str.strip()
        # data2["participant_id"]=data2["participant_id"].astype(str).str.strip().str.zfill(3)
    
        # for root,dir,files in os.walk(path1):
            
        #     for file in files:
        #         if file.endswith(".set"):
        #             path = os.path.join(root,file)
        #             obj  = Path(path)
        #             id = obj.parts[-3][-3:]       
        #             data_raw= mne.io.read_raw_eeglab(path)
        #             data = data_raw.to_data_frame()
        #             data["participant_id"]=id
        #             merged=pd.merge(left=data,right=data2,on="participant_id",how='left')
        #             f_dir[id]=merged

    def process_single(self,eeg_path):

        obj=Path(eeg_path)

        folder = obj.parts[-3]
        sub_id = folder.split("-")[-1].strip().zfill(3)
        data_raw = mne.io.read_raw_eeglab(eeg_path,verbose=False)
        data = data_raw.to_data_frame()
        data["participant_id"]=sub_id
        merged = pd.merge(left = data,right =self.second , on = "participant_id", how = "left" )

        return sub_id,merged
    
    def process(self,sub_list):

        for root,_,files in os.walk(self.file_tree):

            for file in files:

                if file.endswith(".set"):



                    path = os.path.join(root,file)
                    obj = Path(path)

                    sub_id = obj.parts[-3]
                    id = sub_id.split("-")[-1].strip().zfill(3)

                    if id in sub_list:
                        yield self.process_single(path)
                    else:
                        continue

    def get_file_len(self,path):

        raw_data = mne.io.read_raw_eeglab(path,verbose=False,preload=False)
        n_samples = raw_data.n_times

        return n_samples
    
    def get_max(self):

        maxx= 0

        for root,_,files in os.walk(self.file_tree):

            for file in files:

                if file.endswith(".set"):

                    path = os.path.join(root,file)
                
                    length = self.get_file_len(path)

                    maxx = max(maxx,length)

        return maxx
    
    def get_subjects_list(self):

        nums_list= []

        for root,dir,files in os.walk(self.file_tree):

            for file in files:

                if file.endswith(".set"):

                    path = os.path.join(root,file)
                    obj = Path(path)
                    folder = obj.parts[-3]
                    sub_id = folder.split("-")[-1].strip().zfill(3)

                    nums_list.append(str(sub_id))
        
        return nums_list








        

    



















