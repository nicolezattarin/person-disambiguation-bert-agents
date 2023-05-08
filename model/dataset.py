from transformers import BertTokenizer
from torch.utils.data import Dataset
import torch
import os

class dataset_text_name(Dataset):

    def __init__(self, folder='../dataset/training_text_name', dataset='train'):

        self.folder = folder

        self.dataset = dataset
        self.X = None
        self.y = None

        self.load_data()

    def load_data(self):
        self.X = torch.load(os.path.join(self.folder, self.dataset + '_X.pt'))
        self.y = torch.load(os.path.join(self.folder, self.dataset + '_y.pt'))

        # strip \n
        self.y = [label.strip() for label in self.y]

        with open(os.path.join(self.folder, 'labels2idx.txt'), 'r') as f:
            self.labels2idx = f.readlines()

        self.labels2idx = {label.split(':')[0]: int(label.split(':')[1]) for label in self.labels2idx}

        self.y = [self.labels2idx[label] for label in self.y]
        self.y = torch.tensor(self.y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, item):
        return [torch.tensor(self.X[item], dtype=torch.int64),
                 torch.tensor(self.y[item], dtype=torch.int64)]


class dataset_binary(Dataset):
    def __init__(self, 
                folder='../dataset/training_binary', 
                dataset='train', 
                ndata=None, 
                shuffle=True
                ):

        self.folder = folder
        self.dataset = dataset
        self.ndata = ndata
        self.X1 = None
        self.X2 = None
        self.y = None
        self.shuffle = shuffle
        self.load_data()

    def load_data(self):
        self.X1 = torch.load(os.path.join(self.folder, self.dataset + '_X1.pt'))
        self.X2 = torch.load(os.path.join(self.folder, self.dataset + '_X2.pt'))
        self.y = torch.load(os.path.join(self.folder, self.dataset + '_y.pt'))
        # shuffle
        if self.shuffle:
            from sklearn.utils import shuffle
            self.X1, self.X2, self.y = shuffle(self.X1, self.X2, self.y)
           
        # ndata cut
        if self.ndata is not None:
            self.X1 = self.X1[:self.ndata]
            self.X2 = self.X2[:self.ndata]
            self.y = self.y[:self.ndata]

    def __len__(self):
        return len(self.X1)

    def __getitem__(self, item):
        return [torch.tensor(self.X1[item], dtype=torch.long), 
                torch.tensor(self.X2[item], dtype=torch.long),
                torch.tensor(self.y[item], dtype=torch.long)]
    

    def save_dataset(self, path, filename):
        torch.save(self.X1, os.path.join(path, filename + '_X1.pt'))
        torch.save(self.X2, os.path.join(path, filename + '_X2.pt'))
        torch.save(self.y, os.path.join(path, filename + '_y.pt'))
        print ("Dataset saved to {}".format(path))





if __name__ == "__main__":
    ds = dataset_binary()
    
    d1 = ds[0]
    print(d1[0].shape)

    