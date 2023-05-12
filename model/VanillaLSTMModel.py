"""
LSTM baseline model
"""
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn as nn
from transformers import BertModel, BertConfig, BertTokenizer
import os

class VanillaLSTMmodel(nn.Module):

    def __init__(self, 
                 embedding_size=100, 
                 hidden_size=100, 
                 dropout=0.5,
                 nlayers=2):
        super(VanillaLSTMmodel, self).__init__()

        self.hidden_size = hidden_size 
        self.tokenizer = BertTokenizer.from_pretrained(
                                                'bert-base-cased', 
                                                do_lower_case=True, 
                                                additional_special_tokens=['[MASK]']
                                            )
        self.vocab_size = self.tokenizer.vocab_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size 

        # embedding layer
        self.embedding = nn.Embedding (self.vocab_size, self.embedding_size)

        self.lstm1 = nn.LSTM(self.embedding_size, self.hidden_size, bidirectional=True, batch_first=True, num_layers=nlayers)
        self.lstm2 = nn.LSTM(self.embedding_size, self.hidden_size, bidirectional=True, batch_first=True, num_layers=nlayers)

        self.dropout = nn.Dropout(dropout)
        self.bilinear = nn.Bilinear(self.hidden_size, self.hidden_size, 2)
        self.mask_token_id = self.tokenizer.convert_tokens_to_ids(['[MASK]'])[0]

    
    def forward(self, input_ids1, input_ids2):
        # embed
        emb1 = self.embedding(input_ids1)
        emb2 = self.embedding(input_ids2)

        out1, (ht1, ct1) = self.lstm1(emb1) # out = (batch_size, seq_len, hidden_size*2), ht = (num_layers*2, batch_size, hidden_size)
        out2, (ht2, ct2) = self.lstm2(emb2) # out = (batch_size, seq_len, hidden_size*2), ht = (num_layers*2, batch_size, hidden_size)

        # combine two directions with avg
        ht1 = self.dropout(ht1)
        ht1 = (ht1[-2,:,:] + ht1[-1,:,:])/2 # ht = (batch_size, hidden_size)
        # print ("ht.shape = ", ht.shape)

        ht2 = self.dropout(ht2)
        ht2 = (ht2[-2,:,:] + ht2[-1,:,:])/2 # ht = (batch_size, hidden_size)
        # print ("ht.shape = ", ht.shape)

        # bilinear
        out = self.bilinear(ht1, ht2)
        return out
    

class VanillaSiameseLSTMmodel(nn.Module):

    def __init__(self, 
                 embedding_size=100, 
                 hidden_size=100, 
                 hidden_dim2=50,
                 dropout=0.5,
                 nlayers=2,
                 ):
        super(VanillaSiameseLSTMmodel, self).__init__()

        self.hidden_size = hidden_size 
        self.tokenizer = BertTokenizer.from_pretrained(
                                                'bert-base-cased', 
                                                do_lower_case=True, 
                                                additional_special_tokens=['[MASK]']
                                            )
        self.vocab_size = self.tokenizer.vocab_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size 

        # embedding layer
        self.embedding = nn.Embedding (self.vocab_size, self.embedding_size)

        self.lstm = nn.LSTM(self.embedding_size, self.hidden_size, bidirectional=True, batch_first=True, num_layers=nlayers)
        # batch normalization
        self.bn = nn.BatchNorm1d(self.hidden_size)
        self.dropout = nn.Dropout(dropout)

        self.bilinear = nn.Bilinear(self.hidden_size, self.hidden_size, hidden_dim2)
        self.bn_final = nn.BatchNorm1d(hidden_dim2)
        self.linear = nn.Linear(hidden_dim2, 2)
        self.mask_token_id = self.tokenizer.convert_tokens_to_ids(['[MASK]'])[0]

        self.relu = nn.ReLU()

    
    def forward_once(self, input_ids1):
        
        emb1 = self.embedding(input_ids1)
        out1, (ht1, ct1) = self.lstm(emb1) # out = (batch_size, seq_len, hidden_size*2), ht = (num_layers*2, batch_size, hidden_size)
        ht1 = (ht1[-2,:,:] + ht1[-1,:,:])/2 # ht = (batch_size, hidden_size)
        # combine two directions with avg + dropout + batch normalization
        # print ("ht1.shape = ", ht1.shape)
        ht1 = self.dropout(ht1)
        ht1 = self.bn(ht1)       
        return ht1
    
    def forward (self, input_ids1, input_ids2):       
        out1 = self.forward_once(input_ids1)
        out2 = self.forward_once(input_ids2)
        # print ("out1.shape = ", out1.shape)
        # print ("out2.shape = ", out2.shape)

        # # bilinear
        out = self.bilinear(out1, out2)
        # print ("out.shape = ", out.shape)
        out = self.bn_final(out)
        out = self.relu(out)
        out = self.linear(out)
        out = self.relu(out)
        return out


if __name__ == "__main__":
    model = LSTMmodel(dropout=0.5,
                            embedding_size=200,
                            hidden_size=100,
                            nlayers=2
                            )
    
    from dataset import dataset_binary
    DATA_PATH = "../dataset/training_binary/lstm" 
    data = dataset_binary(dataset='train', folder=DATA_PATH, ndata=10, model='lstm')

    from torch.utils.data import DataLoader
    train_dataloader = DataLoader(
                                    data,
                                    shuffle=True,
                                    batch_size=2,
                                )
    
    for batch in train_dataloader:
        x1 = batch[0]
        x2 = batch[1]
        y = batch[2]
        out = model(x1, x2)
        print (out.shape)
        break
