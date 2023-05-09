"""
LSTM baseline model
"""
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn as nn
from transformers import BertModel, BertConfig, BertTokenizer
import os

class LSTMmodel(nn.Module):

    def __init__(self, 
                 embedding_size=100, 
                 hidden_size=100, 
                 dropout=0.5,
                 nlayers=2):
        super(LSTMmodel, self).__init__()

        self.hidden_size = hidden_size 
        self.tokenizer = BertTokenizer.from_pretrained(
                                                'bert-base-uncased', 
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
        # self.linear = nn.Linear(self.hidden_size*2, 2)
        self.bilinear = nn.Bilinear(self.hidden_size, self.hidden_size, 2)
        self.mask_token_id = self.tokenizer.convert_tokens_to_ids(['[MASK]'])[0]

    
    def forward(self, input_ids1, input_ids2):
        # embed
        emb1 = self.embedding(input_ids1)
        emb2 = self.embedding(input_ids2)
     
        # pooled_output1: (batch_size, hidden_size)
        out, (ht, ct) = self.lstm1(emb1) # out = (batch_size, seq_len, hidden_size*2)
        # combine two directions with avg
        out = self.dropout(out)
        out = (out[:,:,self.hidden_size:] + out[:,:,self.hidden_size:2*self.hidden_size])/2
        mask_positions = [ torch.where(input_ids1[i] == self.mask_token_id)[0] for i in range(input_ids1.shape[0]) ]
        # for each element in batch get the corresponding mask position (there is only one)
        # if len of mask_positions is 5, then there are 5 elements in batch. each element has one mask position
        out1 = []
        for i, mask_position in enumerate(mask_positions):
            # if there are more than one mask position, take the avg
            if mask_position.shape[0] > 1:
                avg = out[i, mask_position[0], :]
                for j in range(1, mask_position.shape[0]):
                    avg += out[i, mask_position[j], :]
                avg = avg/mask_position.shape[0]
                out1.append(avg)
            else:
                token = out[i, mask_position, :]
                out1.append(token.squeeze(0))
        out1 = torch.stack(out1, dim=0)
   
           # pooled_output1: (batch_size, hidden_size)
        out, (ht, ct) = self.lstm2(emb2) # out = (batch_size, seq_len, hidden_size*2)
        out = self.dropout(out)
        out = (out[:,:,self.hidden_size:] + out[:,:,self.hidden_size:2*self.hidden_size])/2
        mask_positions = [ torch.where(input_ids2[i] == self.mask_token_id)[0] for i in range(input_ids2.shape[0]) ]
        # for each element in batch get the corresponding mask position (there is only one)
        # if len of mask_positions is 5, then there are 5 elements in batch. each element has one mask position
        out2 = []
        for i, mask_position in enumerate(mask_positions):
            # if there are more than one mask position, take the avg
            if mask_position.shape[0] > 1:
                avg = out[i, mask_position[0], :]
                for j in range(1, mask_position.shape[0]):
                    avg += out[i, mask_position[j], :]
                avg = avg/mask_position.shape[0]
                out2.append(avg)
            else:
                token = out[i, mask_position, :]
                out2.append(token.squeeze(0))
        out2 = torch.stack(out2, dim=0)

        # bilinear
        out = self.bilinear(out1, out2)

        return out
    

class SiameseLSTMmodel(nn.Module):

    def __init__(self, 
                 embedding_size=100, 
                 hidden_size=100, 
                 hidden_dim2=50,
                 dropout=0.5,
                 nlayers=2,
                 ):
        super(SiameseLSTMmodel, self).__init__()

        self.hidden_size = hidden_size 
        self.tokenizer = BertTokenizer.from_pretrained(
                                                'bert-base-uncased', 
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
        self.bn = nn.BatchNorm1d(self.hidden_size*2)
        self.dropout = nn.Dropout(dropout)
        # self.linear = nn.Linear(self.hidden_size*2, 2)
        # self.bilinear = nn.Bilinear(self.hidden_size, self.hidden_size, hidden_dim2)
        self.linear_1 = nn.Linear(self.hidden_size*2, hidden_dim2)
        self.bn_final = nn.BatchNorm1d(hidden_dim2)
        self.linear_2 = nn.Linear(hidden_dim2, 2)
        self.mask_token_id = self.tokenizer.convert_tokens_to_ids(['[MASK]'])[0]

        self.relu = nn.ReLU()

    
    def forward_once(self, input_ids1):
        
        emb = self.embedding(input_ids1)
        out, (ht, ct) = self.lstm(emb) # out = (batch_size, seq_len, hidden_size*2)
        out = self.dropout(out)
        out = self.bn(out)
        out = (out[:,:,self.hidden_size:] + out[:,:,self.hidden_size:2*self.hidden_size])/2 # out = (batch_size, seq_len, hidden_size)
        mask_positions = [ torch.where(input_ids1[i] == self.mask_token_id)[0] for i in range(input_ids1.shape[0]) ]
        # for each element in batch get the corresponding mask position (there is only one)
        # if len of mask_positions is 5, then there are 5 elements in batch. each element has one mask position
        
        # print ("mask_positions = ", mask_positions[0].shape[0])
        # print ("out.shape = ", out.shape)
        out1 = []
        for i, mask_position in enumerate(mask_positions):
            # if there are more than one mask position, take the avg
            if mask_position.shape[0] > 1:
                avg = out[i, mask_position[0], :]
                for j in range(1, mask_position.shape[0]):
                    avg += out[i, mask_position[j], :]
                avg = avg/mask_position.shape[0]
                out1.append(avg)
            else:
                token = out[i, mask_position, :]
                out1.append(token.squeeze(0))
        out1 = torch.stack(out1, dim=0)

        return out1
    
    def forward (self, input_ids1, input_ids2):       
        out1 = self.forward_once(input_ids1)
        out2 = self.forward_once(input_ids2)
        # # bilinear
        # out = self.bilinear(out1, out2)
        # out = self.bn_final(out)
        # cat and linear
        out = torch.cat((out1, out2), dim=1)
        # print ("out.shape = ", out.shape)
        out = self.linear_1(out)


        # relu
        out = self.relu(out)
        out = self.linear_2(out)
        return out


if __name__ == "__main__":
    model = SiameseLSTMmodel(dropout=0.5,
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
