"""

"""

import torch
from torch.utils.data import Dataset
import torch.nn as nn
from transformers import BertModel, BertConfig
import os

class BiBertModel(nn.Module):

    def __init__(self, dropout=0.5):
        super(BiBertModel, self).__init__()

        self.hidden_size = 768
        self.bert1 = BertModel.from_pretrained('bert-base-uncased', output_hidden_states=True)
        self.bert2 = BertModel.from_pretrained('bert-base-uncased')

        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(self.hidden_size*2, 2)

    
    def forward(self, input_ids1, input_ids2):

        # input_ids1: (batch_size, seq_len)
        # input_ids2: (batch_size, seq_len)

        # bert1
        # pooled_output1: (batch_size, hidden_size)
        pooled_output1 = self.bert1(input_ids1)
        pooled_output1 = pooled_output1[1]

        # bert2
        # pooled_output2: (batch_size, hidden_size)
        pooled_output2 = self.bert2(input_ids2)
        pooled_output2 = pooled_output2[1]

        # concat pooled_output1 and pooled_output2
        # pooled_output: (batch_size, hidden_size*2)
        pooled_output = torch.cat((pooled_output1, pooled_output2), dim=1)

        # dropout
        # pooled_output: (batch_size, hidden_size*2)
        pooled_output = self.dropout(pooled_output)

        # logits: (batch_size, 2)
        logits = self.linear(pooled_output)

        return logits
        


if __name__ == "__main__":

    x1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    x2 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])

    model = BiBertModel()
    logits = model(x1, x2)
    print(logits.shape)