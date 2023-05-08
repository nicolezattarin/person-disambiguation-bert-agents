"""

"""
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn as nn
from transformers import BertModel, BertConfig, BertTokenizer
from transformers.adapters import BertAdapterModel
import os

class BiBertModel(nn.Module):

    def __init__(self, dropout=0.5):
        super(BiBertModel, self).__init__()

        self.hidden_size = 768

        self.bert = BertAdapterModel.from_pretrained('bert-base-uncased')

        self.dropout = nn.Dropout(dropout)
        # self.linear = nn.Linear(self.hidden_size*2, 2)
        self.bilinear = nn.Bilinear(self.hidden_size, self.hidden_size, 2)
        self.tokenizer = BertTokenizer.from_pretrained(
                                                'bert-base-uncased', 
                                                do_lower_case=True, 
                                                additional_special_tokens=['[MASK]']
                                            )
        
        self.mask_token_id = self.tokenizer.convert_tokens_to_ids(['[MASK]'])[0]
        self.sep_token_id = self.tokenizer.convert_tokens_to_ids(['[SEP]'])[0]
        self.cls_token_id = self.tokenizer.convert_tokens_to_ids(['[CLS]'])[0]

    def forward(self, input_ids1, input_ids2):

        # bert1
        # pooled_output1: (batch_size, hidden_size)
        pooled_output1 = self.bert1(input_ids1)
        pooled_output1 = pooled_output1['last_hidden_state'] # (batch_size, seq_len, hidden_size)
        # keep only the vector corresponding to the [MASK] token
        mask_positions = [ torch.where(input_ids1[i] == self.mask_token_id)[0] for i in range(input_ids1.shape[0]) ]
        # for each element in batch get the corresponding mask position (there is only one)
        # if len of mask_positions is 5, then there are 5 elements in batch. each element has one mask position
        out1 = []
        for i, mask_position in enumerate(mask_positions):
            # if there are more than one mask position, take the avg
            if len(mask_position) > 1:
                out1.append(torch.mean(pooled_output1[i, mask_position, :], dim=0))
            else:
                out1.append(pooled_output1[i, mask_position, :].squeeze(0))
        pooled_output1 = torch.stack(out1, dim=0)
    

        # bert2
        # pooled_output2: (batch_size, hidden_size)
        pooled_output2 = self.bert2(input_ids2)
        pooled_output2 = pooled_output2['last_hidden_state'] # (batch_size, seq_len, hidden_size)

        mask_positions = [ torch.where(input_ids1[i] == self.mask_token_id)[0] for i in range(input_ids2.shape[0]) ]
        # for each element in batch get the corresponding mask position (there is only one)
        # if len of mask_positions is 5, then there are 5 elements in batch. each element has one mask position
        out2 = []
        for i, mask_position in enumerate(mask_positions):
            # if there are more than one mask position, take the avg
            if len(mask_position) > 1:
                out2.append(torch.mean(pooled_output2[i, mask_position, :], dim=0))
            else:
                out2.append(pooled_output2[i, mask_position, :].squeeze(0))
        pooled_output2 = torch.stack(out1, dim=0)


        # # concat pooled_output1 and pooled_output2
        # # pooled_output: (batch_size, hidden_size*2)
        # pooled_output = torch.cat((pooled_output1, pooled_output2), dim=1)

        # # dropout
        # # pooled_output: (batch_size, hidden_size*2)

        # pooled_output = self.dropout(pooled_output)

        logits = self.bilinear(pooled_output1, pooled_output2)


        # # logits: (batch_size, 2)
        logits = self.linear(logits)

        return logits

    # def forward(self, input_ids1, input_ids2):

    #     # input_ids1: (batch_size, seq_len)
    #     # input_ids2: (batch_size, seq_len)

    #     # bert1
    #     # pooled_output1: (batch_size, hidden_size)
    #     pooled_output1 = self.bert1(input_ids1)
    #     pooled_output1 = pooled_output1['last_hidden_state'] # (batch_size, seq_len, hidden_size)
    #     # keep only the vector corresponding to the [MASK] token
    #     mask_positions = [ torch.where(input_ids1[i] == self.mask_token_id)[0] for i in range(input_ids1.shape[0]) ]
    #     # for each element in batch get the corresponding mask position (there is only one)
    #     # if len of mask_positions is 5, then there are 5 elements in batch. each element has one mask position
    #     out1 = []
    #     for i, mask_position in enumerate(mask_positions):
    #         # if there are more than one mask position, take the avg
    #         if len(mask_position) > 1:
    #             out1.append(torch.mean(pooled_output1[i, mask_position, :], dim=0))
    #         else:
    #             out1.append(pooled_output1[i, mask_position, :].squeeze(0))
    #     pooled_output1 = torch.stack(out1, dim=0)
    

    #     # bert2
    #     # pooled_output2: (batch_size, hidden_size)
    #     pooled_output2 = self.bert2(input_ids2)
    #     pooled_output2 = pooled_output2['last_hidden_state'] # (batch_size, seq_len, hidden_size)

    #     mask_positions = [ torch.where(input_ids1[i] == self.mask_token_id)[0] for i in range(input_ids2.shape[0]) ]
    #     # for each element in batch get the corresponding mask position (there is only one)
    #     # if len of mask_positions is 5, then there are 5 elements in batch. each element has one mask position
    #     out2 = []
    #     for i, mask_position in enumerate(mask_positions):
    #         # if there are more than one mask position, take the avg
    #         if len(mask_position) > 1:
    #             out2.append(torch.mean(pooled_output2[i, mask_position, :], dim=0))
    #         else:
    #             out2.append(pooled_output2[i, mask_position, :].squeeze(0))
    #     pooled_output2 = torch.stack(out1, dim=0)


    #     # # concat pooled_output1 and pooled_output2
    #     # # pooled_output: (batch_size, hidden_size*2)
    #     # pooled_output = torch.cat((pooled_output1, pooled_output2), dim=1)

    #     # # dropout
    #     # # pooled_output: (batch_size, hidden_size*2)

    #     # pooled_output = self.dropout(pooled_output)

    #     logits = self.bilinear(pooled_output1, pooled_output2)


    #     # # logits: (batch_size, 2)
    #     logits = self.linear(logits)

    #     return logits
        


if __name__ == "__main__":

    x1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    x2 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])

    model = BiBertModel()
    logits = model(x1, x2)
    print(logits.shape)