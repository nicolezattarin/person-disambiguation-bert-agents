"""
The goal of this script is to create a dataset for the binary classification task.
two options are available:

- lstm: create a dataset of pairs of sentences, where each pair is made of two sentences that refer to the same person (label 1) or not (label 0)
- bert: create a dataset sententences obtaines by merging two sentences with the [CLS] and [SEP] tokens, where each sentence refers to the same person (label 1) or not (label 0)

Example:

sentence1: "John Smith is a great guy"
sentence2: "Nobody likes John Smith"
label: 0 if sentence1 and sentence2 refer to different people, 1 otherwise

LSTM dataset: (sentence1, sentence2, label)
BERT dataset: (sentence, label) where sentence = [CLS] sentence1 [SEP] sentence2 [SEP]

"""

from transformers import BertTokenizer
from torch.utils.data import Dataset
import torch
import os
import random

class create_dataset_binary():

    def __init__(self, 
                 model='lstm',
                 folder='data/reduced', 
                 split=0.8, 
                 max_len=200, 
                 n_data=None,
                 method='balanced',
                 ):
        if model not in ['lstm', 'bert', 'clustering']:
            raise ValueError(f"model must be one of ['lstm', 'bert'], got {model}")
        
        self.model = model
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-cased', 
                                                        do_lower_case=True, 
                                                        additional_special_tokens=['[MASK]'])
        self.folder = folder
        self.split = split
        self.method = method

        self.sentences = []
        self.names = []
        self.X = None
        self.y = None
        self.X1 = None
        self.X2 = None

        self.special_token = '[MASK]'

        self.max_len = max_len
        self.ndata = n_data

        print ('Loading data...')
        self.load_data()
        print (f'loaded {len(self.sentences)} sentences')

        print ('Encoding...')
        self.encode()
        print ('Cutting...')
        self.cut()
        print ('Padding...')
        self.pad()
        print ('Creating pairs and labels...')
        self.create_pairs()

        if self.model == 'bert':
            print ("Merging sentences...")
            self.merge_sentences()

        self.save()
        print ('Done!')

        # print data stats
        if self.model == 'lstm' or self.model == 'bert':
            print ("-------------------")
            print (f"Number of sentences: {len(self.sentences)}")
            print (f"Number of names: {len(self.names)}")
            print (f"Number of pairs: {len(self.X1)}")
            print (f"Number of labels: {len(self.y)}")
            print (f"Number of labels 1: {sum(self.y)}")
            print (f"Number of labels 0: {len(self.y) - sum(self.y)}")


    def load_data(self):
        with open(self.folder + '/bodies.txt', 'r') as f:
            for i, line in enumerate(f):
                if i == self.ndata and self.ndata is not None:
                    break
                self.sentences.append(line)
        with open(self.folder + '/names.txt', 'r') as f:
            for i, line in enumerate(f):
                if i == self.ndata and self.ndata is not None:
                    break
                self.names.append(line)
        

    def _encode(self, text):
        # brute force idea to workaround the fact that the tokenizer  gets rid of the [NAME] token
        text = text.split('[NAME]')

        for i, sentence in enumerate(text):
            tokenized = self.tokenizer.tokenize(sentence)
            if i != len(text) - 1:
                text[i] = tokenized + [self.special_token]
            else:
                text[i] = tokenized

        tokenized = [ token for sentence in text for token in sentence ]

        # convert to ids
        ids = self.tokenizer.convert_tokens_to_ids(tokenized)
        return ids

    def encode(self):
        self.encoded_sentences = []
        for i, sentence in enumerate(self.sentences):
            # encode
            ids = self._encode(sentence)
            # update sentences
            self.encoded_sentences.append(ids)

    def _cut (self, max_len):
        # cut around the [MASK] token
        mask_token_id = self.tokenizer.convert_tokens_to_ids(self.special_token)
        for i, ids in enumerate(self.encoded_sentences):
            mask_pos = ids.index(mask_token_id) # get the first mask position

            if isinstance(mask_pos, list) or isinstance(mask_pos, tuple):
                mask_pos = mask_pos[0]
                
            n_tokens_before = mask_pos - 1
            n_tokens_after = len(ids) - mask_pos - 1

            # if there are more tokens after than before, cut after
            if n_tokens_before < max_len // 2:
                ids = ids[:max_len]
            elif n_tokens_after < max_len // 2:
                ids = ids[-max_len:]
            else:
                ids = ids[mask_pos - max_len // 2:mask_pos + max_len // 2]
            self.encoded_sentences[i] = ids

    def cut(self):
        if self.model == 'lstm' or self.model == 'clustering':
            self._cut(self.max_len)
            
        elif self.model == 'bert':
            additional_tokens = 3 # [CLS], [SEP], [SEP]
            max_len = (self.max_len - additional_tokens)// 2 
            self._cut(max_len)

    def _pad_LSTM(self):
        # pad to max_len
        # pad token
        pad_token = self.tokenizer.convert_tokens_to_ids("[PAD]")
        for i, ids in enumerate(self.encoded_sentences):
            self.encoded_sentences[i] = ids + [pad_token] * (self.max_len - len(ids))

    def _pad_BERT(self):
        # padding is performed 
        additional_tokens = 3 # [CLS], [SEP], [SEP]
        max_len = (self.max_len - additional_tokens) // 2

        # pad token
        pad_token = self.tokenizer.convert_tokens_to_ids("[PAD]")
        for i, ids in enumerate(self.encoded_sentences):
            self.encoded_sentences[i] = ids + [pad_token] * (max_len - len(ids))

    def pad (self):
        if self.model == 'lstm':
            self._pad_LSTM()
        elif self.model == 'bert':
            self._pad_BERT()
        elif self.model == 'clustering':
            self._pad_LSTM()
    
    def _create_pairs_LSTM(self):
        """
        create the actual dataswet, which is made of (sentence1, sentence2, label)
        
        where label is 1 if sentence1 and sentence2 are referring to the same person, 0 otherwise
        """
        from itertools import product
        if self.method == 'all_vs_all':
            # X should contain all the possible pairs of sentences
            self.X = [(self.encoded_sentences[i], self.encoded_sentences[j])\
                       for i, j in product(range(len(self.encoded_sentences)), \
                                           range(len(self.encoded_sentences))) if i != j]
            self.y = [1 if self.names[i] == self.names[j] else 0\
                       for i, j in product(range(len(self.encoded_sentences)), \
                                           range(len(self.encoded_sentences))) if i != j]
            self.X1 = [x[0] for x in self.X]
            self.X2 = [x[1] for x in self.X]  

        elif self.method == 'balanced':
            # for each positive example, get 5 negative examples

            unique_names = list(set(self.names))
            self.X = []
            self.y = []
            for name in unique_names:
                positive_examples = [(self.encoded_sentences[i], self.encoded_sentences[j]) \
                                     for i, j in product(range(len(self.encoded_sentences)), \
                                                         range(len(self.encoded_sentences)))\
                                          if i != j and self.names[i] == self.names[j] and self.names[i] == name]
                negative_examples = [(self.encoded_sentences[i], self.encoded_sentences[j]) \
                                     for i, j in product(range(len(self.encoded_sentences)), \
                                                         range(len(self.encoded_sentences)))\
                                          if i != j and self.names[i] != self.names[j] and self.names[i] == name]
                # keep 5 random negative examples for each positive example
                n_negatives = min(len(positive_examples), len(negative_examples))
                negative_examples = random.sample(negative_examples, n_negatives)
                self.X += positive_examples + negative_examples
                self.y += [1] * len(positive_examples) + [0] * len(negative_examples)
            self.X1 = [x[0] for x in self.X]
            self.X2 = [x[1] for x in self.X]
        
        else:
            raise ValueError(f"method must be one of ['all_vs_all', 'balanced'], got {self.method}")

    def _create_pairs_BERT(self):
        from itertools import product
        if self.method == 'balanced':
            # for each positive example, get 5 negative examples
            unique_names = list(set(self.names))
            self.X = []
            self.y = []
            for name in unique_names:
                positive_examples = [(self.encoded_sentences[i], self.encoded_sentences[j]) \
                                     for i, j in product(range(len(self.encoded_sentences)), \
                                                         range(len(self.encoded_sentences)))\
                                          if i != j and self.names[i] == self.names[j] and self.names[i] == name]
                negative_examples = [(self.encoded_sentences[i], self.encoded_sentences[j]) \
                                     for i, j in product(range(len(self.encoded_sentences)), \
                                                         range(len(self.encoded_sentences)))\
                                          if i != j and self.names[i] != self.names[j] and self.names[i] == name]
                # keep 5 random negative examples for each positive example
                n_negatives = min(len(positive_examples), len(negative_examples))
                negative_examples = random.sample(negative_examples, n_negatives)
                self.X += positive_examples + negative_examples
                self.y += [1] * len(positive_examples) + [0] * len(negative_examples)
            self.X1 = [x[0] for x in self.X]
            self.X2 = [x[1] for x in self.X]

    def create_pairs(self):
        if self.model == 'lstm':
            self._create_pairs_LSTM()
        elif self.model == 'bert':
            self._create_pairs_BERT()
        elif self.model == 'clustering':
            self.X = self.encoded_sentences
            self.y = self.names
        else:
            raise ValueError(f"model must be one of ['lstm', 'bert'], got {self.model}")


    def merge_sentences(self):
        if self.model != "bert":
            raise ValueError("merge_sentences is only available for bert")
        # merge sentences with [CLS] and [SEP]
        sep_token_id = self.tokenizer.convert_tokens_to_ids(['[SEP]'])[0]
        cls_token_id = self.tokenizer.convert_tokens_to_ids(['[CLS]'])[0]

        self.X = []
        for i in range(len(self.X1)):
            self.X.append([cls_token_id] + self.X1[i] + [sep_token_id] + self.X2[i] + [sep_token_id])
        self.X = torch.tensor(self.X, dtype=torch.long)


    def save (self, folder='../dataset',):
        if self.model == 'lstm':
            self._save_LSTM(folder)
        elif self.model == 'bert':
            self._save_BERT(folder)
        elif self.model == 'clustering':
            self._save_clustering(folder)
        
    def _save_LSTM(self, folder='../dataset/training_binary'):
        folder = os.path.join(folder, 'lstm')
        if not os.path.exists(folder):
            os.makedirs(folder)

        # shuffle 
        from sklearn.utils import shuffle
        self.X1, self.X2, self.y = shuffle(self.X1, self.X2, self.y)
    
        # split into train, test and validation
        train_size = int(self.split * len(self.X))
        test_size = (len(self.X) - train_size) // 2

        train_X1 = self.X1[:train_size]
        train_X2 = self.X2[:train_size]
        train_y = self.y[:train_size]

        test_X1 = self.X1[train_size:train_size + test_size]
        test_X2 = self.X2[train_size:train_size + test_size]
        test_y = self.y[train_size:train_size + test_size]

        val_X1 = self.X1[train_size + test_size:]
        val_X2 = self.X2[train_size + test_size:]
        val_y = self.y[train_size + test_size:]

        # save
        torch.save(train_X1, folder + '/train_X1.pt')
        torch.save(train_X2, folder + '/train_X2.pt')
        torch.save(train_y, folder + '/train_y.pt')

        torch.save(test_X1, folder + '/test_X1.pt')
        torch.save(test_X2, folder + '/test_X2.pt')
        torch.save(test_y, folder + '/test_y.pt')

        torch.save(val_X1, folder + '/val_X1.pt')
        torch.save(val_X2, folder + '/val_X2.pt')
        torch.save(val_y, folder + '/val_y.pt')

    def _save_BERT (self, folder='../dataset/training_binary'):
        folder = os.path.join(folder, 'bert')
        if not os.path.exists(folder):
            os.makedirs(folder)

        # shuffle 
        from sklearn.utils import shuffle
        self.X, self.y = shuffle(self.X, self.y)


        # everything is in self.X and self.y
        # split into train, test and validation
        train_size = int(self.split * len(self.X))
        test_size = (len(self.X) - train_size) // 2

        train_X = self.X[:train_size]
        train_y = self.y[:train_size]

        test_X = self.X[train_size:train_size + test_size]
        test_y = self.y[train_size:train_size + test_size]

        val_X = self.X[train_size + test_size:]
        val_y = self.y[train_size + test_size:]

        # save
        torch.save(train_X, folder + '/train_X.pt')
        torch.save(train_y, folder + '/train_y.pt')

        torch.save(test_X, folder + '/test_X.pt')
        torch.save(test_y, folder + '/test_y.pt')

        torch.save(val_X, folder + '/val_X.pt')
        torch.save(val_y, folder + '/val_y.pt')

    def _save_clustering(self, folder='../dataset/clustering'):
        folder = os.path.join(folder, 'clustering')

        if not os.path.exists(folder):
            os.makedirs(folder)

        # shuffle 
        from sklearn.utils import shuffle
        self.X, self.y = shuffle(self.X, self.y)

        # split 
        train_size = int(self.split * len(self.X))

        train_X = self.X[:train_size]
        train_y = self.y[:train_size]

        test_X = self.X[train_size:]
        test_y = self.y[train_size:]
        # save
        torch.save(train_X, folder + '/train_X.pt')
        torch.save(train_y, folder + '/train_y.pt')

        torch.save(test_X, folder + '/test_X.pt')
        torch.save(test_y, folder + '/test_y.pt')



import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--load_folder', type=str, default='data/reduced')
parser.add_argument('--save_folder', type=str, default='dataset') #'../dataset/training_binary_100'
parser.add_argument('--model', type=str, default='bert', choices=['lstm', 'bert', 'clustering'])
args = parser.parse_args()

if __name__ == "__main__":
    print ('Creating dataset...')
    ds = create_dataset_binary(model=args.model, folder=args.load_folder, )
    print ('Saving dataset...')
    ds.save(args.save_folder)