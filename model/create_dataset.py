from transformers import BertTokenizer
from torch.utils.data import Dataset
import torch
import os

class create_dataset():

    def __init__(self, folder='../data/reduced', split=0.8):
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', do_lower_case=True)

        self.folder = folder
        self.split = split

        self.sentences = []
        self.X = None
        self.y = None

        self.max_len = 0

        self.load_data()
        self.encode()
        self.pad()


    def load_data(self):
        with open(self.folder + '/bodies.txt', 'r') as f:
            self.sentences = f.readlines()
        with open(self.folder + '/names.txt', 'r') as f:
            self.y = f.readlines()

        self.labels = list(set(self.y))
        self.labels = [label.strip() for label in self.labels]
        self.labels2idx = {label: i for i, label in enumerate(self.labels)}

    def _encode(self, text):
        # tokenize
        tokenized = self.tokenizer.tokenize(text)
        # if more than 512 tokens, truncate
        if len(tokenized) > 512:
            tokenized = tokenized[:512]
        # add [CLS] and [SEP]
        tokenized = ["[CLS]"] + tokenized + ["[SEP]"]
        # convert to ids
        ids = self.tokenizer.convert_tokens_to_ids(tokenized)
        return ids

    def encode(self):
        self.X = []
        for i, sentence in enumerate(self.sentences):
            # encode
            ids = self._encode(sentence)
            # update max_len
            self.max_len = max(self.max_len, len(ids))
            # update sentences
            self.X.append(ids)

    def pad(self):
        # pad to max_len
        # pad token
        pad_token = self.tokenizer.convert_tokens_to_ids("[PAD]")

        for i, ids in enumerate(self.X):
            self.X[i] = ids + [pad_token] * (self.max_len - len(ids))


    def save(self, folder='../data/training'):
        if not os.path.exists(folder):
            os.makedirs(folder)

        # split into train, test and validation
        train_size = int(self.split * len(self.X))
        test_size = (len(self.X) - train_size) // 2
        val_size = len(self.X) - train_size - test_size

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

        with open(folder + '/labels2idx.txt', 'w') as f:
            for label, idx in self.labels2idx.items():
                f.write(f'{label}:{idx}\n')

if __name__ == "__main__":
    print ('Creating dataset...')
    ds = create_dataset()
    print ('Saving dataset...')
    ds.save()