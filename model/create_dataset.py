from transformers import BertTokenizer
from torch.utils.data import Dataset
import torch
import os

class create_dataset_text_name():

    def __init__(self, folder='../data/reduced', split=0.8, max_len=100):
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', do_lower_case=True)

        self.folder = folder
        self.split = split

        self.sentences = []
        self.X = None
        self.y = None

        self.max_len = max_len

        self.load_data()
        self.cut()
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
            # update sentences
            self.X.append(ids)

    def cut(self):
        # cut to max_len
        for i, ids in enumerate(self.X):
            self.X[i] = ids[:self.max_len]

    def pad(self):
        # pad to max_len
        # pad token
        pad_token = self.tokenizer.convert_tokens_to_ids("[PAD]")

        for i, ids in enumerate(self.X):
            self.X[i] = ids + [pad_token] * (self.max_len - len(ids))


    def save(self, folder='../data/training_name_label'):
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


class create_dataset_binary():

    def __init__(self, folder='../data/reduced', split=0.8, max_len=100):
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', do_lower_case=True)

        self.folder = folder
        self.split = split

        self.sentences = []
        self.names = []
        self.X = None
        self.y = None
        self.X1 = None
        self.X2 = None

        self.max_len = max_len

        self.load_data()
        self.encode()
        self.cut()
        self.pad()
        self.one_vs_all()


    def load_data(self):
        with open(self.folder + '/bodies.txt', 'r') as f:
            self.sentences = f.readlines()
        with open(self.folder + '/names.txt', 'r') as f:
            self.names = f.readlines()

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
        self.encoded_sentences = []
        for i, sentence in enumerate(self.sentences):
            # encode
            ids = self._encode(sentence)
            # update sentences
            self.encoded_sentences.append(ids)

    def cut(self):
        # cut around the [MASK] token
        mask_token_id = self.tokenizer.convert_tokens_to_ids("[MASK]")
        for i, ids in enumerate(self.encoded_sentences):
            mask_pos = ids.index(mask_token_id)[0] # get the first mask position
            n_tokens_before = mask_pos - 1
            n_tokens_after = len(ids) - mask_pos - 1

            # if there are more tokens after than before, cut after
            if n_tokens_before < self.max_len // 2:
                ids = ids[:self.max_len]
            elif n_tokens_after < self.max_len // 2:
                ids = ids[-self.max_len:]
            else:
                ids = ids[mask_pos - self.max_len // 2:mask_pos + self.max_len // 2]

    def pad(self):
        # pad to max_len
        # pad token
        pad_token = self.tokenizer.convert_tokens_to_ids("[PAD]")

        for i, ids in enumerate(self.encoded_sentences):
            self.encoded_sentences[i] = ids + [pad_token] * (self.max_len - len(ids))

    
    def one_vs_all(self):
        """
        create the actual dataswet, which is made of (sentence1, sentence2, label)
        
        where label is 1 if sentence1 and sentence2 are referring to the same person, 0 otherwise
        """
        self.X = [(self.encoded_sentences[i], self.encoded_sentences[j]) for i, j in zip(range(len(self.encoded_sentences)), range(1, len(self.encoded_sentences)))]
        self.y = [1 if self.names[i] == self.names[j] else 0 for i, j in zip(range(len(self.names)), range(1, len(self.names)))]
        
        self.X1 = [x[0] for x in self.X]
        self.X2 = [x[1] for x in self.X]

    def save(self, folder='../dataset/training_binary'):
        if not os.path.exists(folder):
            os.makedirs(folder)

        # split into train, test and validation
        train_size = int(self.split * len(self.X))
        test_size = (len(self.X) - train_size) // 2
        val_size = len(self.X) - train_size - test_size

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


if __name__ == "__main__":
    print ('Creating dataset...')
    ds = create_dataset_binary()
    print ('Saving dataset...')
    ds.save()