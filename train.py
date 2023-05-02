import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW
import torch.nn as nn
from transformers import BertForSequenceClassification, BertConfig
from transformers import get_linear_schedule_with_warmup

import os
import datetime
import random
import numpy as np
from tqdm import tqdm

from model.dataset import dataset_binary
from model.model import BiBertModel
from EarlyStopping import EarlyStopping
from Classifier import classifier

# silent tensorflow warning
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

def flat_accuracy(preds, labels):
    pred_flat = np.argmax(preds, axis=1).flatten()
    labels_flat = labels.flatten()
    return np.sum(pred_flat == labels_flat) / len(labels_flat)

def format_time(elapsed):
    '''
    Takes a time in seconds and returns a string hh:mm:ss
    '''
    # Round to the nearest second.
    elapsed_rounded = int(round((elapsed)))
    
    # Format as hh:mm:ss
    return str(datetime.timedelta(seconds=elapsed_rounded))


def main (
    epochs = 4,
    batch_size = 32,
    learning_rate = 2e-5,
    eps = 1e-8,
    dropout = 0.5,
    save_dir = 'checkpoints',
    ndata = 1000,
):
    
    print (f"Loading dataset...")
    # Load the dataset into a pandas dataframe.
    train_dataset = dataset_binary(dataset='train', folder='dataset/training_binary', ndata=ndata)
    val_dataset = dataset_binary(dataset='val', folder='dataset/training_binary', ndata=ndata)

    train_dataloader = DataLoader(
                                    train_dataset,
                                    sampler = RandomSampler(train_dataset),
                                    batch_size = batch_size
                                )

    val_dataloader = DataLoader(
                                        val_dataset,                
                                        sampler = SequentialSampler(val_dataset),
                                        batch_size = batch_size
                                    )



    print (f"Loading model...")
    model = BiBertModel(dropout)
    #  device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print ("device = ", device)
    model.to(device)
    print (f"Model loaded.")

    print (f"Training...")
    optimizer = AdamW(model.parameters(),
                    lr = learning_rate, # args.learning_rate - default is 5e-5, our notebook had 2e-5   
                    eps = eps # args.adam_epsilon  - default is 1e-8.
                    )
    criterion = nn.CrossEntropyLoss()

    # classifier
    clf = classifier(model, device=device)

    # train or test
    print ("Starting training")
    import time
    start_time = time.time()

    epoches_done = 0

    clf.train(
            train_dataloader, 
            val_dataloader, 
            epochs=epochs,
            optimizer=optimizer, 
            loss_fn=criterion, 
            save_dir=save_dir, 
            start_epoch=epoches_done+1,
            save_every=10,
            early_stopping=EarlyStopping(patience=5),
            )

    # plot learning curves
    from utils import plot_learning_curves
    plot_learning_curves(
        val_path=os.path.join(save_dir, 'val_loss.npy'),
        train_path=os.path.join(save_dir, 'train_loss.npy'),
        save_dir=save_dir,
        )

    time_elapsed = (time.time() - start_time) / 3600

    print ("Training done, time elapsed = ", time_elapsed, " hours")


if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=5)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--eps', type=float, default=1e-8)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--ndata', type=int, default=None)
    args = parser.parse_args()

    main(**vars(args))