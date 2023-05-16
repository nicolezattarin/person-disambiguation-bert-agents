import torch
from torch.utils.data import  DataLoader, RandomSampler, SequentialSampler
from torch.optim import Adam
import torch.nn as nn
from transformers import get_scheduler

import os
import datetime
import random
import numpy as np

from model.dataset import dataset_binary
from model.BERTmodel import BiBertModel
from model.LSTMmodel import LSTMmodel,SiameseLSTMmodel
from model.ModelMetaData import ModelMetaDataLSTM
from model.VanillaLSTMModel import VanillaLSTMmodel, VanillaSiameseLSTMmodel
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
    learning_rate = 4e-4,
    eps = 1e-8,
    dropout = 0.5,
    save_dir = 'checkpoints',
    ndata = 1000,
    model_type = 'bert'
):
    save_dir = os.path.join(save_dir, model_type)
    # create save_dir if it does not exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)


    model_architecture = 'lstm' if model_type in ['siamese_lstm', 'vanilla_siamese_lstm', 'lstm', 'vanilla_lstm'] else 'bert'
    DATA_PATH = "dataset/"+model_architecture
    print (f"Loading dataset...")
    # Load the dataset into a pandas dataframe.
    if ndata is not None:
        ndata_test = int(0.3*ndata)
    else:
        ndata_test = None
    train_dataset = dataset_binary(dataset='train', folder=DATA_PATH, ndata=ndata, model=model_architecture)
    val_dataset = dataset_binary(dataset='val', folder=DATA_PATH, ndata=ndata_test, model=model_architecture)

    # print label distribution
    print ("Label distribution in train dataset")
    print ("label 0: ", sum(np.array(train_dataset.y)==0))
    print ("label 1: ", sum(np.array(train_dataset.y)==1))
    print ("Label distribution in val dataset")
    print ("label 0: ", sum(np.array(val_dataset.y)==0))
    print ("label 1: ", sum(np.array(val_dataset.y)==1))

    # save dataset subsample 
    train_dataset.save_dataset(save_dir, 'train_subsample')

    print (f"\nLoaded {len(train_dataset)} training samples")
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
    
    print (f"\nLoading model...")
    ############################################
    # Architecture
    ############################################
    embedding_size = 100
    hidden_size = 100
    nlayers = 2

    if model_type == 'vanilla_lstm':
        print ("Using LSTM model")
        model = VanillaLSTMmodel(dropout=dropout, 
                                embedding_size=embedding_size,
                                hidden_size=hidden_size,
                                nlayers=nlayers
                                )

        metadata = ModelMetaDataLSTM(
                                    embedding_size=embedding_size,
                                    hidden_size=hidden_size,
                                    dropout=dropout,
                                    nlayers=nlayers,
                                    )
        metadata.save(os.path.join(save_dir, 'metadata.json'))

    elif model_type == 'vanilla_siamese_lstm':
        print ("Using Siamese LSTM model")
        model = VanillaSiameseLSTMmodel(dropout=dropout, 
                                embedding_size=embedding_size,
                                hidden_size=hidden_size,
                                nlayers=nlayers
                                )

        metadata = ModelMetaDataLSTM(
                                    embedding_size=embedding_size,
                                    hidden_size=hidden_size,
                                    dropout=dropout,
                                    nlayers=nlayers,
                                    )
        metadata.save(os.path.join(save_dir, 'metadata.json'))
    elif model_type == 'lstm':
        print ("Using LSTM model")
        model = LSTMmodel(dropout=dropout, 
                                embedding_size=embedding_size,
                                hidden_size=hidden_size,
                                nlayers=nlayers
                                )

        metadata = ModelMetaDataLSTM(
                                    embedding_size=embedding_size,
                                    hidden_size=hidden_size,
                                    dropout=dropout,
                                    nlayers=nlayers,
                                    )
        metadata.save(os.path.join(save_dir, 'metadata.json'))

    elif model_type == 'siamese_lstm':
        print ("Using Siamese LSTM model")
        model = SiameseLSTMmodel(dropout=dropout, 
                                embedding_size=embedding_size,
                                hidden_size=hidden_size,
                                nlayers=nlayers
                                )

        metadata = ModelMetaDataLSTM(
                                    embedding_size=embedding_size,
                                    hidden_size=hidden_size,
                                    dropout=dropout,
                                    nlayers=nlayers,
                                    )
        metadata.save(os.path.join(save_dir, 'metadata.json'))
    elif model_type == 'bert':
        print ("Using BERT model")
        model = BiBertModel(dropout=dropout)

    #  device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print ("\ndevice = ", device)
    model.to(device)
    print (f"\nModel loaded.")

    print (f"\nTraining...")
    optimizer = Adam(model.parameters(),
                    lr = learning_rate, 
                    weight_decay = 1e-5,
                    )
    # optimizer = torch.optim.AdamW(model.parameters(), 
    #                               lr=learning_rate, 
    #                               eps=eps, 
    #                               )

    num_training_steps = epochs * len(train_dataloader)
    scheduler = get_scheduler(name="constant_with_warmup",
                            optimizer=optimizer, 
                            num_warmup_steps=3,
                            num_training_steps=num_training_steps)
    # scheduler = None
    criterion = nn.CrossEntropyLoss()

    # classifier
    clf = classifier(model, device=device, model_type=model_architecture)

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
            save_every=5,
            early_stopping=EarlyStopping(patience=3),
            scheduler=scheduler
            )


    time_elapsed = (time.time() - start_time) / 3600
    print ("Training done, time elapsed = ", time_elapsed, " hours")


if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--eps', type=float, default=1e-8)
    parser.add_argument('--dropout', type=float, default=0.4)
    parser.add_argument('--save_dir', type=str, default='checkpoints_lessdp')
    parser.add_argument('--ndata', type=int, default=None)
    parser.add_argument('--model_type', type=str, default='siamese_lstm', \
                        choices=['lstm', 'siamese_lstm', 'bert', 'vanilla_lstm', 'vanilla_siamese_lstm'])
    args = parser.parse_args()

    main(**vars(args))