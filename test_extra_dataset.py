"""
Parameters
----------

batch_size : int
    batch size

save_dir : str
    directory where checkpoints are saved. all results are saved in this directory

ndata : int
    number of data to train (default: None, all data)

data_path : str
    path to data

"""

import torch
import torch.nn as nn
import torch.optim as optim
import os
import glob
import json
import numpy as np
import pandas as pd
from torch.utils.data import  DataLoader

import seaborn as sns
import matplotlib.pyplot as plt
from model.dataset import dataset_binary
from Classifier import classifier
from model.BERTmodel import BiBertModel
from model.LSTMmodel import LSTMmodel,SiameseLSTMmodel
from model.ModelMetaData import ModelMetaDataLSTM
from model.VanillaLSTMModel import VanillaLSTMmodel, VanillaSiameseLSTMmodel


def plot_learning_curves(val_path, train_path, save_dir):
    sns.set_theme(style="white", palette="colorblind", color_codes=True, font_scale=1.5)

    print ("Plotting learning curves")
    # load data from file npy
    val = np.load(val_path)
    train = np.load(train_path)

    # plot
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.lineplot(x=range(len(val)), y=val, label='Validation', palette='Dark2', linewidth=2)
    sns.lineplot(x=range(len(train)), y=train, label='Training', palette='Dark2', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Learning Curves')
    print ("Saving learning curves to ", save_dir)
    save_dir = os.path.join(save_dir, 'learning_curves.pdf')
    plt.savefig(save_dir, dpi=300, bbox_inches='tight')


def main(
    batch_size=64,
    save_dir='checkpoints',
    ndata=100,
    data_path='dataset',
    model_type='bert'
    ):
    torch.manual_seed(1)
    save_dir = os.path.join(save_dir, model_type)

    # check that savedir exists
    if not os.path.exists(save_dir):
        raise Exception("No checkpoint found in {}".format(save_dir))

    
    print ('Loading training data...')
    model_architecture = 'lstm' if model_type in ['siamese_lstm', 'vanilla_siamese_lstm', 'lstm', 'vanilla_lstm'] else 'bert'
    data_path = os.path.join(data_path, model_architecture)
    train_dataset = dataset_binary(dataset='train', folder=data_path, ndata=ndata, model=model_architecture)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)

    print ('Loading test data...')
    test_dataset = dataset_binary(dataset='test', folder=data_path, ndata=ndata, model=model_architecture)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=True, num_workers=4)

    ##############################
    # embedding_size = 100
    # hidden_size = 100
    # nlayers = 2
    dropout = 0.4

    if model_type == 'vanilla_lstm':
        print ("Using LSTM model")
        # load metadata 
        metadata = ModelMetaDataLSTM()
        metadata.load(os.path.join(save_dir, 'metadata.json'))

        model = VanillaLSTMmodel(dropout=metadata.dropout, 
                        embedding_size=metadata.embedding_size,
                        hidden_size=metadata.hidden_size,
                        nlayers=metadata.nlayers
                        )

    elif model_type == 'vanilla_siamese_lstm':
        print ("Using Siamese LSTM model")
        metadata = ModelMetaDataLSTM()
        metadata.load(os.path.join(save_dir, 'metadata.json'))
        model = VanillaSiameseLSTMmodel(dropout=metadata.dropout, 
                        embedding_size=metadata.embedding_size,
                        hidden_size=metadata.hidden_size,
                        nlayers=metadata.nlayers
                        )
    elif model_type == 'lstm':
        print ("Using LSTM model")
        # load metadata 
        metadata = ModelMetaDataLSTM()
        metadata.load(os.path.join(save_dir, 'metadata.json'))

        model = LSTMmodel(dropout=metadata.dropout, 
                        embedding_size=metadata.embedding_size,
                        hidden_size=metadata.hidden_size,
                        nlayers=metadata.nlayers
                        )

    elif model_type == 'siamese_lstm':
        print ("Using Siamese LSTM model")
        metadata = ModelMetaDataLSTM()
        metadata.load(os.path.join(save_dir, 'metadata.json'))
        model = SiameseLSTMmodel(dropout=metadata.dropout, 
                        embedding_size=metadata.embedding_size,
                        hidden_size=metadata.hidden_size,
                        nlayers=metadata.nlayers
                        )

    elif model_type == 'bert':
        print ("Using BERT model")
        model = BiBertModel(dropout=dropout)

    #  device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print ("device = ", device)
    model.to(device)

    # classifier
    clf = classifier(model, device=device, model_type=model_architecture)
    
    # use best model if exists
    if os.path.exists(os.path.join(save_dir, 'best_model.torch')):
        print ("Loading best model")
        model.load_state_dict(torch.load(os.path.join(save_dir, 'best_model.torch')))
    else:
        raise Exception("No best model saved")

    metrics_dir = os.path.join(data_path, model_type, 'metrics')
    if not os.path.exists(metrics_dir):
        os.makedirs(metrics_dir)


    ##############################
    # test on train set
    ##############################
    print ("Starting testing on train set")
    r_train = clf.test(train_loader)
    print ("Testing on train set done")

    ##############################
    # test on test set
    ##############################
    print ("Starting testing on test set")
    r_test = clf.test(test_loader)
    print ("Testing done")

    ##############################
    # loss
    ##############################
    plot_learning_curves (os.path.join(save_dir, 'val_loss.npy'), os.path.join(save_dir, 'train_loss.npy'), metrics_dir)

    import seaborn as sns
    import matplotlib.pyplot as plt


    ##############################
    # print results and metrics
    ##############################
    results = {
        'train': r_train,
        'test': r_test,
    }     

    for d, r in results.items():
        results = r['metrics']
        report = r['report']
        cm = r['cm']
        print ("*"*20)
        print ("Results on ", d, " set")

        # print results
        print (f"\nMetrics: ")
        print (results)

        # classification report
        print ("\nClassification report: ")
        # remove last three rows (accuracy, macro avg, weighted avg)
        report = report[:-3]
        report = report.sort_values(by='f1-score', ascending=False)
        report = report.round(2)
        print (report)

        # save classification report
        report_path = os.path.join(metrics_dir, d+'_classification_report.csv')
        report.to_csv(report_path)


        # confusion matrix
        print ("\nSaving confusion matrix: ")

        #round values to 2 decimals for annot
        annot = np.round(cm,2)
        annot = annot.astype('str')
        annot[annot=='0.0']='0'

        fig, ax = plt.subplots(figsize=(18,14))
        sns.set_theme(style='white', font_scale=1.5, palette='PuBu')
        sns.heatmap(cm, cmap='PuBu', annot=annot, ax=ax, cbar=False, fmt='')
        # change index in cm to names
        fig.savefig(os.path.join(metrics_dir, d+'_confusion_matrix.pdf'), bbox_inches='tight')


        # add labels to the clustermap
        print ("Confusion matrix: ")
        sns.clustermap(cm, cmap='PuBu', annot=annot, fmt='', cbar=False,figsize=(18,14)).savefig(os.path.join(metrics_dir, d+'_confusion_matrix_clustermap.pdf'), bbox_inches='tight')

        # save top2 and top3 accuracy together with classification report in  d+'_results.csv'
        with open (os.path.join(metrics_dir, d+'_results.txt'), 'w') as f:
            # metrics 
            f.write("{:<15s} {:<10s}\n".format('metric', 'value'))
            f.write("{:<15s} {:<10s}\n".format('accuracy', str(results['accuracy'][0])))
            f.write("{:<15s} {:<10s}\n".format('recall',  str(results['recall'][0])))
            f.write("{:<15s} {:<10s}\n".format('precision',  str(results['precision'][0])))
            f.write("{:<15s} {:<10s}\n".format('f1',  str(results['f1'][0])))

            
            # classification report
            f.write(f"\n\nClassification report:\n")
            f.write ('{:<20s} {:<10s} {:<10s} {:<10s} {:<10s}\n'.format('label', 'precision', 'recall', 'f1-score', 'support'))
            for label, row in report.iterrows():
                f.write ('{:<20s} {:<10s} {:<10s} {:<10s} {:<10s}\n'.format(label, str(row['precision']), str(row['recall']), str(row['f1-score']), str(row['support'])))



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='training')
    parser.add_argument('--batch_size', type=int, default=256, \
                        help='batch size (default: 128)')
    parser.add_argument('--save_dir', type=str, default='checkpoints_small_dataset',\
                        help='directory to save checkpoints')
    parser.add_argument('--ndata', type=int, default=None, \
                        help='number of data to train (default: None)')
    parser.add_argument('--data_path', type=str, default='extra_test_dataset', \
                        help='path to data')
    parser.add_argument('--model_type', type=str, default='vanilla_lstm', \
                        help='model type: bert or lstm', choices=['bert', 'lstm', 'siamese_lstm', 'vanilla_lstm', 'vanilla_siamese_lstm'])
    args = parser.parse_args()

    main(
        **vars(args)
        )