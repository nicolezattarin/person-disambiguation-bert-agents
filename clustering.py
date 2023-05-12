import torch
from torch.utils.data import  DataLoader, RandomSampler, SequentialSampler
from torch.optim import Adam
import torch.nn as nn
from transformers import get_scheduler
from model.dataset import dataset_clustering

import os
import datetime
import random
import numpy as np



def main (
    save_dir = 'clustering_1',
):
    model_type = 'clustering'
    save_dir = os.path.join(save_dir, model_type)
    # create save_dir if it does not exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    DATA_PATH = "dataset/"+model_type
    print (f"Loading dataset...")
    # Load the dataset into a pandas dataframe.
    dataset_train = dataset_clustering(folder=DATA_PATH, dataset='train')
    dataset_val = dataset_clustering(folder=DATA_PATH, dataset='test')

    print (f"\nLoaded {len(dataset_train)} training samples")

    # DBSCAN
    from sklearn.cluster import DBSCAN
    from sklearn import metrics

    X, y = [], []
    for i, data in enumerate(dataset_train):
        X.append(data[0])
        y.append(data[1])

    db = DBSCAN().fit(X)

    labels = db.labels_
    print ("labels = ", labels)
    print ("labels.shape = ", labels.shape)
    print ("labels unique = ", np.unique(labels))
    print ("labels unique shape = ", np.unique(labels).shape)


if __name__ == "__main__":
    main()