import json


class ModelMetaDataLSTM ():

    def __init__(self, 
                embedding_size,
                hidden_size,    
                dropout, 
                nlayers,
            ):
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.nlayers = nlayers

    def __str__(self):
        return json.dumps(self.__dict__, indent=4)
    
    def __repr__(self):
        return self.__str__()

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=4)
    

    
    
    
