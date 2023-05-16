import json


class ModelMetaDataLSTM ():

    def __init__(self, 
                embedding_size=None,
                hidden_size=None,  
                dropout=None,
                nlayers=None,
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

    def load(self, path):
        with open(path, 'r') as f:
            data = json.load(f)
        print ("Loaded metadata from {}".format(path))
        # print (data)
        # set metadata
        self.embedding_size = data['embedding_size']
        self.hidden_size = data['hidden_size']
        self.dropout = data['dropout']
        self.nlayers = data['nlayers']
        print ("embedding_size = ", self.embedding_size)
        print ("hidden_size = ", self.hidden_size)
        print ("dropout = ", self.dropout)
        print ("nlayers = ", self.nlayers)



    

    
    
    
