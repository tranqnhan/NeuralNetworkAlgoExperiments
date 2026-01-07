from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch import tensor

from HyperParameters import PARAMS

# 0 1 2 3 4 5 6 7
class TrainDataSet(Dataset):
    def __init__(self):
        self.length = 8

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        
        inputData = [int(idx & (1 << i) != 0) for i in range(4)]
        outputData = [0] * 3
        outputData[idx % 3] = 1
        
        
        inputTensor = tensor(inputData).float().to(PARAMS.device)
        outputTensor = tensor(outputData).float().to(PARAMS.device)
        return inputTensor, outputTensor 


# 8 9 10 11 12 13 14 15
class TestDataSet(Dataset):
    def __init__(self):
        self.length = 8

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        idx += 8

        inputData = [int(idx & (1 << i) != 0) for i in range(4)]
        outputData = [0] * 3
        outputData[idx % 3] = 1
        
        
        inputTensor = tensor(inputData).float().to(PARAMS.device)
        outputTensor = tensor(outputData).float().to(PARAMS.device)
        return inputTensor, outputTensor 

class ProcessData:
    def __init__(self):
        self.TRAIN_DATASET = TrainDataSet()
        self.TEST_DATASET = TestDataSet()
        self.TRAIN_DATALOADER = DataLoader(self.TRAIN_DATASET, batch_size=PARAMS.batch_size, shuffle=True)
        self.TEST_DATALOADER = DataLoader(self.TEST_DATASET, batch_size=PARAMS.batch_size, shuffle=True)

DATA = ProcessData()