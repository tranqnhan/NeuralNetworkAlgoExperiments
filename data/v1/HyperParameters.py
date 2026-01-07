from torch import nn, optim, accelerator

from NeuralNetwork import NeuralNetwork

class HyperParameters:
    def __init__(self):
        self.device = accelerator.current_accelerator().type if accelerator.is_available() else "cpu"
        self.learning_rate = 0.001
        self.batch_size = 1
        self.epochs = 5000
        self.model = NeuralNetwork().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.loss_fn = nn.CrossEntropyLoss()

PARAMS = HyperParameters()