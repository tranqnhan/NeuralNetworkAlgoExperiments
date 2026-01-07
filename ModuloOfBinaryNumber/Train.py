import torch
from tqdm import tqdm

from HyperParameters import PARAMS
from ProcessData import DATA
from Record import RECORD

def train():
    PARAMS.model.train()
    
    size = len(DATA.TRAIN_DATALOADER.dataset)
    num_batches = len(DATA.TRAIN_DATALOADER)

    train_loss, correct = 0, 0

    for batch, (X, y) in enumerate(DATA.TRAIN_DATALOADER):
        pred = PARAMS.model(X.to(PARAMS.device))
        loss = PARAMS.loss_fn(pred, y)
        loss.backward()
        PARAMS.optimizer.step()
        PARAMS.optimizer.zero_grad()

        train_loss += loss.item()
        correct += (pred.argmax(1) == y.argmax(1)).sum().item()
        
    train_loss /= num_batches
    correct /= size
    
    RECORD.write_train(correct, train_loss)

    
def test():
    PARAMS.model.eval()
    
    size = len(DATA.TEST_DATALOADER.dataset)
    num_batches = len(DATA.TEST_DATALOADER)
    
    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in DATA.TEST_DATALOADER:
            pred = PARAMS.model(X)
            test_loss += PARAMS.loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y.argmax(1)).sum().item()

    test_loss /= num_batches
    correct /= size

    RECORD.write_test(correct, test_loss)


def main():
    for t in tqdm(range(PARAMS.epochs), desc="Epoch"):
        train()
        test()
    print("Training Complete.")
        
    RECORD.save_model(PARAMS.model)
    RECORD.close_files()

if __name__ == "__main__":
    main()