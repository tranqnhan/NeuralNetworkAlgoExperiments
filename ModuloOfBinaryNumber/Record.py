from pathlib import Path
from torch import save as torchSave

class Record:
    def __init__(self):
        self.model_path = "data/3modulo4bit.pt"
        self.test_path  = "data/testacc.csv"
        self.train_path = "data/trainacc.csv"

        self.check_path()

        self.test_file = open(self.test_path, "a")
        self.train_file = open(self.train_path, "a")
        
    def check_path(self):
        paths = [self.model_path, self.test_path, self.train_path]

        for p in paths:
            file_path = Path(p)

            if file_path.is_file():
                print(f"The file '{file_path}' exists. Please move the file to avoid overwritten data.")
                exit(1)

    def save_model(self, model):
        torchSave(model.state_dict(), self.model_path)

    def write_test(self, accuracy, loss):
        self.test_file.write(str(accuracy) + "," + str(loss) + "\n")

    def write_train(self, accuracy, loss):
        self.train_file.write(str(accuracy) + "," + str(loss) + "\n")

    def close_files(self):
        self.test_file.close()
        self.train_file.close()

RECORD = Record()