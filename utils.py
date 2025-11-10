import torch
from torchsummary import summary
from model import Net

def print_summary():
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = Net().to(device)
    # CIFAR-10 input
    summary(model, (3, 32, 32))

if __name__ == "__main__":
    print_summary()
