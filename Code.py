import torch
import torch.nn as nn
import torch.optim as optim
from mpi4py import MPI
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def create_mlp(layer_sizes, activation=nn.ReLU()):
    class MLP(nn.Module):
        def __init__(self):
            super(MLP, self).__init__()
            self.layers = nn.ModuleList()
            for i in range(len(layer_sizes) - 1):
                self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            self.activation = activation

        def forward(self, x):
            x = x.view(-1, 784)  
            for i, layer in enumerate(self.layers):
                x = layer(x)
                if i < len(self.layers) - 1:  
                    x = self.activation(x)
            return x
    return MLP()

def train_and_evaluate(model, optimizer, criterion, train_loader, val_loader, epochs=1, device='cpu'):
    model.to(device)
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        avg_loss = total_loss / num_batches
        print(f"Rank {MPI.COMM_WORLD.Get_rank()} - Epoch {epoch+1}/{epochs}, Training Loss: {avg_loss:.4f}")

    model.eval()
    true_labels = []
    pred_labels = []
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output, 1)
            true_labels.extend(target.cpu().numpy())
            pred_labels.extend(predicted.cpu().numpy())

    return {
        'accuracy': accuracy_score(true_labels, pred_labels),
        'precision': precision_score(true_labels, pred_labels, average='macro', zero_division=0),
        'recall': recall_score(true_labels, pred_labels, average='macro', zero_division=0),
        'f1_score': f1_score(true_labels, pred_labels, average='macro', zero_division=0)
    }

def select_topology(train_loader, val_loader, device):
    topologies = [
        [784, 128, 10],
        [784, 256, 128, 10],
        [784, 512, 256, 128, 10],
        [784, 64, 64, 10],
        [784, 1024, 512, 10]
    ]
    best_accuracy = 0
    best_topology = None
    for topology in topologies:
        print(f"Training topology: {topology}")
        model = create_mlp(topology)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        metrics = train_and_evaluate(model, optimizer, criterion, train_loader, val_loader, epochs=1, device=device)
        acc = metrics['accuracy']
        print(f"Topology: {topology}, Accuracy: {acc:.4f}")
        if acc > best_accuracy:
            best_accuracy = acc
            best_topology = topology
    print(f"Best Topology: {best_topology}, Accuracy: {best_accuracy:.4f}")
    return best_topology

def select_optimizer(best_topology, train_loader, val_loader, device, comm):
    optimizers = [optim.SGD, optim.Adam, optim.RMSprop]
    rank = comm.Get_rank()
    size = comm.Get_size()
    if rank < len(optimizers):
        model = create_mlp(best_topology)
        optimizer = optimizers[rank](model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        metrics = train_and_evaluate(model, optimizer, criterion, train_loader, val_loader, epochs=1, device=device)
        acc = metrics['accuracy']
        opt_index = rank
    else:
        acc = 0.0
        opt_index = -1
    results = comm.gather((opt_index, acc), root=0)
    if rank == 0:
        valid_results = [res for res in results if res[0] != -1]
        best_result = max(valid_results, key=lambda x: x[1])
        best_opt_index, best_acc = best_result
        best_optimizer = optimizers[best_opt_index]
        print(f"Best Optimizer: {best_optimizer.__name__}, Accuracy: {best_acc:.4f}")
    else:
        best_opt_index = None
    best_opt_index = comm.bcast(best_opt_index, root=0)
    return optimizers[best_opt_index]

def select_learning_rate(best_topology, best_optimizer, train_loader, val_loader, device):
    learning_rates = [0.0001, 0.001, 0.01, 0.1, 1.0]
    best_lr = None
    best_acc = 0
    for lr in learning_rates:
        print(f"Training with learning rate: {lr}")
        model = create_mlp(best_topology)
        optimizer = best_optimizer(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        metrics = train_and_evaluate(model, optimizer, criterion, train_loader, val_loader, epochs=1, device=device)
        acc = metrics['accuracy']
        print(f"Learning rate: {lr}, Accuracy: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_lr = lr
    print(f"Best Learning Rate: {best_lr}, Accuracy: {best_acc:.4f}")
    return best_lr

def select_activation(best_topology, best_optimizer, best_lr, train_loader, val_loader, device):
    activations_list = [nn.ReLU, nn.Sigmoid, nn.Tanh, nn.LeakyReLU, nn.ELU]
    best_activation_index = None
    best_acc = 0
    for idx, activation_class in enumerate(activations_list):
        activation = activation_class()
        print(f"Training with activation: {activation.__class__.__name__}")
        model = create_mlp(best_topology, activation=activation)
        optimizer = best_optimizer(model.parameters(), lr=best_lr)
        criterion = nn.CrossEntropyLoss()
        metrics = train_and_evaluate(model, optimizer, criterion, train_loader, val_loader, epochs=1, device=device)
        acc = metrics['accuracy']
        print(f"Activation: {activation.__class__.__name__}, Accuracy: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_activation_index = idx
    print(f"Best Activation: {activations_list[best_activation_index].__name__}, Accuracy: {best_acc:.4f}")
    return activations_list[best_activation_index]

def train_final_model(best_topology, best_activation, best_optimizer, best_lr, train_loader, test_loader, device):
    # best_activation is already a class, so no need to call it again.
    model = create_mlp(best_topology, activation=best_activation)  
    optimizer = best_optimizer(model.parameters(), lr=best_lr)
    criterion = nn.CrossEntropyLoss()
    metrics = train_and_evaluate(model, optimizer, criterion, train_loader, test_loader, epochs=1, device=device)
    acc = metrics['accuracy']
    print(f"Final Accuracy on Test Set: {acc:.4f}")
    return model

def generate_confusion_matrix(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.numpy())
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.ToTensor()
    mnist_full = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    indices = np.random.choice(len(mnist_full), 20000, replace=False)
    train_indices = indices[:16000]
    val_indices = indices[16000:]
    train_subset = Subset(mnist_full, train_indices)
    val_subset = Subset(mnist_full, val_indices)
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    if rank == 0:
        best_topology = select_topology(train_loader, val_loader, device)
    else:
        best_topology = None
    best_topology = comm.bcast(best_topology, root=0)

    best_optimizer = select_optimizer(best_topology, train_loader, val_loader, device, comm)

    if rank == 0:
        best_lr = select_learning_rate(best_topology, best_optimizer, train_loader, val_loader, device)
    else:
        best_lr = None
    best_lr = comm.bcast(best_lr, root=0)

    if rank == 0:
        best_activation_class = select_activation(best_topology, best_optimizer, best_lr, train_loader, val_loader, device)
    else:
        best_activation_class = None
    best_activation_class = comm.bcast(best_activation_class, root=0)
    best_activation = best_activation_class()

    if rank == 0:
        model = train_final_model(best_topology, best_activation, best_optimizer, best_lr, train_loader, test_loader, device)
        generate_confusion_matrix(model, test_loader, device)
        torch.save(model.state_dict(), 'best_model.pth')

if __name__ == '__main__':
    main()