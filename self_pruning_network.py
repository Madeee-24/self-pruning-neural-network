"""
Self-Pruning Neural Network Implementation
==========================================

This script implements a neural network that learns to prune itself during training.
The network uses learnable "gates" (parameters between 0 and 1) to multiply weights,
allowing the network to effectively remove unimportant connections through L1 regularization
on the gate values.

Key Components:
1. PrunableLinear: Custom linear layer with learnable gates
2. Self-pruning network trained on CIFAR-10
3. Training loop with sparsity regularization
4. Evaluation and visualization of results
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import json
from datetime import datetime
import os


# ============================================================================
# PART 1: PRUNABLE LINEAR LAYER
# ============================================================================

class PrunableLinear(nn.Module):
    """
    A custom linear layer with learnable gates that allow self-pruning.
    
    Each weight w_ij is multiplied by a gate g_ij (between 0 and 1).
    The gates are initialized to a high value (to start with no pruning) and
    can be learned to approach 0, effectively removing connections.
    
    Forward pass:
        gates = sigmoid(gate_scores)
        pruned_weights = weight * gates
        output = pruned_weights @ input + bias
    """
    
    def __init__(self, in_features, out_features, bias=True):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weight and bias parameters
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        # Gate scores - will be transformed to gates via sigmoid
        # Initialized to 0 so that sigmoid(0) = 0.5 initially
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Initialize parameters
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights and gates using proper initialization schemes."""
        # Weight initialization using Kaiming uniform
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        
        # Gate scores initialization: start at 0 so sigmoid gives 0.5
        # This means gates start at 0.5 (all weights active at medium strength)
        nn.init.zeros_(self.gate_scores)
        
        # Bias initialization
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / np.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(self, x):
        """
        Forward pass with pruning gates.
        
        Args:
            x: Input tensor of shape (batch_size, in_features)
        
        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        # Transform gate_scores to gates in range [0, 1] using sigmoid
        gates = torch.sigmoid(self.gate_scores)
        
        # Element-wise multiplication to create pruned weights
        pruned_weights = self.weight * gates
        
        # Standard linear operation with pruned weights
        return F.linear(x, pruned_weights, self.bias)
    
    def get_gates(self):
        """Returns the current gate values (sigmoid of gate_scores)."""
        return torch.sigmoid(self.gate_scores)
    
    def count_active_gates(self, threshold=1e-2):
        """Count gates above a given threshold (active connections)."""
        gates = self.get_gates()
        return (gates > threshold).sum().item()
    
    def count_total_gates(self):
        """Count total number of gates."""
        return self.weight.numel()


# ============================================================================
# PART 2: NEURAL NETWORK WITH PRUNABLE LAYERS
# ============================================================================

class PrunableNetwork(nn.Module):
    """
    A feed-forward neural network for CIFAR-10 classification using PrunableLinear layers.
    
    Architecture:
    - Input: 3072 (32x32x3)
    - Hidden layers: configurable width
    - Output: 10 classes
    """
    
    def __init__(self, hidden_sizes=[512, 256, 128]):
        super(PrunableNetwork, self).__init__()
        
        # Input size for CIFAR-10 (32x32 images with 3 channels)
        input_size = 32 * 32 * 3  # 3072
        num_classes = 10
        
        # Build network with prunable layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(PrunableLinear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        
        # Output layer (also prunable)
        layers.append(PrunableLinear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
        self.hidden_sizes = hidden_sizes
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32)
        
        Returns:
            Logits of shape (batch_size, 10)
        """
        # Flatten image
        x = x.view(x.size(0), -1)
        return self.network(x)
    
    def get_all_gates(self):
        """Returns a list of all gate tensors from prunable layers."""
        gates = []
        for module in self.network:
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates())
        return gates
    
    def calculate_sparsity(self, threshold=1e-2):
        """
        Calculate the sparsity of the network.
        
        Sparsity is the percentage of gates below the threshold (effectively pruned).
        
        Args:
            threshold: Gate value threshold below which a connection is considered pruned
        
        Returns:
            Sparsity percentage (0-100)
        """
        total_gates = 0
        pruned_gates = 0
        
        for module in self.network:
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                total_gates += gates.numel()
                pruned_gates += (gates < threshold).sum().item()
        
        if total_gates == 0:
            return 0
        
        return (pruned_gates / total_gates) * 100
    
    def get_gate_statistics(self):
        """
        Get statistics about gate values for analysis.
        
        Returns:
            Dict with statistics
        """
        all_gates = []
        for module in self.network:
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                all_gates.append(gates.detach().cpu().flatten())
        
        all_gates = torch.cat(all_gates)
        
        return {
            'mean': all_gates.mean().item(),
            'std': all_gates.std().item(),
            'min': all_gates.min().item(),
            'max': all_gates.max().item(),
            'median': all_gates.median().item(),
            'gates': all_gates.detach().cpu().numpy()
        }


# ============================================================================
# PART 3: TRAINING AND EVALUATION
# ============================================================================

def calculate_sparsity_loss(model):
    """
    Calculate the sparsity regularization loss.
    
    This is the L1 norm of all gate values across all prunable layers.
    By penalizing the sum of gates, we encourage gates to become 0.
    
    Returns:
        Scalar tensor representing the total sparsity loss
    """
    sparsity_loss = 0
    for module in model.network:
        if isinstance(module, PrunableLinear):
            gates = module.get_gates()
            # L1 norm: sum of absolute values (gates are positive, so just sum)
            sparsity_loss += gates.sum()
    
    return sparsity_loss


def train_epoch(model, train_loader, optimizer, criterion, lambda_sparse, device):
    """
    Train for one epoch.
    
    Args:
        model: Network to train
        train_loader: DataLoader for training data
        optimizer: Optimizer for parameter updates
        criterion: Classification loss (e.g., CrossEntropyLoss)
        lambda_sparse: Weight for sparsity loss term
        device: Device to run on (cpu or cuda)
    
    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0
    num_batches = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(images)
        
        # Calculate losses
        classification_loss = criterion(outputs, labels)
        sparsity_loss = calculate_sparsity_loss(model)
        
        # Total loss = classification + sparsity regularization
        total_loss_batch = classification_loss + lambda_sparse * sparsity_loss
        
        # Backward pass and optimization
        optimizer.zero_grad()
        total_loss_batch.backward()
        optimizer.step()
        
        total_loss += total_loss_batch.item()
        num_batches += 1
    
    return total_loss / num_batches


def evaluate(model, test_loader, criterion, device):
    """
    Evaluate model on test data.
    
    Args:
        model: Network to evaluate
        test_loader: DataLoader for test data
        criterion: Loss function
        device: Device to run on
    
    Returns:
        Tuple of (accuracy, average_loss)
    """
    model.eval()
    correct = 0
    total = 0
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item()
            num_batches += 1
    
    accuracy = 100 * correct / total
    avg_loss = total_loss / num_batches
    
    return accuracy, avg_loss


def train_model(model, train_loader, test_loader, criterion, optimizer, 
                lambda_sparse, num_epochs, device, verbose=True):
    """
    Complete training loop.
    
    Args:
        model: Network to train
        train_loader: Training data loader
        test_loader: Test data loader
        criterion: Loss function
        optimizer: Optimizer
        lambda_sparse: Sparsity regularization weight
        num_epochs: Number of epochs to train
        device: Device to run on
        verbose: Whether to print progress
    
    Returns:
        Dict with training history
    """
    history = {
        'train_loss': [],
        'test_accuracy': [],
        'test_loss': [],
        'sparsity': []
    }
    
    for epoch in range(num_epochs):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, 
                                lambda_sparse, device)
        
        # Evaluate
        test_acc, test_loss = evaluate(model, test_loader, criterion, device)
        sparsity = model.calculate_sparsity()
        
        # Record history
        history['train_loss'].append(train_loss)
        history['test_accuracy'].append(test_acc)
        history['test_loss'].append(test_loss)
        history['sparsity'].append(sparsity)
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] - "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Test Acc: {test_acc:.2f}%, "
                  f"Sparsity: {sparsity:.2f}%")
    
    return history


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_gate_distribution(model, lambda_sparse, save_path=None):
    """
    Plot the distribution of gate values for the trained model.
    
    This should show a spike near 0 for pruned connections and a cluster
    away from 0 for active connections.
    
    Args:
        model: Trained model
        lambda_sparse: Lambda value used for training
        save_path: Path to save the plot
    """
    stats = model.get_gate_statistics()
    gates = stats['gates']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram of all gates
    axes[0].hist(gates, bins=100, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Gate Value', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title(f'Distribution of Gate Values (λ={lambda_sparse})', fontsize=14)
    axes[0].grid(alpha=0.3)
    
    # Log scale to see the spike at 0 better
    axes[1].hist(gates, bins=100, edgecolor='black', alpha=0.7)
    axes[1].set_yscale('log')
    axes[1].set_xlabel('Gate Value', fontsize=12)
    axes[1].set_ylabel('Frequency (log scale)', fontsize=12)
    axes[1].set_title(f'Distribution of Gate Values - Log Scale (λ={lambda_sparse})', fontsize=14)
    axes[1].grid(alpha=0.3, which='both')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Gate distribution plot saved to {save_path}")
    
    return fig


def plot_training_curves(histories, lambda_values, save_path=None):
    """
    Plot training curves for different lambda values.
    
    Args:
        histories: Dict mapping lambda -> history dict
        lambda_values: List of lambda values
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for lam in lambda_values:
        history = histories[lam]
        
        axes[0].plot(history['test_accuracy'], label=f'λ={lam}', linewidth=2)
        axes[1].plot(history['train_loss'], label=f'λ={lam}', linewidth=2)
        axes[2].plot(history['sparsity'], label=f'λ={lam}', linewidth=2)
    
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Test Accuracy (%)', fontsize=11)
    axes[0].set_title('Test Accuracy vs Epoch', fontsize=12)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Training Loss', fontsize=11)
    axes[1].set_title('Training Loss vs Epoch', fontsize=12)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    axes[2].set_xlabel('Epoch', fontsize=11)
    axes[2].set_ylabel('Sparsity (%)', fontsize=11)
    axes[2].set_title('Network Sparsity vs Epoch', fontsize=12)
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves plot saved to {save_path}")
    
    return fig


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main function to run the self-pruning network experiment."""
    
    print("=" * 70)
    print("Self-Pruning Neural Network Experiment")
    print("=" * 70)
    
    # Configuration
    BATCH_SIZE = 128
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    LAMBDA_VALUES = [0.0001, 0.001, 0.01]  # Different sparsity weights
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    GATE_THRESHOLD = 1e-2  # Threshold for considering a gate as "pruned"
    
    print(f"\nDevice: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Number of epochs: {NUM_EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Lambda values: {LAMBDA_VALUES}")
    print(f"Gate threshold: {GATE_THRESHOLD}")
    
    # Prepare data
    print("\nLoading CIFAR-10 dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), 
                           (0.2023, 0.1994, 0.2010))
    ])
    
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Results storage
    results = {}
    histories = {}
    models_dict = {}
    
    # Train models with different lambda values
    for lambda_sparse in LAMBDA_VALUES:
        print(f"\n{'='*70}")
        print(f"Training with λ = {lambda_sparse}")
        print(f"{'='*70}")
        
        # Create model
        model = PrunableNetwork(hidden_sizes=[512, 256, 128]).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        
        # Train
        history = train_model(model, train_loader, test_loader, criterion,
                            optimizer, lambda_sparse, NUM_EPOCHS, DEVICE, 
                            verbose=True)
        
        # Final evaluation
        final_acc, final_loss = evaluate(model, test_loader, criterion, DEVICE)
        sparsity = model.calculate_sparsity(threshold=GATE_THRESHOLD)
        
        results[lambda_sparse] = {
            'test_accuracy': final_acc,
            'sparsity': sparsity
        }
        
        histories[lambda_sparse] = history
        models_dict[lambda_sparse] = model
        
        print(f"\nFinal Results for λ = {lambda_sparse}:")
        print(f"  Test Accuracy: {final_acc:.2f}%")
        print(f"  Sparsity: {sparsity:.2f}%")
        print(f"  Final Test Loss: {final_loss:.4f}")
    
    # Print results table
    print(f"\n{'='*70}")
    print("RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"{'Lambda':<15} {'Test Accuracy (%)':<20} {'Sparsity (%)':<20}")
    print("-" * 55)
    for lam in LAMBDA_VALUES:
        acc = results[lam]['test_accuracy']
        sparsity = results[lam]['sparsity']
        print(f"{lam:<15.6f} {acc:<20.2f} {sparsity:<20.2f}")
    
    # Create visualizations
    print(f"\n{'='*70}")
    print("Creating visualizations...")
    print(f"{'='*70}")
    
    # Plot training curves
    plot_training_curves(histories, LAMBDA_VALUES, 
                        'training_curves.png')
    
    # Plot gate distributions for each model
    for lam in LAMBDA_VALUES:
        model = models_dict[lam]
        plot_gate_distribution(model, lam, 
                              f'gate_distribution_lambda_{lam:.6f}.png')
    
    # Save results to JSON
    results_json = {
        str(lam): {
            'test_accuracy': float(results[lam]['test_accuracy']),
            'sparsity': float(results[lam]['sparsity'])
        }
        for lam in LAMBDA_VALUES
    }
    
    with open('results.json', 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print("\nResults saved to results.json")
    print(f"\nExperiment completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    main()
