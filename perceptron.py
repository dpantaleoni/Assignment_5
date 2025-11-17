import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Import data
data = pd.read_csv('data.csv', header=None, names=['x1', 'x2', 'label'])

# Extract features and labels
X = data[['x1', 'x2']].values
y = data['label'].values

# Plot the data
plt.figure(figsize=(10, 8))
plt.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', marker='o', label='Class 1', s=50)
plt.scatter(X[y == 0, 0], X[y == 0, 1], c='red', marker='x', label='Class 0', s=50)
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Data Visualization')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Implement perceptron using heuristic approach
def perceptron_heuristic(X, y, lr=0.1, epochs=50):
    """
    Perceptron using heuristic approach with error-based updates
    """
    np.random.seed(42)  # For reproducibility (kept for consistency)
    w = np.array([1.0, -1.0])  # Start with y = x line within plot bounds
    b = 0.0
    lines = []  # for plotting
    lines.append((w.copy(), b))  # Store initial line
    
    for epoch in range(epochs):
        updated = False  # Track if weights changed this epoch
        for xi, yi in zip(X, y):
            z = np.dot(w, xi) + b
            y_pred = 1 if z >= 0 else 0
            error = yi - y_pred
            if error != 0:  # Only update if misclassified
                w += lr * error * xi
                b += lr * error
                updated = True
        
        # Only store line if weights were updated
        if updated:
            lines.append((w.copy(), b))
        
        # Check if all points are correctly classified
        all_correct = True
        for xi, yi in zip(X, y):
            z = np.dot(w, xi) + b
            y_pred = 1 if z >= 0 else 0
            if y_pred != yi:
                all_correct = False
                break
        
        if all_correct:
            print(f"Converged after {epoch + 1} epochs")
            # Store final line if it's different from last stored
            if len(lines) == 0 or not np.array_equal(lines[-1][0], w):
                lines.append((w.copy(), b))
            break
    
    return w, b, lines

def plot_lines(X, y, lines):
    """
    Plot data points and decision lines
    """
    # Set reasonable plot limits based on data
    x1_min, x1_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    x2_min, x2_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
    
    # Plot data points
    plt.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', marker='o', label='Class 1', s=50)
    plt.scatter(X[y == 0, 0], X[y == 0, 1], c='red', marker='x', label='Class 0', s=50)
    
    x_vals = np.linspace(x1_min, x1_max, 100)
    
    # Limit intermediate lines to avoid clutter (show max 20 intermediate lines)
    num_intermediate = len(lines) - 2  # Excluding first and last
    if num_intermediate > 20:
        # Sample intermediate lines
        intermediate_indices = np.linspace(1, len(lines)-2, 20, dtype=int)
    else:
        intermediate_indices = range(1, len(lines)-1)
    
    for i, (w, b) in enumerate(lines):
        if abs(w[1]) > 1e-10:  # Avoid division by zero
            y_vals = -(w[0]/w[1])*x_vals - b/w[1]
            # Clip y_vals to plot limits
            y_vals = np.clip(y_vals, x2_min, x2_max)
            
            if i == 0:
                plt.plot(x_vals, y_vals, 'r', label='Initial', linewidth=2)
            elif i == len(lines)-1:
                plt.plot(x_vals, y_vals, 'k', label='Final', linewidth=2)
            elif i in intermediate_indices:
                plt.plot(x_vals, y_vals, 'g--', alpha=0.5, linewidth=1)
        else:
            # Handle vertical line case
            x_line = -b/w[0] if abs(w[0]) > 1e-10 else 0
            if i == 0:
                plt.axvline(x=x_line, color='r', label='Initial', linewidth=2)
            elif i == len(lines)-1:
                plt.axvline(x=x_line, color='k', label='Final', linewidth=2)
            elif i in intermediate_indices:
                plt.axvline(x=x_line, color='g', linestyle='--', alpha=0.5, linewidth=1)
    
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.xlim(x1_min, x1_max)
    plt.ylim(x2_min, x2_max)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Run perceptron with different learning rates
learning_rates = [0.001, 0.01, 0.1, 1.0, 2.0]

for lr in learning_rates:
    print(f"\n=== Learning Rate: {lr} ===")
    w, b, lines = perceptron_heuristic(X, y, lr=lr, epochs=100)
    
    # Plot results
    plt.figure(figsize=(10, 8))
    plt.title(f'Perceptron with Heuristic Approach (Learning Rate: {lr})')
    plot_lines(X, y, lines)
    
    print(f"Final weights: w1={w[0]:.4f}, w2={w[1]:.4f}, bias={b:.4f}")
    print(f"Number of epochs: {len(lines)}")

