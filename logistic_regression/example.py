"""
Example script demonstrating how to use the LogisticRegression class
to fit a model on data and make predictions.
"""

import warnings
import numpy as np
from sklearn.datasets import make_classification, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from logistic_regression import LogisticRegression

# Suppress deprecation warnings from sklearn/numpy
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=FutureWarning)


def example_synthetic_data():
    """
    Example using synthetic classification data.
    """
    print("=" * 60)
    print("Example 1: Synthetic Classification Data")
    print("=" * 60)
    
    # Generate synthetic binary classification dataset
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )
    
    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Standardize features (important for gradient descent)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Create and train the model
    print("\nTraining logistic regression model...")
    model = LogisticRegression(learning_rate=0.1, max_iter=1000, tol=1e-6)
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    print(f"\nTraining Accuracy: {train_score:.4f}")
    print(f"Test Accuracy: {test_score:.4f}")
    
    # Show some probability predictions
    print("\nSample predictions (first 5 test samples):")
    probabilities = model.predict_proba(X_test_scaled[:5])
    predictions = model.predict(X_test_scaled[:5])
    print("True labels:", y_test[:5])
    print("Predicted labels:", predictions)
    print("Probabilities:", probabilities)
    
    # Show cost history
    if model.cost_history:
        print(f"\nFinal cost: {model.cost_history[-1]:.4f}")
        print(f"Number of iterations: {len(model.cost_history)}")
    
    return model


def example_breast_cancer_data():
    """
    Example using the breast cancer dataset from sklearn.
    """
    print("\n" + "=" * 60)
    print("Example 2: Breast Cancer Dataset")
    print("=" * 60)
    
    # Load the breast cancer dataset
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Create and train the model
    print("\nTraining logistic regression model...")
    model = LogisticRegression(learning_rate=0.1, max_iter=2000, tol=1e-6)
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    print(f"\nTraining Accuracy: {train_score:.4f}")
    print(f"Test Accuracy: {test_score:.4f}")
    
    # Show some probability predictions
    print("\nSample predictions (first 5 test samples):")
    probabilities = model.predict_proba(X_test_scaled[:5])
    predictions = model.predict(X_test_scaled[:5])
    print("True labels:", y_test[:5])
    print("Predicted labels:", predictions)
    print("Probabilities:", probabilities)
    
    # Show cost history
    if model.cost_history:
        print(f"\nFinal cost: {model.cost_history[-1]:.4f}")
        print(f"Number of iterations: {len(model.cost_history)}")
    
    return model


def example_custom_data():
    """
    Example using custom simple 2D data for visualization purposes.
    """
    print("\n" + "=" * 60)
    print("Example 3: Simple 2D Custom Data")
    print("=" * 60)
    
    # Create simple 2D data
    np.random.seed(42)
    n_samples = 200
    
    # Generate two classes
    class_0 = np.random.randn(n_samples // 2, 2) + [2, 2]
    class_1 = np.random.randn(n_samples // 2, 2) + [-2, -2]
    
    X = np.vstack([class_0, class_1])
    y = np.hstack([np.zeros(n_samples // 2), np.ones(n_samples // 2)])
    
    # Shuffle
    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]
    
    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Create and train the model
    print("\nTraining logistic regression model...")
    model = LogisticRegression(learning_rate=0.1, max_iter=1000, tol=1e-6)
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    print(f"\nTraining Accuracy: {train_score:.4f}")
    print(f"Test Accuracy: {test_score:.4f}")
    
    # Show model weights
    print(f"\nModel weights: {model.weights}")
    if model.fit_intercept:
        print(f"Intercept (bias): {model.weights[0]:.4f}")
        print(f"Feature weights: {model.weights[1:]}")
    
    return model


if __name__ == "__main__":
    # Run all examples
    try:
        model1 = example_synthetic_data()
    except Exception as e:
        print(f"Error in example 1: {e}")
    
    try:
        model2 = example_breast_cancer_data()
    except Exception as e:
        print(f"Error in example 2: {e}")
    
    try:
        model3 = example_custom_data()
    except Exception as e:
        print(f"Error in example 3: {e}")
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
