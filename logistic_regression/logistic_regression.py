import numpy as np


class LogisticRegression:
    """
    A logistic regression classifier implemented from scratch.
    
    This class implements binary logistic regression using gradient descent
    to fit the model parameters.
    """
    
    def __init__(self, learning_rate=0.01, max_iter=1000, tol=1e-6, fit_intercept=True):
        """
        Initialize the logistic regression model.
        
        Parameters:
        -----------
        learning_rate : float, default=0.01
            The learning rate for gradient descent.
        max_iter : int, default=1000
            Maximum number of iterations for gradient descent.
        tol : float, default=1e-6
            Tolerance for convergence. Training stops if the change in cost
            is less than this value.
        fit_intercept : bool, default=True
            Whether to fit an intercept term (bias).
        """
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.weights = None
        self.cost_history = []
    
    def _sigmoid(self, z):
        """
        Compute the sigmoid function.
        
        Parameters:
        -----------
        z : array-like
            Input values.
            
        Returns:
        --------
        sigmoid : array-like
            Sigmoid of input values.
        """
        # Clip z to prevent overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def _add_intercept(self, X):
        """
        Add intercept term to feature matrix.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix.
            
        Returns:
        --------
        X_with_intercept : array-like, shape (n_samples, n_features + 1)
            Feature matrix with intercept column.
        """
        intercept = np.ones((X.shape[0], 1))
        return np.hstack((intercept, X))
    
    def _compute_cost(self, X, y, weights):
        """
        Compute the logistic regression cost (negative log-likelihood).
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix.
        y : array-like, shape (n_samples,)
            Target labels (0 or 1).
        weights : array-like, shape (n_features,)
            Model weights.
            
        Returns:
        --------
        cost : float
            The logistic regression cost.
        """
        m = X.shape[0]
        h = self._sigmoid(X @ weights)
        # Avoid log(0) by adding small epsilon
        epsilon = 1e-15
        h = np.clip(h, epsilon, 1 - epsilon)
        cost = -(1/m) * np.sum(y * np.log(h) + (1 - y) * np.log(1 - h))
        return cost
    
    def _compute_gradient(self, X, y, weights):
        """
        Compute the gradient of the cost function.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix.
        y : array-like, shape (n_samples,)
            Target labels (0 or 1).
        weights : array-like, shape (n_features,)
            Model weights.
            
        Returns:
        --------
        gradient : array-like, shape (n_features,)
            The gradient of the cost function.
        """
        m = X.shape[0]
        h = self._sigmoid(X @ weights)
        gradient = (1/m) * X.T @ (h - y)
        return gradient
    
    def fit(self, X, y):
        """
        Fit the logistic regression model to the training data.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training feature matrix.
        y : array-like, shape (n_samples,)
            Training target labels (0 or 1).
            
        Returns:
        --------
        self : LogisticRegression
            Returns self for method chaining.
        """
        # Convert to numpy arrays if needed
        X = np.array(X)
        y = np.array(y)
        
        # Validate inputs
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        
        if len(y.shape) > 1 and y.shape[1] != 1:
            raise ValueError("y must be a 1D array or column vector")
        y = y.flatten()
        
        # Add intercept if specified
        if self.fit_intercept:
            X = self._add_intercept(X)
        
        # Initialize weights to zeros
        n_features = X.shape[1]
        self.weights = np.zeros(n_features)
        
        # Gradient descent
        self.cost_history = []
        prev_cost = float('inf')
        
        for i in range(self.max_iter):
            # Compute cost and gradient
            cost = self._compute_cost(X, y, self.weights)
            gradient = self._compute_gradient(X, y, self.weights)
            
            # Update weights
            self.weights -= self.learning_rate * gradient
            
            # Store cost history
            self.cost_history.append(cost)
            
            # Check for convergence
            if abs(prev_cost - cost) < self.tol:
                break
            
            prev_cost = cost
        
        return self
    
    def predict_proba(self, X):
        """
        Predict class probabilities for samples in X.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix.
            
        Returns:
        --------
        probabilities : array-like, shape (n_samples,)
            Probability of the positive class for each sample.
        """
        if self.weights is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        X = np.array(X)
        
        # Add intercept if it was used during training
        if self.fit_intercept:
            X = self._add_intercept(X)
        
        return self._sigmoid(X @ self.weights)
    
    def predict(self, X):
        """
        Predict class labels for samples in X.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix.
            
        Returns:
        --------
        predictions : array-like, shape (n_samples,)
            Predicted class labels (0 or 1).
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= 0.5).astype(int)
    
    def score(self, X, y):
        """
        Compute the accuracy score on the given test data.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Test feature matrix.
        y : array-like, shape (n_samples,)
            True labels for X.
            
        Returns:
        --------
        accuracy : float
            Accuracy score between 0 and 1.
        """
        predictions = self.predict(X)
        y = np.array(y).flatten()
        return np.mean(predictions == y)
