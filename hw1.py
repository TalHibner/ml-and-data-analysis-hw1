###### Your ID ######
# ID1: 342681004
# ID2: 026548446
#####################

# imports 
import numpy as np
import pandas as pd

def preprocess(X,y):
    """
    Perform mean normalization on the features and true labels.

    Input:
    - X: Input data (m instances over n features).
    - y: True labels (m instances).

    Notes:
    Since X and y are both numpy arrays, you don't have to use np since the functions are already imported. 
    You can just use X.mean() instead of np.mean(X). The same applies to max and min functions.

    Returns:
    - X: The mean normalized inputs.
    - y: The mean normalized labels.
    """
    X =(X - X.mean(axis=0)) / (X.max(axis=0) - X.min(axis=0))   
    y = (y - y.mean(axis=0)) / (y.max(axis=0) - y.min(axis=0))  
    return X, y

def apply_bias_trick(X):
    """
    Applies the bias trick to the input data.

    Input:
    - X: Input data (m instances over n features).

    Returns:
    - X: Input data with an additional column of ones in the
        zeroth position (m instances over n+1 features).
    """

    X_col = X.reshape(X.shape[0], -1) # Ensure X is a 2D array with shape (m, n)
    trick = np.ones((X.shape[0], 1)) # Create a column of ones with the same number of rows as X
    X = np.hstack((trick, X_col)) # Concatenate the column of ones as the zeroth column of X

    return X

def compute_cost(X, y, theta):
    """
    Computes the average squared difference between an observation's actual and
    predicted values for linear regression.  

    Input:
    - X: Input data (m instances over n features).
    - y: True labels (m instances).
    - theta: the parameters (weights) of the model being learned.

    Returns:
    - J: the cost associated with the current set of parameters (single number).
    """
    
    J = 0  # We use J for the cost.
    hypothesis = X @ theta # Compute the predicted values using the current parameters
    J = np.sum(np.square(hypothesis - y)) / (2 * X.shape[0]) # Compute the cost using the formula for mean squared error
    return J

def gradient_descent(X, y, theta, alpha, num_iters):
    """
    Learn the parameters of the model using gradient descent using 
    the training set. Gradient descent is an optimization algorithm 
    used to minimize some (loss) function by iteratively moving in 
    the direction of steepest descent as defined by the negative of 
    the gradient. We use gradient descent to update the parameters
    (weights) of our model.

    Input:
    - X: Input data (m instances over n features).
    - y: True labels (m instances).
    - theta: The parameters (weights) of the model being learned.
    - alpha: The learning rate of your model.
    - num_iters: The number of updates performed.

    Returns:
    - theta: The learned parameters of your model.
    - J_history: the loss value for every iteration.
    """
    
    theta = theta.copy() # optional: theta outside the function will not change
    J_history = [] # Use a python list to save the cost value in every iteration
    m = X.shape[0] # Get the number of training examples

    for i in range(num_iters):
        hypothesis = X @ theta # Compute the predicted values using the current parameters
        error =hypothesis - y # Compute the error between predicted and true values
        sums = X.T @ error # Compute the sum of the product of errors and input features
        theta -= (alpha/m)* sums # Update the parameters using the gradient descent formula
        J_history.append(compute_cost(X, y, theta)) # Compute and save the cost for the current iteration
    return theta, J_history

def compute_pinv(X, y):
    """
    Compute the optimal values of the parameters using the pseudoinverse
    approach as you saw in class using the training set.

    #########################################
    #### Note: DO NOT USE np.linalg.pinv ####
    #########################################

    Input:
    - X: Input data (m instances over n features).
    - y: True labels (m instances).

    Returns:
    - pinv_theta: The optimal parameters of your model.
    """
    A_inv = np.linalg.inv(X.T @ X) # Compute the inverse of X^T * X
    pinv_theta = A_inv @ X.T @ y # Compute the optimal parameters using the formula theta = (X^T * X)^(-1) * X^T * y
    return pinv_theta

def efficient_gradient_descent(X, y, theta, alpha, num_iters):
    """
    Learn the parameters of your model using the training set, but stop 
    the learning process once the improvement of the loss value is smaller 
    than 1e-8. This function is very similar to the gradient descent 
    function you already implemented.

    Input:
    - X: Input data (m instances over n features).
    - y: True labels (m instances).
    - theta: The parameters (weights) of the model being learned.
    - alpha: The learning rate of your model.
    - num_iters: The number of updates performed.

    Returns:
    - theta: The learned parameters of your model.
    - J_history: the loss value for every iteration.
    """
    
    theta = theta.copy() # optional: theta outside the function will not change
    J_history = [] # Use a python list to save the cost value in every iteration
    diff = 1e-8
    m = X.shape[0] # Get the number of training examples
    prev_cost = compute_cost(X,y,theta)
    J_history.append(prev_cost)
    for i in range(num_iters):
        hypothesis = X @ theta # Compute the predicted values using the current parameters
        error =hypothesis - y # Compute the error between predicted and true values
        sums = X.T @ error # Compute the sum of the product of errors and input features
        theta -= (alpha/m)* sums # Update the parameters using the gradient descent formula

        current_cost = compute_cost(X, y, theta)
        J_history.append(current_cost) # Compute and save the cost for the current iteration

        if abs(prev_cost - current_cost) < diff:
            break

        prev_cost = current_cost
        
    return theta, J_history

def find_best_alpha(X_train, y_train, X_val, y_val, iterations):
    """
    Iterate over the provided values of alpha and train a model using 
    the training dataset. maintain a python dictionary with alpha as the 
    key and the loss on the validation set as the value.

    You should use the efficient version of gradient descent for this part. 

    Input:
    - X_train, y_train, X_val, y_val: the training and validation data
    - iterations: maximum number of iterations

    Returns:
    - alpha_dict: A python dictionary - {alpha_value : validation_loss}
    """
    
    alphas = [0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 2, 3]
    alpha_dict = {}

    np.random.seed(42)
    theta0 = 1e-4 * np.random.randn(X_train.shape[1])

    for alpha in alphas:
        theta, _ = efficient_gradient_descent(X_train, y_train, theta0.copy(), alpha, iterations)
        alpha_dict[alpha] = compute_cost(X_val, y_val, theta)

    return alpha_dict

def forward_feature_selection(X_train, y_train, X_val, y_val, best_alpha, iterations):
    """
    Forward feature selection is a greedy, iterative algorithm used to 
    select the most relevant features for a predictive model. The objective 
    of this algorithm is to improve the model's performance by identifying 
    and using only the most relevant features, potentially reducing overfitting, 
    improving accuracy, and reducing computational cost.

    You should use the efficient version of gradient descent for this part. 

    Input:
    - X_train, y_train, X_val, y_val: the input data without bias trick
    - best_alpha: the best learning rate previously obtained
    - iterations: maximum number of iterations for gradient descent

    Returns:
    - selected_features: A list of selected top 5 feature indices
    """
    selected_features = [] # Start with an empty set of selected features.
    
    n_features = X_train.shape[1]

    for _ in range(5): #Repeat until you have 5 features (not including the bias)
        best_cost = np.inf
        best_feature = None

        for feature in range(n_features): # For each feature not yet in the selected set, do the following:
            if feature not in selected_features:

                candidate = selected_features + [feature] # Add/remove the feature temporarily to/from the selected set by creating a new list.

                X_train_subset = apply_bias_trick(X_train[:, candidate])
                X_val_subset = apply_bias_trick(X_val[:, candidate])

                theta = 1e-4 * np.random.randn(X_train_subset.shape[1])#np.zeros(X_train_subset.shape[1])
                theta, _ = efficient_gradient_descent(X_train_subset, y_train, theta, best_alpha, iterations) # Train a model using the current set of selected features.

                cost = compute_cost(X_val_subset, y_val, theta) # evaluate its performance by calculating the cost or error on a validation set.

                if cost < best_cost: # Choose the feature that resulted in the best model performance.
                    best_cost = cost
                    best_feature = feature

        selected_features.append(best_feature) # permanently add it to the selected set
    
    return selected_features

def create_square_features(df):
    """
    Create square features for the input data.

    Input:
    - df: Input data (m instances over n features) as a dataframe.

    Returns:
    - df_poly: The input data with polynomial features added as a dataframe
               with appropriate feature names
    """

    df_poly = df.copy()
    
    columns = df.columns
    for i in range(len(columns)): # Adds two types of polynomial features for every pair of original columns: Squared and Interaction.
        df_poly[f'{columns[i]}^2'] = df[columns[i]] ** 2 # Squared feature
        for j in range(i + 1, len(columns)): # Avoids redundant interaction features by ensuring j > i
            df_poly[f'{columns[i]}*{columns[j]}'] = df[columns[i]] * df[columns[j]] # Interaction feature
 
    return df_poly