# =====================================================
# Movie Recommendation System
# Models: SVD (Main) and Collaborative Filtering (Baseline)
# Dataset: MovieLens 100K
# =====================================================

import numpy as np
import random
random.seed(42)  # For reproducibility

# ======================================================
# Step 1: Load Data
# ======================================================

# This data set consists of:
# 100,000 ratings (1-5) from 943 users on 1682 movies. 
# Each user has rated at least 20 movies.

# Constants
NUM_USERS = 943
NUM_MOVIES = 1682

# Load file and organize data into a tuple
def load_data(filepath):
    ratings = []

    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            user_id = int(parts[0])
            movie_id = int(parts[1])
            rating = float(parts[2])
            ratings.append((user_id, movie_id, rating))

    return ratings

# Load training and testing data
train_data = load_data('u1.base')
test_data = load_data('u1.test')

print(f"Training ratings: {len(train_data)}")
print(f"Testing ratings: {len(test_data)}")

# ======================================================
# Step 2: Build User-Movie Matrix
# ======================================================   

# Function to build matrix
def create_matrix(data, num_users, num_movies):
    # Matrix (943 rows, 1682 columns) filled with zeros
    matrix = np.zeros((num_users, num_movies))

    # Fill the matrix with ratings from the data
    for user_id, movie_id, rating in data:
        matrix[user_id - 1][movie_id - 1] = rating

    return matrix
# Create the user-movie matrix for training data
train_matrix = create_matrix(train_data, NUM_USERS, NUM_MOVIES)

print(f"Matrix shape: {train_matrix.shape}")

# ======================================================
# Step 3: Normalize Matrix (Mean-Centering)
# ======================================================

# Mean-Centering Normalization: subtracting each user's average rating from all of their individual ratings to reduce bias in predictions.
def normalize_matrix(matrix):
    # np.mean(matrix, axis=1) but need to ignore unrated movies (0s)
    user_means =  np.true_divide(matrix.sum(axis=1), (matrix != 0).sum(axis=1))
    # Create a copy of the matrix to avoid modifying the original
    normalized = matrix.copy()

    for i in range(NUM_USERS):
        # selects non-zero cells for user i and subtracts that user's mean from those cells
        normalized[i, matrix[i] != 0] -= user_means[i]

    return normalized, user_means

# Store the two return values from function
normalized_matrix, user_means = normalize_matrix(train_matrix)

print(f"Sample mean ratings - User 1: {user_means[0]:.2f}, User 3: {user_means[2]:.2f}, User 9: {user_means[8]:.2f}")

# ======================================================
# Step 4: Collaborative Filtering (Baseline Model)
# ======================================================

# Collaborative Filtering finds similar users based on their ratings 
# and predicts a user's rating for a movie based on the ratings of those similar users.

# Cosine similarity function to measure how similar two user's rating vectors are
# Each user is represented as a vector of their ratings for all movies
# Cosine similarity measures angle between two vectors, the smaller the angle, the more similar the users are
def cosine_similarity(user1, user2):
   dot_product = np.dot(user1, user2)
   norm1 = np.linalg.norm(user1)
   norm2 = np.linalg.norm(user2)

   if norm1 == 0 or norm2 == 0:
       return 0
   
   return dot_product / (norm1 * norm2)

# Predict rating function
def predict_rating(matrix, user_id, movie_id, k=20):
    target_user = matrix[user_id - 1]

    # If the user has already rated the movie, return that rating
    if matrix[user_id - 1][movie_id - 1] != 0:
        return matrix[user_id - 1][movie_id - 1]
    
    # Calculate similarities between target user and all other users
    similarities = []
    for i in range(NUM_USERS):
        if i != user_id - 1:
            sim = cosine_similarity(target_user, matrix[i])
            similarities.append((i, sim))

    # sort the similarities in descending order
    similarities.sort(key=lambda x: x[1], reverse=True)
    # Select the top k similar users
    top_k = similarities[:k]

    # Calculate the weighted average of the ratings from the top k similar users
    numerator = 0
    denominator = 0
    for i, sim in top_k:
        neighbor_rating = matrix[i][movie_id - 1]
        if neighbor_rating != 0:
            numerator += sim * neighbor_rating
            denominator += sim
    if denominator == 0:
        return 0
    
    return numerator / denominator

# ======================================================
# Step 5: Singular Value Decomposition - SVD (Main Model)
# ======================================================

# Singular Value Decomposition (Main Model)
# SVD breaks down the user-movie matrix into three matrices 
# and multiplies them back together to predict missing ratings.

def svd_predict(matrix, k=50):
    # SVD formula: U is user matrix, sigma is importance values, Vt is movie matrix
    U, sigma, Vt = np.linalg.svd(matrix, full_matrices=False)

    # Keep only the top k singular values and corresponding vectors
    U_k = U[:, :k]
    sigma_k = sigma[:k]
    Vt_k = Vt[:k, :]
    # Reconstruct matrix by multiplying the three matrices back together
    predicted_matrix = np.dot(np.dot(U_k, np.diag(sigma_k)), Vt_k)

    return predicted_matrix

svd_matrix = svd_predict(normalized_matrix, k=50)

print(f"SVD predicted matrix shape: {svd_matrix.shape}")

# ======================================================
# Step 6: Evaluation - RMSE, MAE, Precision@10
# ======================================================

# Evaluation - calculate RMSE, MAE, and Precision@K to measure how well both models performed
# Root Mean Squared Error (RMSE): average size of prediction errors, penalizes large errors more
# Mean Absolute Error (MAE): average absolute difference between predicted and actual ratings
# Precision@K: how many of the top K recommended movies user actually liked (rated 4 or 5)

def evaluate(predicted_matrix, test_data, user_means):
    total_squared_error = 0 # accumulate squared errors for RMSE
    total_absolute_error = 0 # accumulate absolute errors for MAE
    count = 0 # count the number of predictions made

    for user_id, movie_id, actual_rating in test_data:
        # obtains predicted rating from matrix, adds user's mean back, -1 for zero-based indexing
        predicted_rating = predicted_matrix[user_id - 1][movie_id - 1] + user_means[user_id - 1]
        # calculate the error between predicted and actual ratings
        error = predicted_rating - actual_rating
        total_squared_error += error ** 2
        total_absolute_error += abs(error)
        count += 1
    rmse = np.sqrt(total_squared_error / count)
    mae = total_absolute_error / count

    return rmse, mae

svd_rmse, svd_mae = evaluate(svd_matrix, test_data, user_means)

print(f"SVD - Root Mean Squared Error (RMSE): {svd_rmse:.4f}")
print(f"SVD - Mean Absolute Error (MAE): {svd_mae:.4f}")

# ======================================================
# Step 6b: 5-Fold Cross-Validation (SVD)
# ======================================================

# Cross-validation trains and evaluates the SVD model on all 5 predefined
# train/test folds (u1-u5) to check that performance is consistent and not
# just a result of the specific u1 train/test split used above.
def cross_validate_svd(k=50):
    fold_rmse_scores = []
    fold_mae_scores = []

    for fold in range(1, 6):
        fold_train_data = load_data(f'u{fold}.base')
        fold_test_data = load_data(f'u{fold}.test')

        fold_train_matrix = create_matrix(fold_train_data, NUM_USERS, NUM_MOVIES)
        fold_normalized_matrix, fold_user_means = normalize_matrix(fold_train_matrix)

        fold_svd_matrix = svd_predict(fold_normalized_matrix, k=k)
        fold_rmse, fold_mae = evaluate(fold_svd_matrix, fold_test_data, fold_user_means)

        fold_rmse_scores.append(fold_rmse)
        fold_mae_scores.append(fold_mae)

        print(f"Fold {fold} - RMSE: {fold_rmse:.4f}, MAE: {fold_mae:.4f}")

    return fold_rmse_scores, fold_mae_scores

print("\nRunning 5-fold cross-validation for SVD...")
cv_rmse_scores, cv_mae_scores = cross_validate_svd(k=50)

print(f"\nSVD Cross-Validation - Average RMSE: {np.mean(cv_rmse_scores):.4f}")
print(f"SVD Cross-Validation - Average MAE: {np.mean(cv_mae_scores):.4f}")

# Separate evaluation function for collaborative filtering calls predict_rating instead of using matrix
def evaluate_cf(test_sample, matrix):
    total_squared_error = 0
    total_absolute_error = 0
    count = 0

    for user_id, movie_id, actual_rating in test_sample:
        predicted_rating = predict_rating(matrix, user_id, movie_id)
        error = predicted_rating - actual_rating
        total_squared_error += error ** 2
        total_absolute_error += abs(error)
        count += 1
    cf_rmse = np.sqrt(total_squared_error / count)
    cf_mae = total_absolute_error / count

    return cf_rmse, cf_mae

# Sample 500 random test ratings for CF evaluation since too slow for all 20,000 test ratings
cf_test_data = random.sample(test_data, 500)
cf_rmse, cf_mae = evaluate_cf(cf_test_data, train_matrix)

print(f"CF - Root Mean Squared Error (RMSE): {cf_rmse:.4f}")
print(f"CF - Mean Absolute Error (MAE): {cf_mae:.4f}")

# Precision@K function to evaluate how many of the top K recommended movies user actually liked (rated 4 or 5)
# k=10 means top 10 recommendations
def precision_at_k(train_matrix, test_data, predicted_matrix, k=10):
    # Dictionary to store the movies each user liked (rated 4 or 5) in the test set
    user_liked = {}

    for user_id, movie_id, actual_rating in test_data:
        if actual_rating >= 4:
            if user_id not in user_liked:
                user_liked[user_id] = []
            user_liked[user_id].append(movie_id)
    
    # Store and calculate precision for each user and average it
    precision_scores = []
    
    for user_id, liked_movies in user_liked.items():
        # Find movies that the user has not rated in the training set (unseen movies)
        unseen_movies = [m for m in range(1, NUM_MOVIES + 1) if train_matrix[user_id - 1][m - 1] == 0]
        # Get predicted ratings for unseen movies, sort them, and take the top K
        scored_unseen = [(m, predicted_matrix[user_id - 1][m - 1]) for m in unseen_movies]
        scored_unseen.sort(key=lambda x: x[1], reverse=True)
        top_k = scored_unseen[:k]
        top_k_movie_ids = set(m for m, score in top_k)
        # Counts amount correctly predicted and calculates precision for that user
        correct_recommendations = len([m for m in top_k_movie_ids if m in liked_movies])
        precision_scores.append(correct_recommendations / k)

    return np.mean(precision_scores) if precision_scores else 0

svd_precision_at_10 = precision_at_k(train_matrix, test_data, svd_matrix, k=10)

print(f"SVD - Precision@10: {svd_precision_at_10:.4f}")

# Evaluate CF Precision@10 using training matrix as the predicted ratings
# CF recommends based on existing user ratings rather than a reconstructed matrix
cf_precision_at_10 = precision_at_k(train_matrix, cf_test_data, train_matrix, k=10)

print(f"CF - Precision@10: {cf_precision_at_10:.4f}")

# ======================================================
# Step 7: Generate Movie Recommendations
# ======================================================

# Load movie titles from file and generate recommendations for a specific user
def load_movies(filepath):
    movie_titles = {}

    with open(filepath, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('|')
            movie_id = int(parts[0])
            title = parts[1]
            movie_titles[movie_id] = title

    return movie_titles

movie_titles = load_movies('u.item')

print(f"Loaded {len(movie_titles)} movies.")

# Generate recommendations for a specific user based on predicted ratings
def get_recommendations(user_id, predicted_matrix, train_matrix, movie_titles, user_means, n=10):
    # Gets the user's row from training matrix
    user_ratings = train_matrix[user_id - 1]
    # Finds movies that the user has not rated (unseen movies)
    unseen_movies = [m for m in range(1, NUM_MOVIES + 1) if user_ratings[m - 1] == 0]
    scored_unseen = [(m, predicted_matrix[user_id - 1][m - 1] + user_means[user_id - 1]) for m in unseen_movies]
    scored_unseen.sort(key=lambda x: x[1], reverse=True)
    top_n = scored_unseen[:n]
    recommendations = [(movie_titles.get(m, "Unknown"), score) for m, score in top_n]

    return recommendations

# Get top 10 recommendations for a user selected by the user (e.g., User 1)
print("\nWelcome to my Movie Recommendation System!")
user_id = int(input("Enter a user ID (1-943) to get recommendations for selected user: "))

# Validates user input to ensure it's within the valid range of user IDs
while user_id < 1 or user_id > NUM_USERS:
    print(f"Invalid user ID. Please enter a number between 1 and {NUM_USERS}.")
    user_id = int(input("Enter a user ID (1-943) to get recommendations for selected user: "))

# Displays selected user's average rating and top 5 rated movies, then generates top 10 predicted movie recommendations based on SVD model
recommendations_user = get_recommendations(user_id, svd_matrix, train_matrix, movie_titles, user_means, n=10)
print(f"\nUser {user_id} average rating: {user_means[user_id - 1]:.2f}")

user_ratings = train_matrix[user_id - 1]
rated_movies = [(m+1, user_ratings[m]) for m in range(NUM_MOVIES) if user_ratings[m] != 0]
rated_movies.sort(key=lambda x: x[1], reverse=True)
rated_movies = rated_movies[:5]

print(f"\nTop 5 movies rated by User {user_id}:")
for i, (movie_id, score) in enumerate(rated_movies, start=1):
    print(f"{i}. {movie_titles.get(movie_id, 'Unknown')} - Rating: {score:.2f}")

print(f"\nTop 10 movie recommendations for User {user_id}:")
for i, (title, score) in enumerate(recommendations_user, start=1):
    print(f"{i}. {title} - Predicted Rating: {score:.2f}")
