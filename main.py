import time
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from collections import Counter

# Function to find neighbors within a given radius
def find_neighbors(train_data, train_labels, instance, radius):
    distances = np.linalg.norm(train_data - instance, axis=1)  # Compute Euclidean distance for all training samples
    neighbors = train_labels[distances <= radius]  # Filter neighbors within the radius
    return list(neighbors)

# Function to perform a majority vote among neighbors
def majority_vote(neighbors, default_label):
    if not neighbors:
        return default_label
    return max(set(neighbors), key=neighbors.count)

# Main classification function using Nearest Neighbor Radius (NNR)
def classify_with_NNR(data_trn: str, data_vld: str, df_tst: pd.DataFrame):
    print(f"Starting classification with {data_trn}, {data_vld}, on {len(df_tst)} test samples")

    # Load files and separate features and labels
    train_df = pd.read_csv(data_trn)
    validation_df = pd.read_csv(data_vld)

    x_train = train_df.drop(columns=["class"])
    y_train = train_df["class"]
    x_val = validation_df.drop(columns=["class"])
    y_val = validation_df["class"]

    # Normalize the data
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(df_tst)

    # Compute the distance matrix between validation and training points
    distance_matrix = np.linalg.norm(x_val_scaled[:, np.newaxis] - x_train_scaled, axis=2)

    # Compute the average distance and standard deviation
    average_distance = np.mean(distance_matrix)
    std_distance = np.std(distance_matrix)

    # Define radius values: from (mean - 2 * std) to mean
    lower_bound = max(0, average_distance - 2 * std_distance)
    upper_bound = average_distance
    radius_values = np.linspace(lower_bound, upper_bound, 50)

    # Ensure radius values are non-negative
    radius_values = radius_values[radius_values > 0]

    # Find the optimal radius
    best_radius = None
    best_accuracy = 0

    for radius in radius_values:
        predictions = []
        for val_instance in x_val_scaled:
            neighbors = find_neighbors(x_train_scaled, y_train.to_numpy(), val_instance, radius)
            default_label = Counter(y_train).most_common(1)[0][0]
            predicted_label = majority_vote(neighbors, default_label)
            predictions.append(predicted_label)

        accuracy = accuracy_score(y_val, predictions)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_radius = radius

    print(f"Optimal radius: {best_radius} with accuracy: {best_accuracy}")

    # Classify the test set with the optimal radius
    predictions = []
    for test_instance in x_test_scaled:
        neighbors = find_neighbors(x_train_scaled, y_train.to_numpy(), test_instance, best_radius)
        default_label = Counter(y_train).most_common(1)[0][0]
        predicted_label = majority_vote(neighbors, default_label)
        predictions.append(predicted_label)

    return predictions

# Student IDs
students = {'id1': '315055707', 'id2': '206872343'}

if __name__ == '__main__':
    start = time.time()

    with open('config.json', 'r', encoding='utf8') as json_file:
        config = json.load(json_file)

    df = pd.read_csv(config['data_file_test'])
    predicted = classify_with_NNR(config['data_file_train'],
                                  config['data_file_validation'],
                                  df.drop(['class'], axis=1))

    labels = df['class'].values
    if not predicted:  # Empty prediction, should not happen
        predicted = list(range(len(labels)))

    assert len(labels) == len(predicted), "Prediction length mismatch"
    print(f"Test set classification accuracy: {accuracy_score(labels, predicted)}")
    print(f"Total time: {round(time.time() - start, 0)} sec")
