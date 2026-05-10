import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


def separate_data(data, size=1.0):

    #We reduce the size of the data to speed up the training and testing of our models
    #we start by shuffling the data to ensure a good representation of the whole dataset even with a reduced size
    data_shuffled = data.sample(frac=1).reset_index(drop=True)
    print("The data matrix has been shuffled")
    data_mini = data_shuffled.sample(frac=size)
    print(f"The data matrix has been reduced to {size*100}% of its initial size")

    X_df = data_mini.drop(columns=['ArrDelay', 'IsDelay'])
    y_delay_time = data_mini['ArrDelay'] #delay time in minutes
    y_is_delay = data_mini['IsDelay'] #is the flight delayed or not

    y_delay_time = y_delay_time.to_numpy()
    y_is_delay = y_is_delay.to_numpy()

    #We transform the textual variable into numerical variables using one-hot encoding (also called dummy encoding)
    X_df_encoded = pd.get_dummies(X_df, drop_first=True, dtype=int)
    X_df_encoded = X_df_encoded.to_numpy()
    print(f"The size of the data matrix is: {X_df_encoded.shape}") # print the new shape of the data matrix

    # Split 
    X_train, X_test, y_train_delay_time, y_test_delay_time= train_test_split(
        X_df_encoded, y_delay_time, test_size=0.2, random_state=42)
    
    X_train, X_test, y_train_is_delay, y_test_is_delay= train_test_split(
        X_df_encoded, y_is_delay, test_size=0.2, random_state=42)

    return X_train, X_test, y_train_delay_time, y_test_delay_time, y_train_is_delay, y_test_is_delay