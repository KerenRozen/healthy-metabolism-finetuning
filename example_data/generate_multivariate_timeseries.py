
import argparse
import os
import numpy as np
import pandas as pd


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate multivariate time series data from CSV files')
    parser.add_argument('--data_dir', type=str, help='Root directory containing the data')
    args = parser.parse_args()

    data_dir = args.data_dir

    train_df = pd.read_csv(os.path.join(data_dir, 'train.csv'), index_col=0)
    x_train = train_df.iloc[:, :98].values
    x_train = x_train.reshape(-1, 14, 7)
    y_train = train_df.iloc[:, 98].values
    y_train = np.eye(2)[y_train.astype(int)]

    val_df = pd.read_csv(os.path.join(data_dir, 'val.csv'), index_col=0)
    x_val = val_df.iloc[:, :98].values
    x_val = x_val.reshape(-1, 14, 7)
    y_val = val_df.iloc[:, 98].values
    y_val = np.eye(2)[y_val.astype(int)]

    test_df = pd.read_csv(os.path.join(data_dir, 'test.csv'), index_col=0)
    x_test = test_df.iloc[:, :98].values
    x_test = x_test.reshape(-1, 14, 7)
    y_test = test_df.iloc[:, 98].values
    y_test = np.eye(2)[y_test.astype(int)]

    np.save(os.path.join(data_dir, 'x_train.npy'), x_train)
    np.save(os.path.join(data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(data_dir, 'x_val.npy'), x_val)
    np.save(os.path.join(data_dir, 'y_val.npy'), y_val)
    np.save(os.path.join(data_dir, 'x_test.npy'), x_test)
    np.save(os.path.join(data_dir, 'y_test.npy'), y_test)

    print(f"Data saved in {data_dir}")