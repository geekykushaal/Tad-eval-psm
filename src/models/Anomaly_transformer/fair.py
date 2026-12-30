"""Train the Anomaly Transformer on PSM without using test data.
Run from inside the official repo:  python fair.py
"""
import numpy as np
np.Inf = np.inf
import torch
from sklearn.preprocessing import StandardScaler
import data_factory.data_loader as dl
from solver import Solver

torch.manual_seed(0)
np.random.seed(0)


def load(path):
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    return np.nan_to_num(data[:, 1:])


def init(self, data_path, win_size, step, mode="train"):
    # first 80% for training, last 20% for validation
    self.mode, self.step, self.win_size = mode, step, win_size
    full = load(data_path + "/train.csv")
    n = int(len(full) * 0.8)
    scaler = StandardScaler().fit(full[:n])
    self.train = scaler.transform(full[:n])
    self.val = scaler.transform(full[n:])
    self.test = scaler.transform(load(data_path + "/test.csv"))
    self.test_labels = load(data_path + "/test_label.csv")


dl.PSMSegLoader.__init__ = init

solver = Solver(dict(
    data_path="dataset/PSM", dataset="PSM", batch_size=256, win_size=100,
    lr=1e-4, num_epochs=3, k=3, input_c=25, output_c=25,
    anormly_ratio=1, model_save_path="checkpoints_fair_0"))

solver.test_loader = solver.vali_loader  # early stopping on validation
solver.train()
