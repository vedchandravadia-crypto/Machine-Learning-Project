import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys

if len(sys.argv) != 4:
    print("Usage: main.py <csv train file> <csv test file> <learning rate>")
    sys.exit(1)

train = pd.read_csv(sys.argv[1])

x_train = train["x"].to_numpy()
y_train = train["y"].to_numpy()

m = len(x_train)

previous_j = float('inf')
tolerance = 0.000000001
max_iterations = 10000
iterations = 0
a = float(sys.argv[3])
w = 0
b = 0

for i in range(max_iterations):

    temp = w

    w -= (a / m) * np.sum(((w * x_train) + b - y_train) * (x_train))
    b -= (a / m) * np.sum(((temp * x_train) + b - y_train))
    iterations = iterations + 1

    f_wb = w * x_train + b
    j_wb = (1 / (2 * m)) * np.sum((f_wb - y_train) ** 2)

    if(abs(previous_j - j_wb) < tolerance):
        break
    if(j_wb > previous_j):
        print("Divergence occured. Lower the learning rate.")
        sys.exit(1)

    previous_j = j_wb

print(f" w: {w} \nb: {b}\niterations: {iterations}\n\n\nPredictions:\n\nx\t\ty\t\tPredicted y\n------------------------------------------------")

test = pd.read_csv(sys.argv[2])

x_test = test["x"].to_numpy()
y_test = test["y"].to_numpy()

for i in range(len(x_test)):
    pred = w * x_test[i] + b
    print(f"{x_test[i]}\t\t{y_test[i]}\t\t{pred}")

sys.exit(0)
