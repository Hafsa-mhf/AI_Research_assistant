import math

X = [[1.0, 2.0], [2.0, 1.0], [0.5, 3.0], [3.0, 0.5]]
y = [1, 0, 1, 0]

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def predict(w, b, x):
    z = sum(wj * xj for wj, xj in zip(w, x)) + b
    return sigmoid(z)

def loss(w, b, X, y):
    total = 0
    for xi, yi in zip(X, y):
        p = predict(w, b, xi)
        total += -(yi * math.log(p) + (1 - yi) * math.log(1 - p))
    return total / len(X)

def train(X, y, lr=0.1, steps=100):
    w = [0.0, 0.0]
    b = 0.0
    for step in range(steps):
        for xi, yi in zip(X, y):
            p = predict(w, b, xi)
            error = p - yi
            for j in range(len(w)):
                w[j] -= lr * error * xi[j]
            b -= lr * error
        if step % 10 == 0:
            print(step, loss(w, b, X, y))
    return w, b

w, b = train(X, y)
print("final weights:", w, "bias:", b)
print()
print("Checking predictions on the training data:")
for xi, yi in zip(X, y):
    p = predict(w, b, xi)
    print(f"  x={xi}, true y={yi}, predicted p={p:.3f}")