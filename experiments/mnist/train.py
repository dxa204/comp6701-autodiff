from data import load_mnist

X_train, y_train, X_test, y_test = load_mnist()

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)
print("Test images:", X_test.shape)
print("Test labels:", y_test.shape)
