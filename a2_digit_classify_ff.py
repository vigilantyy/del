import random
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Note: '%matplotlib inline' is only needed if running in a Jupyter Notebook

# 1. Load the MNIST dataset
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

# Inspect data shapes and sample images
print(len(X_train))  # 60000
print(len(y_train))  # 60000
print(len(X_test))  # 10000
print(len(y_test))  # 10000

plt.matshow(X_train[102])
plt.show()
print("Label for index 102:", y_train[102])

# 2. Normalize pixel values from [0, 255] to [0, 1]
X_train = X_train / 255.0
X_test = X_test / 255.0

plt.matshow(X_train[100])
plt.show()
print("Label for index 100:", y_train[100])

# 3. Define the network architecture
model = keras.Sequential([
    keras.Input(
        shape=(28, 28)
    ),  # Modern Keras standard (replaces input_shape in Flatten)
    keras.layers.Flatten(),
    keras.layers.Dense(100, activation="relu"),
    keras.layers.Dense(
        10, activation="softmax"
    ),  # Fixed: 'softmax' is standard for multi-class (PDF used 'sigmoid')
])

# 4. Compile and train the model
model.compile(
    optimizer="SGD",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    X_train, y_train, validation_data=(X_test, y_test), epochs=11
)

# 5. Evaluate the model
test_loss, test_acc = model.evaluate(X_test, y_test)
print("Loss=%.3f" % test_loss)
print("Accuracy=%.3f" % test_acc)

# 6. Test prediction on a random image
n = random.randint(0, 9999)
plt.imshow(X_test[n])
plt.show()

predicted_value = model.predict(X_test)
print("Predicted Probabilities: ", predicted_value[n])
predicted_label = np.argmax(predicted_value[n])
print("Predicted Value:", predicted_label)

# 7. Plot training and validation accuracy
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("model accuracy")
plt.ylabel("accuracy")
plt.xlabel("epoch")
plt.legend(["train", "Validation"], loc="upper right")
plt.show()

# 8. Plot training and validation loss
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("model Loss")
plt.ylabel("Loss")
plt.xlabel("epoch")
plt.legend(["Train", "Validation"], loc="upper right")
plt.show()