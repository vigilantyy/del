import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Sequential

# 1. Loading and Preprocessing the image data
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
input_shape = (28, 28, 1)

# 2. Reshape to 4D tensor and convert to float32
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
x_train = x_train.astype("float32")
x_test = x_test.astype("float32")

# 3. Normalizing pixel values from [0, 255] to [0, 1]
x_train = x_train / 255
x_test = x_test / 255
print("shape of Training :", x_train.shape)
print("shape of Test :", x_test.shape)

# 4. Defining the model's architecture
model = Sequential()
model.add(Input(shape=input_shape))
model.add(Conv2D(28, kernel_size=(3, 3), activation="relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(200, activation="relu"))
model.add(Dropout(0.3))
model.add(Dense(10, activation="softmax"))
model.summary()

# 5. Compiling and training the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(x_train, y_train, epochs=10)

# 6. Evaluating the model's performance
test_loss, test_acc = model.evaluate(x_test, y_test)
print("loss=%.3f" % test_loss)
print("Accuracy=%.3f" % test_acc)

# 7. Visualize a sample image
image = x_train[7]  # Note: Better to test on x_test[7] (unseen data)
plt.imshow(np.squeeze(image))
plt.show()

# 8. Predicting the class of the image
image = image.reshape(1, image.shape[0], image.shape[1], image.shape[2])
predict_model = model.predict(image)
print("predicted class: {}".format(np.argmax(predict_model)))