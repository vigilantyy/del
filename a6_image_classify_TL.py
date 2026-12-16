from keras.applications.vgg16 import VGG16

# Displayed model summary to understand the architecture
model = VGG16()
model.summary()

from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array
from keras.applications.vgg16 import preprocess_input
from keras.applications.vgg16 import decode_predictions

# Load an image from file
image = load_img('ballimages.jpeg', target_size=(224, 224))
# Convert the image pixels to a numpy array
image = img_to_array(image)
# Reshape data for the model
image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
# Prepare the image for the VGG model
image = preprocess_input(image)

# Inspect preprocessed array
image

# Predict probabilities and convert to class labels
yhat = model.predict(image)
label = decode_predictions(yhat)
label

# Extract and print the top classification
label = label[0][0]
print('%s (%.2f%%)' % (label[1], label[2] * 100))