import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from keras import regularizers
from keras.layers import Dense, Input
from keras.models import Model, Sequential
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

sns.set(style="whitegrid")
np.random.seed(203)

# 1. Load and subset the data
data = pd.read_csv(r"C:\Users\DELL\Desktop\creditcard.csv")
data = data.iloc[1:50000,]
data.head()

# 2. Scale the dataset and separate into fraud and non-fraud cases
x = data.drop(["Class"], axis=1)
y = data["Class"].values

x_scale = preprocessing.MinMaxScaler().fit_transform(x.values)
x_norm, x_fraud = x_scale[y == 0], x_scale[y == 1]

# 3. Build the Autoencoder Model
input_layer = Input(shape=(x.shape[1],))

# Encoding part
encoded = Dense(
    100, activation="tanh", activity_regularizer=regularizers.l1(10e-5)
)(input_layer)
encoded = Dense(50, activation="relu")(encoded)

# Decoding part
decoded = Dense(50, activation="tanh")(encoded)
decoded = Dense(100, activation="tanh")(decoded)

# Output layer
output_layer = Dense(x.shape[1], activation="relu")(decoded)

autoencoder = Model(input_layer, output_layer)
autoencoder.compile(optimizer="adadelta", loss="mse")

# 4. Train the model
history = autoencoder.fit(
    x_norm[0:2000],
    x_norm[0:2000],
    batch_size=256,
    epochs=10,
    shuffle=True,
    validation_split=0.20,
)

# 5. Visualization of model loss
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("model loss")
plt.ylabel("loss")
plt.xlabel("epoch")
plt.legend(["train", "validation"], loc="upper left")
plt.show()

# 6. Obtain the Latent Representations
hid_rep = Sequential()
hid_rep.add(autoencoder.layers[0])
hid_rep.add(autoencoder.layers[1])
hid_rep.add(autoencoder.layers[2])

# Generate hidden representations of two classes
norm_hid_rep = hid_rep.predict(x_norm[:3000])
fraud_hid_rep = hid_rep.predict(x_fraud)

# 7. t-SNE representation of original dataset
non_fraud = data[data["Class"] == 0].sample(1000)
fraud = data[data["Class"] == 1]
# Note: .append() is deprecated in pandas 2.0+; use pd.concat() instead
df = pd.concat([non_fraud, fraud]).sample(frac=1).reset_index(drop=True)
df.head()

X = df.drop(["Class"], axis=1).values
Y = df["Class"].values


def tsne_plot(x1, y1, name="graph.png"):
    tsne = TSNE(n_components=2, random_state=0)
    X_t = tsne.fit_transform(x1)

    plt.figure(figsize=(12, 8))
    plt.scatter(
        X_t[np.where(y1 == 0), 0],
        X_t[np.where(y1 == 0), 1],
        marker="o",
        color="g",
        linewidth=1,
        alpha=0.8,
        label="Non Fraud",
    )
    plt.scatter(
        X_t[np.where(y1 == 1), 0],
        X_t[np.where(y1 == 1), 1],
        marker="o",
        color="r",
        linewidth=1,
        alpha=0.8,
        label="Fraud",
    )

    plt.legend(loc="best")
    plt.savefig(name)
    plt.show()


tsne_plot(X, Y, "original.png")

# 8. Create dataset using latent representations and visualize
rep_x = np.append(norm_hid_rep, fraud_hid_rep, axis=0)
y_n = np.zeros(norm_hid_rep.shape[0])
y_f = np.ones(fraud_hid_rep.shape[0])
rep_y = np.append(y_n, y_f)
tsne_plot(rep_x, rep_y, "latent_representation.png")

# 9. Classify using Logistic Regression
train_x, val_x, train_y, val_y = train_test_split(rep_x, rep_y, test_size=0.25)
clf = LogisticRegression().fit(train_x, train_y)
pred_y = clf.predict(val_x)

print("\nConfusion Matrix: ")
print(confusion_matrix(val_y, pred_y))
print("\nAccuracy Score: ", accuracy_score(val_y, pred_y))

# 10. Classify using SVM
train_x, val_x, train_y, val_y = train_test_split(rep_x, rep_y, test_size=0.25)
svclassifier = SVC(kernel="linear")
svclassifier.fit(train_x, train_y)
pred_y = svclassifier.predict(val_x)

print("\nConfusion Matrix: ")
print(confusion_matrix(val_y, pred_y))
print("\nAccuracy Score: ", accuracy_score(val_y, pred_y))