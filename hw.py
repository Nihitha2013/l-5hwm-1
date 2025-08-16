from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics
import matplotlib.pyplot as plt

mnist=fetch_openml('mnist_784', version=1)

X=mnist['data']/255.0
Y=mnist['target'].astype(int)

X_train, X_test, Y_train, Y_test=train_test_split(X,Y,test_size=0.2, random_state=42)

model=LogisticRegression(max_iter=10000)
model.fit(X_train, Y_train)

y_pred=model.predict(X_test)
accuracy=metrics.accuracy_score(Y_test, y_pred)
print(f"Test accuracy:{accuracy}")

for i in range(5):
    plt.imshow(X_test.iloc[i].values.reshape(28,28), cmap=plt.cm.binary)
    plt.title(f"Predicted label: {y_pred[i]}, Actual label: {Y_test.iloc[i]}")
    plt.show()

import tensorflow as tf
from tensorflow import layers,models
import matplotlib.pyplot as plt
from tensorflow import ImageDataGenerator


mnist=fetch_openml('mnist_784', version=1)

X=mnist['data']/255.0
Y=mnist['target'].astype(int)

(X_train, Y_train) ,( X_test,Y_test)=tf.keras.datasets.mnist.load_data()

X_train=X_train.reshape(-1,28*28)
X_test=X_test.reshape(-1,28*28)

datagen=ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)

datagen.fit(X_train)

model=models.Sequential([
    layers.Flatten(input_shape=(28,28)),
    layers.Dense(128, activation=tf.keras.layers.LeakyReLU(alpha=0.1)),
    layers.Dense(64, activation=tf.keras.layers.LeakyReLU(alpha=0.1)),
    layers.Dense(10, activation='softmax')  
])

model.compile(optimizer='rmsprop',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(datagen.flow(X_train, Y_train, batch_size=32), epochs=10)

test_loss, test_acc=model.evaluate(X_test, Y_test)
print(f"Test accuracy: {test_acc}")

predictions=model.predict(X_test)

plt.imshow(X_test[0],cmap=plt.cm.binary)
plt.title(f"Predicted label: {predictions[0].argmax()}")
plt.show()
