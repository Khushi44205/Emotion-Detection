import os
import cv2
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.utils import to_categorical

from sklearn.preprocessing import LabelEncoder

#dataset

TRAIN_DIR = "Emotion Detection/train"
TEST_DIR = "Emotion Detection/test"


# Load Dataset


def load_dataset(folder):

    images = []
    labels = []

    for label in os.listdir(folder):

        label_path = os.path.join(folder, label)

        if os.path.isdir(label_path):

            print("Reading :", label)

            for file in os.listdir(label_path):

                img_path = os.path.join(label_path, file)

                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue

                img = cv2.resize(img, (48,48))

                images.append(img)

                labels.append(label)

    return np.array(images), np.array(labels)


print("Loading Training Data...")

X_train, y_train = load_dataset(TRAIN_DIR)

print("Loading Testing Data...")

X_test, y_test = load_dataset(TEST_DIR)


# Normalize


X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

X_train = X_train.reshape(-1,48,48,1)
X_test = X_test.reshape(-1,48,48,1)


# Encode Labels


encoder = LabelEncoder()

y_train = encoder.fit_transform(y_train)
y_test = encoder.transform(y_test)

num_classes = len(np.unique(y_train))

y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)


# CNN Model


model = Sequential()

model.add(Conv2D(32,(3,3),
                 activation='relu',
                 input_shape=(48,48,1)))

model.add(MaxPooling2D((2,2)))

model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(128,(3,3),activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(256,activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(128,activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(num_classes,activation='softmax'))


# Compile


model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


# Train


history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test,y_test),
    epochs=20,
    batch_size=64
)

# Evaluate


loss, accuracy = model.evaluate(X_test,y_test)

print("\n")
print("="*50)
print("Test Accuracy :", round(accuracy*100,2),"%")
print("Test Loss :", round(loss,4))
print("="*50)


# Save Model


model.save("Human_expression_cnn.keras")

print("\nModel Saved Successfully.")