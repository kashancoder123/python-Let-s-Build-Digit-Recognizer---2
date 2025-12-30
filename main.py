# 1. Import Libraries
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt


# 2. Import Dataset
# Load dataset and split into train and test
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Check dataset shapes
print("Train Dataset (x):", x_train.shape)
print("Train Dataset (y):", y_train.shape)
print("Test Dataset (x):", x_test.shape)
print("Test Dataset (y):", y_test.shape)


# Dataset information:
# - 60,000 training images
# - 28x28 grayscale images
# - Digits from 0 to 9

# Show first 9 images
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_train[i], cmap='gray')
    plt.axis('off')
plt.show()


# 3. Preprocessing
# CNN needs 4D input: (samples, height, width, channels)
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
input_shape = (28, 28, 1)

# One-hot encoding labels
num_classes = 10
y_train = to_categorical(y_train, num_classes)
y_test = to_categorical(y_test, num_classes)

# Convert to float and normalize
x_train = x_train.astype('float32') / 255
x_test = x_test.astype('float32') / 255

print(x_train.shape[0], "train samples")
print(x_test.shape[0], "test samples")


# 4. Model Building
batch_size = 128
epochs = 10

model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(num_classes, activation='softmax'))


# 5. Model Compilation
# SGD optimizer with learning rate
opt = SGD(learning_rate=0.01)

model.compile(
    loss='categorical_crossentropy',
    optimizer=opt,
    metrics=['accuracy']
)

# 6. Model Training
model.fit(
    x_train,
    y_train,
    batch_size=batch_size,
    epochs=epochs,
    validation_data=(x_test, y_test),
    verbose=1
)
