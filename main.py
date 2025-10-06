import numpy as np
from typing import List
import math


class Neuron:



    def __init__(self, myIndex: int, prevDimention: int):
        self.myIndex = myIndex
        
        #in grad_jk j is the index and k is the self.myIndex
        self.gradients_prev = np.zeros(prevDimention)

        self.output = 0
        self.error = 0

    def getTransferFunction(self, x):
        return float(math.tanh(x))
    
    def getTransferFunctionDerivative(self, x):
        return 1 - math.tanh(x)**2

    # #2d weights, 1d prev layer
    def calculateSum(self, prevLayer, weights):
        self.output = 0
        for i in range(0, len(weights)):

            prevNeuron = prevLayer[i]
            self.output += weights[i][self.myIndex] * self.getTransferFunction(prevNeuron.output)

    # def calculateSum(self, prevLayer, weights):
    #     # reset before each forward pass
    #     prev_outputs = np.array([n.getTransferFunction(n.output) for n in prevLayer])
    #     self.output = np.dot(prev_outputs, [w[self.myIndex] for w in weights])

    # def calculateErrors(self, nextLayer, weights):
    #     errorSum: float = 0
    #     for i, n in enumerate(nextLayer):
    #         errorSum += n.error * weights[self.myIndex][i]
    #     self.error = self.getTransferFunctionDerivative(self.output) * errorSum

    # def calculateGradients(self, prevLayer):
    #     for i, n in enumerate(prevLayer):
    #         self.gradients_prev[i] =  self.error * self.getTransferFunction(n.output)

    def calculateErrors(self, nextLayer, weights):
        # gather errors from next layer
        next_errors = np.array([n.error for n in nextLayer])
        # weighted sum of next errors
        errorSum = np.dot(weights[self.myIndex], next_errors)
        self.error = self.getTransferFunctionDerivative(self.output) * errorSum

    def calculateGradients(self, prevLayer):
        prev_outputs = np.array([n.getTransferFunction(n.output) for n in prevLayer])
        self.gradients_prev = self.error * prev_outputs


    def calculateErrorsLastLayer(self, expectedVal):
        prediction = self.getTransferFunction(self.output)
        
        self.error = (prediction - expectedVal) * self.getTransferFunctionDerivative(self.output)

    def feedInput(self, input):
        self.output = input


    # def __init__(self):
        


class NeuralNetwork:
    #2d array with variable 2nd dim
    neurons = []


    weights = []
    
    def __init__(self, topology):
        self.neurons = [[Neuron(i, topology[j-1] if j >0 else 0) for i in range(l)] for j, l in enumerate(topology)]


        # for i in range(0,len(topology)-1):
        #     self.weights.append([])
        #     for j in range(0,topology[i]):
        #         self.weights[i].append(np.random.rand(topology[i+1]) * 2 - 1)
        # print("nn initialized")

        self.weights = []
        for i in range(0, len(topology)-1):
            self.weights.append([])
            # Better initialization: Xavier initialization
            limit = np.sqrt(6 / (topology[i] + topology[i+1]))
            for j in range(0, topology[i]):
                self.weights[i].append(np.random.uniform(-limit, limit, topology[i+1]))
        print("nn initialized")


    def forward(self, input):
        for i in range(0, len(self.neurons[0])):
            self.neurons[0][i].feedInput(input[i])

        for l in range(1, len(self.neurons)):
            # print(f"forward at layer {l}")
            for n in self.neurons[l]:
                n.calculateSum(self.neurons[l - 1], self.weights[l-1])

    def backPropagate(self, correctValues, lr):

        self.loss = 0
        
        
        lastLayerIndex = len(self.neurons) - 1
        for i, n in enumerate(self.neurons[lastLayerIndex]):
            n.calculateErrorsLastLayer(correctValues[i])
            n.calculateGradients(self.neurons[lastLayerIndex - 1])

            self.loss += (correctValues[i] - n.getTransferFunction(n.output))**2
        
        self.loss *= 0.5

        for l in range(lastLayerIndex-1, 0, -1):
            for n in self.neurons[l]:
                # 5, 3     l = 2 --> w = 2, l = 2 --> w = 0 so weights index == layer index
                n.calculateErrors(self.neurons[l + 1], self.weights[l ])
                n.calculateGradients(self.neurons[l - 1])


        #update weights
        for l in range(len(self.neurons) - 1, 0, -1):
            for i, n in enumerate(self.neurons[l]):
                for j, prevn in enumerate(self.neurons[l-1]):
                    self.weights[l - 1][j][i] -=   n.gradients_prev[j] * lr






# nn2 = NeuralNetwork([3,5,5,2])
# print(nn2.weights)
# for i, w in enumerate(nn2.weights):
#     print(f"Layer {i+1} weights:")
#     # Convert to NumPy array if it's not
#     w_array = np.array(w)
#     # Print nicely, handling 1D or 2D arrays
#     if w_array.ndim == 1:
#         print(w_array.reshape(-1,1))  # Display as column
#     else:
#         print(w_array)
#     print("\n")

# for i in range(300):
#     nn2.forward([1,0,-1])
#     nn2.backPropagate([1,5], 0.001)



# nn = NeuralNetwork([28*28,100,100, 64, 10])
# flat_weights = np.concatenate([w.flatten() for w in nn.weights])
# print(len(flat_weights))


import tensorflow as tf
from tensorflow.keras.utils import to_categorical

# ----------------------
# Load MNIST
# ----------------------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train, y_train = x_train[:1000], y_train[:1000]
x_test, y_test = x_test[:1000], y_test[:1000]

# normalize images 0-1
x_train = x_train.reshape(-1, 28*28) / 255.0
x_test = x_test.reshape(-1, 28*28) / 255.0

# one-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# ----------------------
# Build custom network
# ----------------------
topology = [784, 128, 64, 10]
nn = NeuralNetwork(topology)

# ----------------------
# Training loop
# ----------------------
epochs = 5
lr = 0.01
batch_size = 32

for epoch in range(epochs):
    print(f"Epoch {epoch+1}/{epochs}")
    for i in range(0, len(x_train), batch_size):
        batch_x = x_train[i:i+batch_size]
        batch_y = y_train[i:i+batch_size]

        for x, y in zip(batch_x, batch_y):
            nn.forward(x)
            nn.backPropagate(y, lr)

        # progress percentage
        percent = (i + batch_size) / len(x_train) * 100
        print(f" Training progress: {percent:.2f}%", end="\r")
    
    print(f"  Loss: {nn.loss}")

    


# ----------------------
# Evaluate on test set
# ----------------------
correct = 0
for i in range(len(x_test)):
    nn.forward(x_test[i])
    # prediction = argmax of last layer outputs (after tanh)
    outputs = [n.getTransferFunction(n.output) for n in nn.neurons[-1]]
    pred = np.argmax(outputs)
    true = np.argmax(y_test[i])
    if pred == true:
        correct += 1

acc = correct / len(x_test)
print("Test accuracy:", acc)
