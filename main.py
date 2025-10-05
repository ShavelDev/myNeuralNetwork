import numpy as np
from typing import List
import math


class Neuron:

    sum: float

    error: float
    
    gradients: List[float]

    def getTransferFunction(x):
        return float(math.tanh(x))
    
    def getTransferFunctionDerivative(x):
        return 1 - math.tanh(x)**2

    # def calculateSum(prevLaye, weights):
    #     for 

    # def calculateErrors():

    # def __init__(self):
        


class NeuralNetwork:
    #2d array with variable 2nd dim
    neurons = []


    weights = []
    
    def __init__(self, topology):

        self.neurons = [[Neuron() for _ in range(l)] for l in topology]


        for i in range(0,len(topology)-1):
            for j in range(0,topology[i]):
                self.weights.append(np.random.rand(topology[i+1]) * 2 - 1)


nn = NeuralNetwork([2,5,10])
flat_weights = np.concatenate([w.flatten() for w in nn.weights])
print(len(flat_weights))