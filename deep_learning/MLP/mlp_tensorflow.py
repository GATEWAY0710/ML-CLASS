import tensorflow as tf
from tensorflow import keras

class TensorFlowMLP(keras.Model):
    """
    Hey there! Welcome to the TensorFlow Multi-Layer Perceptron (MLP) Model!
    
    Like in PyTorch, we can build a neural network in TensorFlow by subclassing the 'Model' class.
    This creates a blueprint that defines how our brain cells (neurons) connect.
    """
    def __init__(self, hidden_dim, output_dim):
        super().__init__()
        # We define the layers of our network:
        # - Dense: A fully connected layer of wires.
        # - activation='relu': The "excitement switch". If the sum is negative, ignore it.
        #                      If it's positive, pass it on.
        self.layer1 = keras.layers.Dense(hidden_dim, activation='relu')
        
        # Output Layer: Converts the thinking cells' values into scores for each class.
        self.layer2 = keras.layers.Dense(output_dim)

    def call(self, x):
        """
        The Forward Pass (called 'call' in TensorFlow): Moving information forward.
        
        Information goes from inputs, through layer1, flips the switches, and goes to layer2.
        
        Parameters:
            x (tf.Tensor): The input features (the data points).
            
        Returns:
            tf.Tensor: The output scores (predictions) for each category.
        """
        out = self.layer1(x)
        out = self.layer2(out)
        return out
