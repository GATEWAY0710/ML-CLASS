import tensorflow as tf
from tensorflow import keras

class TensorFlowCNN(keras.Model):
    """
    Hey there! Welcome to the TensorFlow Convolutional Neural Network (CNN) Model!

    Same story as the PyTorch CNN: MLPs flatten images into a long line and forget
    which pixels are neighbors. A CNN slides a small window (a 3x3 "magnifying
    glass") over the image looking for patterns, then shrinks the picture, and
    finally feeds the extracted patterns into the MLP part that makes the decision.

    ONE BIG DIFFERENCE from PyTorch: TensorFlow thinks about images as
    (height, width, channels) - the color/feature channels go LAST!
    PyTorch wants (channels, height, width) - channels FIRST.

    Another difference: we never write the flattened-size math by hand.
    TensorFlow builds layer weights LAZILY - on the first call, it measures
    the flattened line itself and creates the Dense weights automatically.
    """
    def __init__(self, num_classes):
        super().__init__()
        # Conv2D: 32 "pattern detectives" sliding a 3x3 window.
        # padding='same' keeps the image the same size.
        # activation='relu' is BAKED IN (remember, TF fuses layer + activation).
        self.conv1 = keras.layers.Conv2D(32, kernel_size=3, padding='same', activation='relu')

        # MaxPool2D: shrink the grid by half (keep strongest signal per 2x2 block).
        self.pool = keras.layers.MaxPool2D(pool_size=2)

        # Conv2D: 64 detectives, looking for patterns MADE OF patterns.
        self.conv2 = keras.layers.Conv2D(64, kernel_size=3, padding='same', activation='relu')

        # Flatten: unwrap the cube of feature maps into one long line.
        self.flatten = keras.layers.Flatten()

        # No math needed here! The Dense input size is discovered automatically
        # the first time data flows through (lazy weight creation).
        # 128 thinking cells...
        self.fc1 = keras.layers.Dense(128, activation='relu')
        # ...and the output layer: one score (logit) per class (A, B, C, ...).
        self.fc2 = keras.layers.Dense(num_classes)

    def call(self, x):
        """
        The Forward Pass (called 'call' in TensorFlow): Moving information forward.

        Parameters:
            x (tf.Tensor): The input image(s), shape (batch, height, width, channels).
                           NOTE: TensorFlow wants CHANNELS LAST!

        Returns:
            tf.Tensor: The output scores (logits) for each letter.
        """
        # Step 1: Slide pattern detectors (conv + relu fused together)
        out = self.conv1(x)
        # Step 2: Shrink the grid by half
        out = self.pool(out)
        # Step 3: Slide deeper pattern detectors
        out = self.conv2(out)
        # Step 4: Shrink again
        out = self.pool(out)
        # Step 5: Unwrap into one long line
        out = self.flatten(out)
        # Step 6: Thinking cells
        out = self.fc1(out)
        # Step 7: Final scores (logits) for each letter
        out = self.fc2(out)
        return out
