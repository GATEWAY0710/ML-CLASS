import torch
import torch.nn as nn

class PyTorchMLP(nn.Module):
    """
    Hey there! Welcome to the PyTorch Multi-Layer Perceptron (MLP) Model!
    
    Imagine our neural network is like a team of kids standing in rows (layers) passing messages:
    1. Input Layer: These kids look at the features of our data (like physical wine traits).
    2. Hidden Layer: These kids do the "thinking" by processing the signals and passing them on.
    3. Output Layer: The final kid makes the decision (e.g. which type of wine this is).
    
    In PyTorch, we build this using 'nn.Module', which is like a blueprints folder.
    """
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        # We define the connections (the pathways) between the layers:
        # Linear layer 1 connects Input to Hidden. Think of it as a set of wires.
        # It has "weights" (knobs) that multiply the inputs to make them louder or quieter.
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        
        # Activation function (ReLU) acts like an "excitement switch". 
        # If the thinking cells get a negative signal, they ignore it (output 0). 
        # If they get a positive signal, they pass it on exactly as it is!
        self.relu = nn.ReLU()
        
        # Linear layer 2 connects Hidden to Output.
        # It takes the thinking cells' outputs and translates them into the final decision.
        self.layer2 = nn.Linear(hidden_dim, output_dim)
        
        
    def forward(self, x):
        """
        The Forward Pass: Moving information forward.
        
        Information goes from the inputs, through the wires and switches, to the outputs.
        
        Parameters:
            x (torch.Tensor): The input features (the data points).
            
        Returns:
            torch.Tensor: The output scores (predictions) for each category.
        """
        # Step 1: Send input through the first set of wires
        out = self.layer1(x)
        # Step 2: Flip the excitement switches (ReLU)
        out = self.relu(out)
        # Step 3: Send the signal to the final decision maker
        out = self.layer2(out)
        return out
