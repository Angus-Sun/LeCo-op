import torch.nn as nn
class ActionEncoder(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.fc = nn.Linear(6, latent_dim)
    
    def forward(self, x):
        return self.fc(x)