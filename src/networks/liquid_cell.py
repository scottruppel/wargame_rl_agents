"""
Liquid Time-Constant Cell Implementation

This module implements Liquid Time-Constant (LTC) cells for temporal modeling
in the regime detection component of the Trident Hierarchical Agent.

Author: Trident Island RL Team
Version: 1.0
Status: Competition Ready
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple

class LiquidTimeConstantCell(nn.Module):
    """
    Liquid Time-Constant (LTC) cell for temporal modeling.
    
    This cell implements a simplified version of LTC cells that can
    learn temporal patterns in the regime detection task.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, num_units: int = 1):
        """
        Initialize LTC cell.
        
        Args:
            input_dim: Input dimension
            hidden_dim: Hidden state dimension
            num_units: Number of LTC units
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_units = num_units
        
        # Input transformation
        self.input_transform = nn.Linear(input_dim, hidden_dim)
        
        # Hidden state transformation
        self.hidden_transform = nn.Linear(hidden_dim, hidden_dim)
        
        # Time constant parameters (learnable)
        self.time_constants = nn.Parameter(torch.randn(num_units, hidden_dim) * 0.1)
        
        # Output transformation
        self.output_transform = nn.Linear(hidden_dim, hidden_dim)
        
        # Activation function
        self.activation = nn.Tanh()
        
        # Initialize parameters
        self._init_parameters()
    
    def _init_parameters(self):
        """Initialize cell parameters."""
        # Initialize time constants to reasonable values
        with torch.no_grad():
            self.time_constants.data = torch.randn(self.num_units, self.hidden_dim) * 0.1 + 1.0
    
    def forward(self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through LTC cell.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            hidden: Previous hidden state of shape (batch_size, hidden_dim)
        
        Returns:
            output: Output tensor of shape (batch_size, hidden_dim)
            new_hidden: New hidden state of shape (batch_size, hidden_dim)
        """
        batch_size = x.size(0)
        
        # Initialize hidden state if not provided
        if hidden is None:
            hidden = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        
        # Transform input
        input_transformed = self.input_transform(x)
        
        # Transform hidden state
        hidden_transformed = self.hidden_transform(hidden)
        
        # Combine input and hidden
        combined = input_transformed + hidden_transformed
        
        # Apply time constant dynamics
        # Simplified LTC dynamics: dh/dt = -h/tau + f(x, h)
        tau = torch.exp(self.time_constants)  # Ensure positive time constants
        
        # Compute derivative
        derivative = -hidden / tau + self.activation(combined)
        
        # Update hidden state (Euler integration)
        dt = 0.1  # Time step
        new_hidden = hidden + dt * derivative
        
        # Transform output
        output = self.output_transform(new_hidden)
        
        return output, new_hidden
    
    def reset_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Reset hidden state to zeros.
        
        Args:
            batch_size: Batch size
            device: Device to create tensor on
        
        Returns:
            Zero hidden state tensor
        """
        return torch.zeros(batch_size, self.hidden_dim, device=device)
    
    def get_time_constants(self) -> torch.Tensor:
        """Get current time constants."""
        return torch.exp(self.time_constants)
    
    def set_time_constants(self, tau: torch.Tensor):
        """Set time constants."""
        with torch.no_grad():
            self.time_constants.data = torch.log(tau)


class SimplifiedLTC(nn.Module):
    """
    Simplified LTC cell for when full LTC is not needed.
    
    This is a simpler version that still provides temporal modeling
    but with reduced computational complexity.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int):
        """
        Initialize simplified LTC cell.
        
        Args:
            input_dim: Input dimension
            hidden_dim: Hidden state dimension
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Input transformation
        self.input_transform = nn.Linear(input_dim, hidden_dim)
        
        # Hidden state transformation
        self.hidden_transform = nn.Linear(hidden_dim, hidden_dim)
        
        # Time constant (single learnable parameter)
        self.time_constant = nn.Parameter(torch.tensor(1.0))
        
        # Output transformation
        self.output_transform = nn.Linear(hidden_dim, hidden_dim)
        
        # Activation function
        self.activation = nn.Tanh()
    
    def forward(self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through simplified LTC cell.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            hidden: Previous hidden state of shape (batch_size, hidden_dim)
        
        Returns:
            output: Output tensor of shape (batch_size, hidden_dim)
            new_hidden: New hidden state of shape (batch_size, hidden_dim)
        """
        batch_size = x.size(0)
        
        # Initialize hidden state if not provided
        if hidden is None:
            hidden = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        
        # Transform input
        input_transformed = self.input_transform(x)
        
        # Transform hidden state
        hidden_transformed = self.hidden_transform(hidden)
        
        # Combine input and hidden
        combined = input_transformed + hidden_transformed
        
        # Apply time constant dynamics
        tau = torch.exp(self.time_constant)  # Ensure positive time constant
        
        # Compute derivative
        derivative = -hidden / tau + self.activation(combined)
        
        # Update hidden state (Euler integration)
        dt = 0.1  # Time step
        new_hidden = hidden + dt * derivative
        
        # Transform output
        output = self.output_transform(new_hidden)
        
        return output, new_hidden
    
    def reset_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Reset hidden state to zeros."""
        return torch.zeros(batch_size, self.hidden_dim, device=device)


# Alias for backward compatibility
LiquidTimeConstantCell = SimplifiedLTC


