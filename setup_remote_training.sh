#!/bin/bash
# Setup script for Remote W4A Training System

echo "Setting up Remote W4A Training System..."
echo "========================================"

# Check if we're in the right directory
if [ ! -f "train_remote_w4a.py" ]; then
    echo "Error: Please run this script from the wargame directory"
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv39/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install pyyaml torch torchvision requests psutil gymnasium tensorboard tqdm

# Test the system
echo "Testing system components..."
python test_system.py

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Setup completed successfully!"
    echo ""
    echo "To start training:"
    echo "1. Start your W4A server on http://172.30.231.157:8000"
    echo "2. Run: python train_remote_w4a.py --episodes 100 --learning-rate 3e-4"
    echo ""
    echo "For more options: python train_remote_w4a.py --help"
    echo ""
    echo "Example usage: python example_usage.py"
else
    echo "❌ Setup failed. Please check the errors above."
    exit 1
fi


