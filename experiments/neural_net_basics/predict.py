# Test the trained neural network with your own input
# First train: python train_digits.py
# Then run:    python predict.py

import torch
from sklearn.datasets import load_digits
from neural_net import NeuralNetwork

MODEL_PATH = "model.pt"


def load_model():
    model = NeuralNetwork()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()
    return model


def predict(model, pixels):
    """
    pixels = list of 64 numbers (0-16), same as sklearn digits.
    Returns predicted digit (0-9) and confidence.
    """
    x = torch.tensor(pixels, dtype=torch.float32).reshape(1, 64) / 16.0
    with torch.no_grad():
        scores = model(x)
        probs = torch.softmax(scores, dim=1)[0]
        digit = probs.argmax().item()
        confidence = probs[digit].item()
    return digit, confidence


def show_digit(pixels):
    """Print 8x8 grid (for quick visual check)."""
    for row in range(8):
        line = ""
        for col in range(8):
            val = int(pixels[row * 8 + col])
            line += "#" if val > 8 else "."
        print(line)


if __name__ == "__main__":
    model = load_model()
    digits = load_digits()

    print("=" * 50)
    print("Option 1: Test a sample from the dataset")
    print("=" * 50)
    idx = 0  # change this number (0 to 1796) to try different samples
    sample = digits.data[idx]
    true_label = digits.target[idx]
    pred, conf = predict(model, sample.tolist())

    print(f"\nSample index: {idx}")
    print(f"True digit:   {true_label}")
    print(f"Predicted:    {pred} ({conf:.1%} confidence)\n")
    show_digit(sample)

    print("\n" + "=" * 50)
    print("Option 2: Test YOUR own 64 pixel values")
    print("=" * 50)
    print("Each digit is 8x8 pixels, values 0-16 (0=white, 16=black).")
    print("Flatten row by row into 64 numbers.\n")

    # Example: a simple "7" pattern (you can replace this list)
    my_input = [
        0, 0, 16, 16, 16, 16, 16, 0,
        0, 0, 0, 0, 0, 16, 16, 0,
        0, 0, 0, 0, 16, 16, 0, 0,
        0, 0, 0, 16, 16, 0, 0, 0,
        0, 0, 16, 16, 0, 0, 0, 0,
        0, 0, 16, 16, 0, 0, 0, 0,
        0, 0, 16, 16, 0, 0, 0, 0,
        0, 0, 16, 16, 0, 0, 0, 0,
    ]

    pred2, conf2 = predict(model, my_input)
    print("Your input looks like:")
    show_digit(my_input)
    print(f"\nPredicted digit: {pred2} ({conf2:.1%} confidence)")
