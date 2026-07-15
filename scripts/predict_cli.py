#!/usr/bin/env python3
"""
Quick CLI to test the trained model on a single image, without running the web app.

Usage:
    python scripts/predict_cli.py path/to/dog_photo.jpg
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))

from inference import predict_emotion  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/predict_cli.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        sys.exit(1)

    result = predict_emotion(image_path)

    print(f"\nImage: {image_path}")
    print(f"Predicted emotion: {result['predicted_emotion']} {result['emoji']}")
    print(f"Confidence: {result['confidence'] * 100:.1f}%\n")
    print("Full breakdown:")
    for emotion, prob in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
        bar = "#" * int(prob * 40)
        print(f"  {emotion:10s} {prob * 100:5.1f}%  {bar}")


if __name__ == "__main__":
    main()
