import torch
from torchvision import models, transforms
from PIL import Image
import sys
import torch.nn.functional as F
import os

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 2
CLASS_NAMES = ['class1', 'class2']  # Edit to match dataset folder names
CONFIDENCE_THRESHOLD = 0.8  # If max probability < 0.8, consider out-of-distribution

# Verify CLASS_NAMES matches dataset
def verify_class_names():
    try:
        from torchvision import datasets
        dataset = datasets.ImageFolder('dataset/val')
        if dataset.classes != CLASS_NAMES:
            print(f"Warning: CLASS_NAMES {CLASS_NAMES} does not match dataset classes {dataset.classes}")
            print("Update CLASS_NAMES in predict.py to match dataset folder names.")
    except Exception as e:
        print(f"Error accessing dataset: {e}")

# Load the trained model
def load_model():
    try:
        model = models.resnet50(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)
        if not os.path.exists('resnet50.pth'):
            raise FileNotFoundError("resnet50.pth not found. Run train.py first.")
        model.load_state_dict(torch.load('resnet50.pth', map_location=DEVICE))
        model = model.to(DEVICE)
        model.eval()
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_image(image_path):
    """Predict the class of a single image with out-of-distribution detection."""
    try:
        # Verify image
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image {image_path} not found.")
        image = Image.open(image_path).convert('RGB')
        image = transform(image).unsqueeze(0).to(DEVICE)
        
        # Run inference
        with torch.no_grad():
            outputs = model(image)
            probabilities = F.softmax(outputs, dim=1)  # Convert logits to probabilities
            max_prob, predicted = torch.max(probabilities, 1)
            predicted_class = CLASS_NAMES[predicted.item()]
            confidence = max_prob.item()
        
        # Print raw probabilities for debugging
        prob_list = probabilities[0].cpu().numpy().tolist()
        print(f"Raw probabilities: {', '.join([f'{CLASS_NAMES[i]}: {prob_list[i]:.4f}' for i in range(NUM_CLASSES)])}")
        
        # Check for out-of-distribution
        if confidence < CONFIDENCE_THRESHOLD:
            return (f"Image may not belong to any trained class (confidence: {confidence:.4f}). "
                    f"Predicted: {predicted_class} (but low confidence).")
        else:
            return f"Predicted class: {predicted_class} (confidence: {confidence:.4f})"
    
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

# Example test case
if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python predict.py <path_to_image>")
        print("Example: python predict.py test.jpg")
        sys.exit(1)
    
    # Verify class names
    verify_class_names()
    
    # Load model
    model = load_model()
    if model is None:
        print("Failed to load model. Exiting.")
        sys.exit(1)
    
    # Run prediction
    image_path = sys.argv[1]
    result = predict_image(image_path)
    if result:
        print(result)