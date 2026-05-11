# Project Documentation: Image Classification with NeuroVision

## 🔗 Code Links
- [Training Script](file:///c:/Users/madhusudan/Desktop/ml%20project%202/scripts/train.py)
- [Evaluation Script](file:///c:/Users/madhusudan/Desktop/ml%20project%202/scripts/evaluate.py)
- [Web Backend](file:///c:/Users/madhusudan/Desktop/ml%20project%202/app/main.py)
- [Frontend HTML](file:///c:/Users/madhusudan/Desktop/ml%20project%202/app/static/index.html)

## 🧠 Methodology
This project implements **Transfer Learning** using the **ResNet18** architecture. ResNet18 is a powerful convolutional neural network that has been pre-trained on the ImageNet dataset. By repurposing its feature extraction layers and training only the final classification head on CIFAR-10, we achieve high accuracy with significantly less computational time and data.

### Data Augmentation
To make the model more resilient to variations in input, we used:
- **Random Cropping**: Helps the model learn to recognize objects even when they are partially shifted.
- **Horizontal Flipping**: Doubles the effective size of the dataset by providing mirrored versions of images.
- **Normalization**: Ensures that input pixel values have a similar distribution, speeding up convergence.

## 📊 Performance Analysis
Once training is complete, the following metrics are generated:
1. **Loss Curves**: Show the decrease in error over time.
2. **Accuracy Curves**: Show the improvement in prediction correctness.
3. **Confusion Matrix**: Highlights which classes the model confuses most (e.g., Cat vs Dog).
4. **Classification Report**: Provides Precision, Recall, and F1-Score for each of the 10 classes.

## 🌐 Web Application Features
The web application is designed to be a "Premium" experience:
- **Glassmorphism UI**: Uses blurred backgrounds and semi-transparent layers for a modern look.
- **Real-time Inference**: Images are processed instantly upon upload.
- **Confidence Visualization**: Shows the top 5 predicted classes with percentage bars.

## 📸 Screenshots
*(Note: These will be available in the `reports/` folder after execution)*
- **Training Dashboard**: Visual representation of the model's learning process.
- **Prediction Interface**: Showing the model correctly identifying an uploaded image.

---
**How to Generate PDF**: 
Open this file in a Markdown viewer (like VS Code) and use the "Export to PDF" feature, or copy the content into a Word document and save as PDF.
