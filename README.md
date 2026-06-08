# 🐾 Cat vs Dog Classifier

A deep learning-based image classification web application that accurately identifies whether an uploaded image contains a cat or a dog.

## 📋 Features

- **AI-Powered Classification**: Uses a trained TensorFlow/Keras neural network for accurate predictions
- **Interactive Web Interface**: Built with Streamlit for easy and intuitive user experience
- **Real-time Predictions**: Instant image analysis with confidence scores
- **Image Support**: Accepts JPG, JPEG, and PNG image formats
- **Mobile-Friendly**: Responsive design works on desktop and mobile devices

## 🛠️ Tech Stack

- **Python 3.x**
- **TensorFlow/Keras**: Deep learning framework
- **Streamlit**: Web application framework
- **NumPy**: Numerical computations
- **Pillow**: Image processing

## 📁 Project Structure

```
Catdog/
├── app.py                  # Streamlit web application
├── 1.ipynb                 # Model training notebook
├── model_catdog.h5         # Pre-trained model weights
├── tempCodeRunnerFile.py   # Temporary file
└── README.md               # This file
```

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Catdog
   ```

2. **Create and activate a virtual environment** (optional but recommended)
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install tensorflow streamlit pillow numpy
   ```

## 💻 Usage

### Running the Web Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### How to Use

1. Open the Streamlit application
2. Click on "Upload an image" button
3. Select a JPG, JPEG, or PNG image containing a cat or a dog
4. The model will analyze the image and display:
   - The uploaded image
   - Predicted animal type (Cat or Dog)
   - Confidence percentage of the prediction

## 📊 Model Details

### Architecture
- **Input**: 128x128 RGB images
- **Layers**: 
  - Convolutional layers with ReLU activation
  - MaxPooling layers for dimensionality reduction
  - BatchNormalization for training stability
  - Dropout layers to prevent overfitting
  - Fully connected layers for classification

### Training Configuration
- **Image Size**: 128x128 pixels
- **Batch Size**: 15
- **Data Augmentation**: Rotation, shear, zoom, and flip transformations
- **Callbacks**: Early stopping and learning rate reduction

### Dataset
- **Training**: Custom cat vs dog dataset
- **Validation**: Separate validation set
- **Test**: Dedicated test set

## 📈 Performance

The model achieves high accuracy on both training and validation sets with robust confidence scores for predictions.

## 🔧 Model Training

To retrain or modify the model:

1. Open `1.ipynb` in Jupyter Notebook
2. Update the dataset paths in the "Paths" cell
3. Adjust hyperparameters as needed
4. Run all cells to train the model
5. The trained model will be saved as `model_catdog.h5`

## 📝 Requirements

```
tensorflow>=2.10.0
streamlit>=1.0.0
pillow>=9.0.0
numpy>=1.21.0
```

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements.

## 📄 License

This project is open source and available under the MIT License.

## ⚠️ Disclaimer

This model is trained on specific datasets and may not perform perfectly on all images. For production use, ensure adequate testing with diverse image samples.

## 🐛 Troubleshooting

### Issue: Model file not found
- Ensure `model_catdog.h5` is in the same directory as `app.py`

### Issue: Library installation fails
- Try upgrading pip: `pip install --upgrade pip`
- Install packages individually if batch installation fails

### Issue: Port already in use
- Run Streamlit on a different port: `streamlit run app.py --server.port 8502`

## 📧 Contact & Support

For issues or suggestions, please create an issue in the repository.

---

**Last Updated**: March 2, 2026
