# 🔐 Steganography Tool

A complete Python-based steganography tool for hiding, extracting, and detecting secret messages in images using LSB (Least Significant Bit) encoding and machine learning.

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## 🌟 Features

- **🔒 Encode**: Hide secret text messages in images using LSB steganography
- **🔓 Decode**: Extract hidden messages from steganographic images
- **🤖 Detect**: AI-powered detection of steganographic images using Random Forest
- **📖 Learn**: Interactive educational content explaining how steganography works

## 📋 Requirements

- Python 3.8 or higher
- pip package manager

## 🚀 Installation

### Step 1: Clone or Download

Navigate to the project directory:

```bash
cd steganography_tool
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install Pillow numpy scikit-learn joblib streamlit plotly matplotlib pandas opencv-python
```

### Step 3: Generate Dataset

Before using the ML detector, generate the training dataset:

```bash
python generate_dataset.py
```

This creates 200+ synthetic image pairs (clean and stego versions) in the `dataset/` folder.

### Step 4: Train the Detector

Train the machine learning model:

```bash
python train_detector.py
```

This will:

- Extract statistical features from all images
- Train a Random Forest classifier
- Save the model as `detector_model.pkl`
- Generate a feature importance chart

### Step 5: Run the Web Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 📖 Usage Guide

### Encoding a Message

1. Open the **Encode** tab
2. Upload an image (PNG or JPG)
3. Enter your secret message in the text area
4. Click "Encode Message"
5. Download the steganographic image

**Command Line Alternative:**

```bash
python lsb_encoder.py input.png "Secret message" output.png
```

### Decoding a Message

1. Open the **Decode** tab
2. Upload a steganographic image
3. Click "Extract Hidden Message"
4. View the extracted message

**Command Line Alternative:**

```bash
python lsb_decoder.py stego_image.png
```

### Detecting Steganography

1. Open the **Detect (ML)** tab
2. Upload any image to analyze
3. Click "Analyze Image"
4. View the prediction and confidence score

**Note:** You must run `train_detector.py` first to use this feature.

## 📁 Project Structure

```
steganography_tool/
├── lsb_encoder.py          # LSB encoding functionality
├── lsb_decoder.py          # LSB decoding functionality
├── generate_dataset.py     # Dataset generation script
├── train_detector.py       # ML model training
├── app.py                  # Streamlit web application
├── detector_model.pkl      # Trained model (generated)
├── feature_importance.png  # Feature importance chart (generated)
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── dataset/
    ├── clean/              # Original images (generated)
    ├── stego/              # Steganographic images (generated)
    └── labels.csv          # Image labels (generated)
```

## 🔬 How It Works

### LSB Steganography

The Least Significant Bit (LSB) technique works by:

1. Converting the secret message to binary
2. Replacing the LSB of each RGB channel with message bits
3. The visual change is imperceptible to human eyes

**Example:**

- Original pixel: R=154 (1001101**0**), G=203 (1100101**1**), B=89 (0101100**1**)
- To hide bits "110": R=155 (1001101**1**), G=203 (1100101**1**), B=88 (0101100**0**)

### ML Detection

The detector extracts 14 statistical features:

| Feature Type       | Description                                         |
| ------------------ | --------------------------------------------------- |
| LSB Statistics     | Mean and variance of LSB plane for R, G, B channels |
| Chi-Square         | Deviation from expected 50/50 LSB distribution      |
| Pixel Differences  | Horizontal and vertical difference statistics       |
| Laplacian Variance | Noise level estimate                                |

These features are fed into a Random Forest classifier trained to distinguish clean from stego images.

## 📊 Model Performance

After training, the model achieves:

- **Accuracy**: ~85-95% on synthetic images
- **Precision**: High true positive rate
- **Recall**: Good detection coverage
- **F1-Score**: Balanced metric

_Note: Performance varies based on image types and embedding density._

## 🖼️ Screenshots

### Encode Tab

_Upload an image and hide a secret message_

### Decode Tab

_Extract hidden messages from steganographic images_

### Detect Tab

_AI-powered steganography detection with confidence scores_

### How It Works Tab

_Educational content with visual diagrams_

## ⚠️ Limitations

- **LSB is detectable**: Statistical analysis can reveal hidden messages
- **Fragile to compression**: JPEG and other lossy formats destroy LSB data
- **PNG only for output**: Always save encoded images as PNG
- **Message length**: Limited by image dimensions (width × height × 3 bits)

## 🔒 Security Recommendations

For better security:

1. **Encrypt first**: Use AES or RSA encryption before embedding
2. **Use less capacity**: Don't fill all available bits
3. **Choose complex images**: Busy images hide changes better
4. **Consider advanced methods**: DCT-based or adaptive steganography

## 🛠️ Troubleshooting

### "No module named..."

Ensure all dependencies are installed:

```bash
pip install -r requirements.txt
```

### "Dataset not found"

Run the dataset generator:

```bash
python generate_dataset.py
```

### "Model not found"

Train the detector:

```bash
python train_detector.py
```

### Streamlit won't start

Check if port 8501 is available:

```bash
streamlit run app.py --server.port 8502
```

## 📝 License

This project is provided for educational purposes. Use responsibly and in compliance with applicable laws.

## 🙏 Acknowledgments

- LSB steganography technique - classic information hiding method
- Random Forest - Breiman, L. (2001)
- Streamlit framework for the web interface
- OpenCV for image processing utilities

## 📧 Support

For issues or questions, please check the documentation or review the code comments.

---

**Built with ❤️ using Python, Streamlit, and Machine Learning**
