"""
Steganography Tool - Streamlit Web Application

A complete web interface for LSB steganography encoding, decoding, and detection.

Features:
    - Tab 1: Encode secret messages into images
    - Tab 2: Decode hidden messages from steganographic images
    - Tab 3: ML-based steganography detection
    - Tab 4: Educational content explaining how it works

Usage:
    streamlit run app.py
"""

import os
import io
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import joblib
import cv2

import streamlit as st

# Import local modules
from lsb_encoder import encode_message, text_to_binary
from lsb_decoder import decode_message, DELIMITER


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Steganography Tool",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =============================================================================
# CUSTOM CSS FOR DARK THEME AND STYLING
# =============================================================================

def load_custom_css():
    """Load custom CSS styles for the application."""
    st.markdown("""
    <style>
    /* Main theme colors */
    :root {
        --bg-primary: #0e1117;
        --bg-secondary: #161b22;
        --bg-card: #1c2128;
        --text-primary: #f0f6fc;
        --text-secondary: #8b949e;
        --accent-blue: #58a6ff;
        --accent-green: #3fb950;
        --accent-red: #f85149;
        --accent-purple: #a371f7;
        --border-color: #30363d;
    }

    /* Main container */
    .stApp {
        background-color: var(--bg-primary);
    }

    /* Card styling */
    .card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }

    .card-title {
        color: var(--text-primary);
        font-size: 1.2em;
        font-weight: 600;
        margin-bottom: 10px;
    }

    /* Badge styling */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85em;
        font-weight: 600;
        margin-right: 8px;
    }

    .badge-blue {
        background-color: rgba(88, 166, 255, 0.2);
        color: var(--accent-blue);
        border: 1px solid var(--accent-blue);
    }

    .badge-green {
        background-color: rgba(63, 185, 80, 0.2);
        color: var(--accent-green);
        border: 1px solid var(--accent-green);
    }

    .badge-red {
        background-color: rgba(248, 81, 73, 0.2);
        color: var(--accent-red);
        border: 1px solid var(--accent-red);
    }

    .badge-purple {
        background-color: rgba(163, 113, 247, 0.2);
        color: var(--accent-purple);
        border: 1px solid var(--accent-purple);
    }

    /* Section headers */
    .section-header {
        color: var(--text-primary);
        font-size: 1.5em;
        font-weight: 700;
        padding-bottom: 10px;
        border-bottom: 2px solid var(--accent-blue);
        margin-bottom: 20px;
    }

    /* Success/error boxes */
    .success-box {
        background-color: rgba(63, 185, 80, 0.15);
        border: 1px solid var(--accent-green);
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }

    .error-box {
        background-color: rgba(248, 81, 73, 0.15);
        border: 1px solid var(--accent-red);
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }

    .info-box {
        background-color: rgba(88, 166, 255, 0.15);
        border: 1px solid var(--accent-blue);
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }

    /* Metric display */
    .metric-card {
        background: linear-gradient(145deg, var(--bg-card), var(--bg-secondary));
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        border: 1px solid var(--border-color);
    }

    .metric-value {
        font-size: 2em;
        font-weight: 700;
        color: var(--accent-blue);
    }

    .metric-label {
        color: var(--text-secondary);
        font-size: 0.9em;
        margin-top: 5px;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Custom button styling */
    .stButton > button {
        background: linear-gradient(145deg, var(--accent-blue), #1f6feb);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(88, 166, 255, 0.4);
    }

    /* File uploader styling */
    .stFileUploader {
        background-color: var(--bg-card);
        border: 2px dashed var(--border-color);
        border-radius: 12px;
        padding: 20px;
    }

    /* Text area styling */
    .stTextArea > label {
        color: var(--text-primary);
        font-weight: 600;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: var(--bg-card);
        border-radius: 8px;
        padding: 10px 20px;
        color: var(--text-secondary);
    }

    .stTabs [aria-selected="true"] {
        background-color: var(--accent-blue);
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def image_to_bytes(image: Image.Image) -> bytes:
    """Convert PIL Image to bytes."""
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    return img_byte_arr.getvalue()


def calculate_pixel_difference(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Calculate absolute pixel difference between two images."""
    return np.abs(img1.astype(float) - img2.astype(float))


def extract_lsb_plane(image: Image.Image) -> np.ndarray:
    """Extract the LSB plane from an image."""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    img_array = np.array(image)
    lsb_plane = img_array & 1
    return lsb_plane


def create_lsb_visualization(lsb_plane: np.ndarray) -> go.Figure:
    """Create an interactive visualization of the LSB plane."""
    # Combine RGB LSB planes for visualization
    lsb_combined = np.mean(lsb_plane, axis=2) if len(lsb_plane.shape) == 3 else lsb_plane

    fig = go.Figure(data=go.Heatmap(
        z=lsb_combined,
        colorscale='Viridis',
        showscale=True,
        colorbar=dict(title='LSB Value')
    ))

    fig.update_layout(
        title='LSB Bit Plane Visualization',
        xaxis_title='Pixel X',
        yaxis_title='Pixel Y',
        width=500,
        height=400,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f0f6fc')
    )

    return fig


def create_difference_heatmap(diff: np.ndarray) -> go.Figure:
    """Create a heatmap visualization of pixel differences."""
    # Convert to grayscale for visualization
    if len(diff.shape) == 3:
        diff_gray = np.mean(diff, axis=2)
    else:
        diff_gray = diff

    fig = go.Figure(data=go.Heatmap(
        z=diff_gray,
        colorscale='Reds',
        showscale=True,
        colorbar=dict(title='Difference')
    ))

    fig.update_layout(
        title='Pixel Difference Heatmap',
        xaxis_title='Pixel X',
        yaxis_title='Pixel Y',
        width=500,
        height=400,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f0f6fc')
    )

    return fig


def load_detector_model():
    """Load the trained detector model."""
    model_path = Path(__file__).parent / "detector_model.pkl"
    if model_path.exists():
        return joblib.load(model_path)
    return None, None


# =============================================================================
# TAB 1: ENCODE
# =============================================================================

def render_encode_tab():
    """Render the Encode tab."""
    st.markdown('<div class="section-header">🔒 Encode Secret Message</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">📤 Upload Image</div>', unsafe_allow_html=True)

        uploaded_image = st.file_uploader(
            "Choose an image (PNG or JPG)",
            type=['png', 'jpg', 'jpeg'],
            key='encode_upload'
        )

        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_image:
            original_image = Image.open(uploaded_image)

            st.image(
                original_image,
                caption=f"Original Image: {uploaded_image.name}",
                use_container_width=True
            )

            # Display image info
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.write(f"**Dimensions:** {original_image.size[0]}x{original_image.size[1]} pixels")
            st.write(f"**Mode:** {original_image.mode}")
            st.write(f"**Max capacity:** {original_image.size[0] * original_image.size[1] * 3 // 8} characters")
            st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">✏️ Enter Secret Message</div>', unsafe_allow_html=True)

        secret_message = st.text_area(
            "Your secret message:",
            height=150,
            placeholder="Enter the message you want to hide...",
            key='secret_msg'
        )

        encode_button = st.button("🔐 Encode Message", type='primary', use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_image and encode_button and secret_message:
            try:
                # Encode the message
                encoded_image = encode_message(original_image, secret_message)

                # Calculate statistics
                binary_msg = text_to_binary(secret_message) + DELIMITER
                total_capacity = original_image.size[0] * original_image.size[1] * 3
                utilization = (len(binary_msg) / total_capacity) * 100

                # Display success message
                st.markdown('<div class="success-box">', unsafe_allow_html=True)
                st.success("✅ Message encoded successfully!")
                st.markdown('</div>', unsafe_allow_html=True)

                # Show encoded image
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">🖼️ Steganographic Image</div>', unsafe_allow_html=True)

                st.image(
                    encoded_image,
                    caption="Steganographic Image (visually identical to original)",
                    use_container_width=True
                )

                # Download button
                img_bytes = image_to_bytes(encoded_image)
                st.download_button(
                    label="📥 Download Steganographic Image",
                    data=img_bytes,
                    file_name="stego_image.png",
                    mime="image/png",
                    use_container_width=True
                )

                st.markdown('</div>', unsafe_allow_html=True)

                # Display metrics
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    st.markdown(f'<div class="metric-card"><div class="metric-value">{len(secret_message)}</div><div class="metric-label">Characters</div></div>', unsafe_allow_html=True)
                with col_m2:
                    st.markdown(f'<div class="metric-card"><div class="metric-value">{len(binary_msg)}</div><div class="metric-label">Bits Used</div></div>', unsafe_allow_html=True)
                with col_m3:
                    st.markdown(f'<div class="metric-card"><div class="metric-value">{utilization:.4f}%</div><div class="metric-label">Capacity Used</div></div>', unsafe_allow_html=True)

                # Pixel difference visualization
                st.markdown('<div class="card" style="margin-top: 20px;">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">📊 Pixel Difference Analysis</div>', unsafe_allow_html=True)

                orig_array = np.array(original_image.convert('RGB'))
                enc_array = np.array(encoded_image)
                diff = calculate_pixel_difference(orig_array, enc_array)

                # Show difference stats
                st.write(f"**Mean difference:** {np.mean(diff):.6f}")
                st.write(f"**Max difference:** {np.max(diff):.6f}")
                st.write(f"**Pixels modified:** {np.sum(diff > 0)} ({np.sum(diff > 0) / diff.size * 100:.2f}%)")

                # Heatmap
                fig = create_difference_heatmap(diff)
                st.plotly_chart(fig, use_container_width=True)

                st.markdown('</div>', unsafe_allow_html=True)

            except ValueError as e:
                st.markdown('<div class="error-box">', unsafe_allow_html=True)
                st.error(f"❌ Error: {str(e)}")
                st.markdown('</div>', unsafe_allow_html=True)

        elif uploaded_image and encode_button and not secret_message:
            st.warning("⚠️ Please enter a secret message before encoding.")


# =============================================================================
# TAB 2: DECODE
# =============================================================================

def render_decode_tab():
    """Render the Decode tab."""
    st.markdown('<div class="section-header">🔓 Decode Hidden Message</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">📤 Upload Steganographic Image</div>', unsafe_allow_html=True)

        uploaded_stego = st.file_uploader(
            "Choose a steganographic image",
            type=['png', 'jpg', 'jpeg'],
            key='decode_upload'
        )

        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_stego:
            stego_image = Image.open(uploaded_stego)

            st.image(
                stego_image,
                caption=f"Stego Image: {uploaded_stego.name}",
                use_container_width=True
            )

            # LSB plane visualization
            st.markdown('<div class="card" style="margin-top: 20px;">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">🔬 LSB Bit Plane</div>', unsafe_allow_html=True)

            lsb_plane = extract_lsb_plane(stego_image)
            fig_lsb = create_lsb_visualization(lsb_plane)
            st.plotly_chart(fig_lsb, use_container_width=True)

            st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">🔍 Extract Message</div>', unsafe_allow_html=True)

        decode_button = st.button("🔓 Extract Hidden Message", type='primary', use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_stego and decode_button:
            try:
                # Decode the message
                hidden_message = decode_message(stego_image)

                # Display success
                st.markdown('<div class="success-box">', unsafe_allow_html=True)
                st.success("✅ Message extracted successfully!")
                st.markdown('</div>', unsafe_allow_html=True)

                # Show extracted message in styled box
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">📝 Extracted Message</div>', unsafe_allow_html=True)

                st.markdown(f"""
                <div style="
                    background-color: var(--bg-secondary);
                    border: 1px solid var(--accent-purple);
                    border-radius: 8px;
                    padding: 20px;
                    font-family: monospace;
                    font-size: 1.1em;
                    color: var(--text-primary);
                    white-space: pre-wrap;
                    word-wrap: break-word;
                ">
                {hidden_message}
                </div>
                """, unsafe_allow_html=True)

                # Copy button workaround - show message length
                st.info(f"📊 Message length: {len(hidden_message)} characters")

                st.markdown('</div>', unsafe_allow_html=True)

            except ValueError as e:
                st.markdown('<div class="error-box">', unsafe_allow_html=True)
                st.error(f"❌ {str(e)}")
                st.markdown('</div>', unsafe_allow_html=True)


# =============================================================================
# TAB 3: DETECT (ML)
# =============================================================================

def render_detect_tab():
    """Render the ML Detection tab."""
    st.markdown('<div class="section-header">🤖 AI-Powered Detection</div>', unsafe_allow_html=True)

    # Check if model is available
    model, scaler = load_detector_model()

    if model is None:
        st.markdown('<div class="error-box">', unsafe_allow_html=True)
        st.error("""
        ❌ **Detector model not found!**

        Please train the model first by running:
        ```bash
        python train_detector.py
        ```
        """)
        st.markdown('</div>', unsafe_allow_html=True)
        return

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">📤 Upload Image for Analysis</div>', unsafe_allow_html=True)

        uploaded_detect = st.file_uploader(
            "Choose an image to analyze",
            type=['png', 'jpg', 'jpeg'],
            key='detect_upload'
        )

        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_detect:
            detect_image = Image.open(uploaded_detect)

            st.image(
                detect_image,
                caption=f"Analyzing: {uploaded_detect.name}",
                use_container_width=True
            )

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">🔬 Run Detection</div>', unsafe_allow_html=True)

        detect_button = st.button("🔍 Analyze Image", type='primary', use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_detect and detect_button:
            try:
                # Import feature extraction from train_detector
                from train_detector import extract_features

                # Extract features
                features = extract_features(uploaded_detect)
                features_scaled = scaler.transform([features])

                # Predict
                prediction = model.predict(features_scaled)[0]
                prediction_proba = model.predict_proba(features_scaled)[0]

                # Display result
                if prediction == 1:
                    st.markdown('<div class="error-box">', unsafe_allow_html=True)
                    st.markdown(f"""
                    <div style="text-align: center; font-size: 1.5em; color: var(--accent-red);">
                        🚨 STEGO IMAGE DETECTED
                    </div>
                    <div style="text-align: center; margin-top: 10px;">
                        Confidence: {prediction_proba[1]*100:.2f}%
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="success-box">', unsafe_allow_html=True)
                    st.markdown(f"""
                    <div style="text-align: center; font-size: 1.5em; color: var(--accent-green);">
                        ✅ CLEAN IMAGE
                    </div>
                    <div style="text-align: center; margin-top: 10px;">
                        Confidence: {prediction_proba[0]*100:.2f}%
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                # Feature importance bar chart
                st.markdown('<div class="card" style="margin-top: 20px;">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">📊 Feature Analysis</div>', unsafe_allow_html=True)

                feature_names = [
                    'LSB R (mean)', 'LSB R (var)',
                    'LSB G (mean)', 'LSB G (var)',
                    'LSB B (mean)', 'LSB B (var)',
                    'Chi² R', 'Chi² G', 'Chi² B',
                    'H-Diff (mean)', 'H-Diff (std)',
                    'V-Diff (mean)', 'V-Diff (std)',
                    'Laplacian'
                ]

                # Create bar chart
                fig = go.Figure(data=[
                    go.Bar(
                        x=feature_names,
                        y=features,
                        marker_color=['#58a6ff'] * 14,
                        name='Feature Value'
                    )
                ])

                fig.update_layout(
                    title='Extracted Feature Values',
                    xaxis_title='Feature',
                    yaxis_title='Value',
                    showlegend=False,
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#f0f6fc'),
                    xaxis=dict(showgrid=False),
                    yaxis=dict(showgrid=True, gridcolor='#30363d')
                )

                st.plotly_chart(fig, use_container_width=True)

                # Feature importance explanation
                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.markdown("""
                **📖 How the detection works:**

                The model analyzes 14 statistical features from your image:

                - **LSB Statistics**: Mean and variance of the Least Significant Bit plane for each color channel. Steganographic embedding tends to make LSBs more uniform.

                - **Chi-Square (χ²)**: Measures deviation from expected 50/50 LSB distribution. Natural images show specific patterns.

                - **Pixel Differences**: Horizontal and vertical differences between adjacent pixels. Embedding increases high-frequency components.

                - **Laplacian Variance**: Estimates noise level. Steganography introduces detectable high-frequency noise.
                """)
                st.markdown('</div>', unsafe_allow_html=True)

            except Exception as e:
                st.markdown('<div class="error-box">', unsafe_allow_html=True)
                st.error(f"❌ Error during analysis: {str(e)}")
                st.markdown('</div>', unsafe_allow_html=True)


# =============================================================================
# TAB 4: HOW IT WORKS
# =============================================================================

def render_how_it_works_tab():
    """Render the educational How It Works tab."""
    st.markdown('<div class="section-header">📖 How Steganography Works</div>', unsafe_allow_html=True)

    # LSB Explanation
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">🔬 What is LSB Steganography?</div>', unsafe_allow_html=True)

    st.markdown("""
    **Least Significant Bit (LSB)** steganography is a technique for hiding secret messages
    within digital images by modifying the least significant bits of pixel values.

    ### Why LSB?

    - **Imperceptible**: Changing the LSB of a pixel value causes minimal visual change
    - **Simple**: Easy to implement and understand
    - **High Capacity**: Can hide 1 bit per color channel per pixel

    ### How it works:

    1. Convert the secret message to binary (0s and 1s)
    2. For each bit in the message, replace the LSB of a pixel channel
    3. The modified image looks identical to the naked eye
    4. To decode, simply read the LSBs and convert back to text

    ### Example:

    | Original Pixel | Binary | LSB | Modified Pixel | Binary | LSB |
    |---------------|--------|-----|----------------|--------|-----|
    | R: 154 | 1001101**0** | 0 | R: 155 | 1001101**1** | 1 |
    | G: 203 | 1100101**1** | 1 | G: 203 | 1100101**1** | 1 |
    | B: 89  | 0101100**1** | 1 | B: 88  | 0101100**0** | 0 |

    In this example, we've hidden the bits "110" by changing only the LSB of each channel.
    The visual difference is imperceptible to human eyes!
    """)

    st.markdown('</div>', unsafe_allow_html=True)

    # Visual diagram
    st.markdown('<div class="card" style="margin-top: 20px;">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📊 LSB Encoding Visualization</div>', unsafe_allow_html=True)

    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('LSB Steganography Process', fontsize=16, color='white')

    # Original image representation
    original_bits = ['10011010', '11001011', '01011001']
    message_bits = ['1', '1', '0']
    modified_bits = ['10011011', '11001011', '01011000']

    # Row 1: Original
    for i, (ax, bits) in enumerate(zip(axes[0], ['R: 154', 'G: 203', 'B: 89'])):
        ax.set_facecolor('#1c2128')
        ax.text(0.5, 0.7, bits, ha='center', va='center', fontsize=14, color='#58a6ff', weight='bold')
        ax.text(0.5, 0.3, f'Original', ha='center', va='center', fontsize=10, color='#8b949e')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

    # Row 2: Modified
    for i, (ax, bits) in enumerate(zip(axes[1], ['R: 155', 'G: 203', 'B: 88'])):
        ax.set_facecolor('#1c2128')
        ax.text(0.5, 0.7, bits, ha='center', va='center', fontsize=14, color='#3fb950', weight='bold')
        ax.text(0.5, 0.3, f'Modified (LSB={message_bits[i]})', ha='center', va='center', fontsize=10, color='#8b949e')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

    plt.tight_layout()
    st.pyplot(fig, bbox_inches='tight')
    plt.close()

    st.markdown('</div>', unsafe_allow_html=True)

    # ML Detector explanation
    st.markdown('<div class="card" style="margin-top: 20px;">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">🤖 How the ML Detector Works</div>', unsafe_allow_html=True)

    st.markdown("""
    Our machine learning detector uses statistical analysis to identify steganographic images.

    ### Detection Pipeline:

    ```
    ┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌─────────────┐
    │   Input     │────▶│   Feature    │────▶│   Random    │────▶│ Prediction  │
    │   Image     │     │  Extraction  │     │   Forest    │     │ Clean/Stego │
    └─────────────┘     └──────────────┘     └─────────────┘     └─────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  14 Features:    │
                    │ • LSB Statistics │
                    │ • Chi-Square     │
                    │ • Pixel Diffs    │
                    │ • Laplacian      │
                    └──────────────────┘
    ```

    ### Features Explained:

    1. **LSB Plane Statistics**: Steganographic images have more uniform LSB distributions
    2. **Chi-Square Analysis**: Detects deviations from natural LSB patterns
    3. **Pixel Difference Histogram**: Embedding increases high-frequency components
    4. **Laplacian Variance**: Measures noise introduced by embedding

    ### Why Random Forest?

    - **Robust**: Handles noise and variations well
    - **Interpretable**: Provides feature importance scores
    - **Fast**: Quick predictions for real-time analysis
    - **No Overfitting**: Ensemble method reduces overfitting risk
    """)

    st.markdown('</div>', unsafe_allow_html=True)

    # Security considerations
    st.markdown('<div class="card" style="margin-top: 20px;">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">⚠️ Security Considerations</div>', unsafe_allow_html=True)

    st.markdown("""
    ### Limitations of LSB Steganography:

    - **Detectable**: Statistical analysis can reveal hidden messages
    - **Fragile**: Lossy compression (JPEG) destroys the hidden data
    - **Low Security**: Only provides secrecy, not encryption

    ### Best Practices:

    1. **Combine with Encryption**: Encrypt your message before embedding
    2. **Use PNG Format**: Avoid lossy compression
    3. **Don't Overfill**: Use only a portion of available capacity
    4. **Consider Advanced Methods**: For high-security needs, consider:
       - DCT-based steganography (for JPEG)
       - Spread spectrum techniques
       - Adaptive steganography (HUGO, WOW)

    ### Legal Notice:

    Steganography is a legitimate technology used for:
    - Digital watermarking
    - Copyright protection
    - Secure communications
    - Educational purposes

    Always use this tool responsibly and in compliance with applicable laws.
    """)

    st.markdown('</div>', unsafe_allow_html=True)


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application function."""
    # Load custom CSS
    load_custom_css()

    # Header
    st.markdown("""
    <div style="
        background: linear-gradient(145deg, #1c2128, #161b22);
        padding: 30px;
        border-radius: 15px;
        border: 1px solid #30363d;
        margin-bottom: 30px;
        text-align: center;
    ">
        <h1 style="color: #58a6ff; margin: 0;">🔐 Steganography Tool</h1>
        <p style="color: #8b949e; margin: 10px 0 0 0;">
            Hide, extract, and detect secret messages in images using LSB steganography and machine learning
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔒 Encode",
        "🔓 Decode",
        "🤖 Detect (ML)",
        "📖 How It Works"
    ])

    with tab1:
        render_encode_tab()

    with tab2:
        render_decode_tab()

    with tab3:
        render_detect_tab()

    with tab4:
        render_how_it_works_tab()

    # Footer
    st.markdown("""
    <div style="
        text-align: center;
        padding: 20px;
        color: #8b949e;
        border-top: 1px solid #30363d;
        margin-top: 40px;
    ">
        Built with Streamlit • LSB Steganography • Machine Learning Detection
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
