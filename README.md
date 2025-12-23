# Audio CNN Project

An end-to-end audio classification system using Convolutional Neural Networks (CNNs) with a web-based visualization interface. This project trains a ResNet-inspired model on the ESC-50 dataset to classify environmental sounds into 50 categories, and provides a React-based frontend for interactive inference and feature map visualization.

## Features

- **Audio Classification Model**: ResNet-based CNN trained on ESC-50 dataset (50 environmental sound classes)
- **Modal Deployment**: Serverless inference using Modal for scalable audio processing
- **Web Visualization**: Next.js frontend with interactive waveform, spectrogram, and CNN feature map visualization
- **Real-time Inference**: Upload audio files and get top-3 predictions with confidence scores
- **Feature Map Exploration**: Visualize intermediate CNN activations for interpretability

## Tech Stack

### Backend (Python)
- **PyTorch**: Deep learning framework for model training and inference
- **Torchaudio**: Audio processing and spectrogram generation
- **Modal**: Serverless platform for model deployment
- **Librosa**: Audio preprocessing and resampling
- **Soundfile**: Audio file I/O

### Frontend (TypeScript/React)
- **Next.js**: React framework with App Router
- **Tailwind CSS**: Utility-first CSS framework
- **shadcn/ui**: Modern UI components
- **Recharts**: Data visualization (spectrograms, feature maps)
- **TypeScript**: Type-safe JavaScript

## Project Structure

```
├── main.py                 # Modal inference server
├── train.py               # Model training script
├── model.py               # AudioCNN model architecture
├── requirements.txt       # Python dependencies
├── modal_example.py       # Modal usage example
├── audio-cnn-visualisation/  # Next.js frontend
│   ├── src/
│   │   ├── app/           # Next.js app router pages
│   │   ├── components/    # React components
│   │   │   ├── ui/        # shadcn/ui components
│   │   │   ├── Waveform.tsx
│   │   │   ├── FeatureMap.tsx
│   │   │   └── ColorScale.tsx
│   │   ├── lib/           # Utilities
│   │   └── styles/        # Global styles
│   ├── .env.example       # Environment variables template
│   └── package.json       # Node.js dependencies
├── ESC-50-master/         # ESC-50 dataset (ignored in git)
└── .gitignore            # Git ignore rules
```

## Installation & Setup

### Prerequisites
- Python 3.8+
- Node.js 18+
- Modal account (for deployment)
- Git

### Backend Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd audio-cnn
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Modal** (optional, for cloud deployment)
   ```bash
   pip install modal
   modal setup
   ```

### Frontend Setup

1. **Navigate to frontend directory**
   ```bash
   cd audio-cnn-visualisation
   ```

2. **Install Node.js dependencies**
   ```bash
   npm install
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

4. **Run development server**
   ```bash
   npm run dev
   ```

## Usage

### Training the Model

1. **Download ESC-50 dataset** (automatically handled in training script)

2. **Train the model**
   ```bash
   modal run train.py
   ```

   This will:
   - Download and extract ESC-50 dataset
   - Train the AudioCNN model for 100 epochs
   - Save the best model to Modal volume

### Running Inference

#### Local Inference
```python
python main.py
```

#### Cloud Inference (Modal)
```python
modal serve main.py
```

#### Web Interface
1. Start the Next.js development server:
   ```bash
   cd audio-cnn-visualisation
   npm run dev
   ```

2. Open [http://localhost:3000](http://localhost:3000)

3. Upload an audio file and see:
   - Waveform visualization
   - Mel spectrogram
   - Top-3 predictions with confidence
   - CNN feature maps for each layer

## Model Architecture

The AudioCNN model consists of:
- **Input Processing**: Mel spectrogram (128 mel bins, 1024 FFT, 512 hop)
- **Conv1**: 7x7 convolution with stride 2, 64 filters
- **Residual Blocks**: 4 layers with [3, 4, 6, 3] blocks each
- **Global Average Pooling**: Reduces to 512 features
- **Dropout (0.5)**: Prevents overfitting
- **Fully Connected**: 512 → 50 classes

## Dataset

**ESC-50**: Environmental Sound Classification dataset
- 50 classes of 5-second environmental audio clips
- 2,000 total samples (40 per class)
- 5-fold cross-validation split
- Classes include: dog bark, rain, clock tick, helicopter, etc.

## Deployment

### Modal Deployment
```bash
modal deploy main.py
```

This creates a serverless endpoint for audio classification.

### Frontend Deployment
The Next.js app can be deployed to Vercel, Netlify, or any static hosting service.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- ESC-50 dataset by Karol Piczak
- Modal platform for serverless ML
- Next.js and React communities
- PyTorch and torchaudio teams