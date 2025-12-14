# app.py
from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import joblib
import os
import warnings
from skimage.feature import hog

# SUPPRESS WARNINGS
warnings.filterwarnings("ignore")

app = Flask(__name__)

print("="*60)
print("🚀 OCR WITH YOUR TRAINED MODELS")
print("="*60)

# ==================== FEATURE EXTRACTION FUNCTIONS ====================

def extract_powerful_features_for_prediction(img):
    """Extract features for prediction (same as your Decision Tree training)"""
    # Ensure 28x28
    img = cv2.resize(img, (28, 28))
    
    # 1. HOG features
    hog_feat = hog(img, pixels_per_cell=(4,4), cells_per_block=(2,2), 
                  orientations=12, block_norm='L2-Hys')
    
    # 2. Zoning (5x5 grid)
    zones = []
    for i in range(5):
        for j in range(5):
            zone = img[i*5:(i+1)*5+3, j*5:(j+1)*5+3]
            zones.extend([np.mean(zone), np.std(zone)])
    
    # 3. Projections
    horizontal = np.sum(img, axis=1) / 28
    vertical = np.sum(img, axis=0) / 28
    
    # 4. Diagonals
    diag1 = np.sum(np.diag(img))
    diag2 = np.sum(np.diag(np.fliplr(img)))
    
    # Combine all
    combined = np.concatenate([hog_feat, zones, horizontal, vertical, [diag1, diag2]])
    return combined.reshape(1, -1)

def extract_simple_features_for_prediction(img):
    """Extract features for Random Forest prediction"""
    # Ensure 28x28
    img = cv2.resize(img, (28, 28))
    
    # HOG features
    hog_feat = hog(img, pixels_per_cell=(4,4), cells_per_block=(2,2), 
                  orientations=9, block_norm='L2-Hys')
    
    # Basic shape features
    zones = []
    for i in range(4):
        for j in range(4):
            zone = img[i*7:(i+1)*7, j*7:(j+1)*7]
            zones.append(np.mean(zone))
    
    # Combine features
    combined = np.concatenate([hog_feat, zones])
    return combined.reshape(1, -1)

# ==================== LOAD YOUR TRAINED MODELS ====================

rf_model = None
rf_scaler = None
dt_model = None
dt_scaler = None
models_loaded = False

# PATHS TO YOUR TRAINED MODELS (from notebook)
RANDOM_FOREST_PATH = 'models/random_forest_model.pkl'  # ✅
# or
DECISION_TREE_PATH = 'models/decision_tree_model.pkl'  # ✅ (Windows)
try:
    print("\n📂 Loading your trained models...")
    print(f"Looking for models in current directory: {os.getcwd()}")
    print(f"Files in directory: {os.listdir('.')}")
    
    # Load Decision Tree Model (from first notebook)
    if os.path.exists(DECISION_TREE_PATH):
        dt_data = joblib.load(DECISION_TREE_PATH)
        dt_model = dt_data['tree']
        dt_scaler = dt_data['scaler']
        dt_accuracy = dt_data.get('accuracy', 0)
        print(f"✅ Decision Tree: LOADED from {DECISION_TREE_PATH}")
        print(f"   Accuracy: {dt_accuracy*100:.1f}%")
    else:
        print(f"❌ Decision Tree: File not found at {DECISION_TREE_PATH}")
        # Try alternative path
        alt_path = '/kaggle/input/english-alphabets/single_tree_your_params.pkl'
        if os.path.exists(alt_path):
            dt_data = joblib.load(alt_path)
            dt_model = dt_data['tree']
            dt_scaler = dt_data['scaler']
            print(f"✅ Decision Tree: LOADED from {alt_path}")
        else:
            print(f"❌ Also not found at {alt_path}")
    
    # Load Random Forest Model (from second notebook)
    if os.path.exists(RANDOM_FOREST_PATH):
        rf_model = joblib.load(RANDOM_FOREST_PATH)
        print(f"✅ Random Forest: LOADED from {RANDOM_FOREST_PATH}")
    else:
        print(f"❌ Random Forest: File not found at {RANDOM_FOREST_PATH}")
        # Try alternative path
        alt_path = '/kaggle/input/english-alphabets/simple_rf_ocr.pkl'
        if os.path.exists(alt_path):
            rf_model = joblib.load(alt_path)
            print(f"✅ Random Forest: LOADED from {alt_path}")
        else:
            print(f"❌ Also not found at {alt_path}")
    
    models_loaded = (rf_model is not None) and (dt_model is not None)
    
    if models_loaded:
        print("\n🎉 BOTH YOUR MODELS ARE READY!")
        print("   • Decision Tree with your powerful features")
        print("   • Random Forest with simple features")
    else:
        print("\n⚠️  Could not load all models")
        print("Please make sure to:")
        print("1. Run your Decision Tree notebook and save 'single_tree_your_params.pkl'")
        print("2. Run your Random Forest notebook and save 'simple_rf_ocr.pkl'")
        print("3. Place both .pkl files in the same directory as this app.py")
        
except Exception as e:
    print(f"❌ Error loading models: {str(e)}")
    import traceback
    traceback.print_exc()

print(f"\n📊 Status: {'✅ MODELS LOADED' if models_loaded else '❌ MODELS FAILED'}")
print("="*60)

# ==================== FLASK ROUTES ====================

@app.route('/')
def home():
    # Create HTML interface
    return '''
<!DOCTYPE html>
<html>
<head>
    <title>OCR with Your Trained Models</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            padding: 40px;
        }
        
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 30px;
            font-size: 2.5em;
        }
        
        .status-box {
            background: ''' + ('#d4edda' if models_loaded else '#f8d7da') + ''';
            color: ''' + ('#155724' if models_loaded else '#721c24') + ''';
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 30px;
            text-align: center;
            font-weight: bold;
        }
        
        .model-info {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 30px;
        }
        
        .upload-area {
            border: 3px dashed #ddd;
            border-radius: 10px;
            padding: 40px;
            text-align: center;
            margin-bottom: 30px;
            cursor: pointer;
            transition: all 0.3s;
        }
        
        .upload-area:hover {
            border-color: #667eea;
            background: #f8f9ff;
        }
        
        .upload-area.dragover {
            border-color: #667eea;
            background: #e8eaff;
        }
        
        #imagePreview {
            max-width: 200px;
            margin: 20px auto;
            display: none;
        }
        
        #imagePreview img {
            max-width: 100%;
            border-radius: 10px;
            border: 2px solid #667eea;
        }
        
        .model-select {
            width: 100%;
            padding: 15px;
            border: 2px solid #ddd;
            border-radius: 10px;
            font-size: 16px;
            margin-bottom: 20px;
        }
        
        .model-select:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .predict-btn {
            width: 100%;
            padding: 20px;
            background: ''' + ('#667eea' if models_loaded else '#cccccc') + ''';
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 18px;
            font-weight: bold;
            cursor: ''' + ('pointer' if models_loaded else 'not-allowed') + ''';
            transition: background 0.3s;
        }
        
        .predict-btn:hover {
            background: ''' + ('#764ba2' if models_loaded else '#cccccc') + ''';
        }
        
        .result-box {
            display: none;
            background: white;
            border: 3px solid #667eea;
            border-radius: 15px;
            padding: 30px;
            margin-top: 30px;
            text-align: center;
            animation: fadeIn 0.5s;
        }
        
        .predicted-letter {
            font-size: 120px;
            font-weight: bold;
            color: #667eea;
            margin: 20px 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        }
        
        .details {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
            text-align: left;
        }
        
        .details p {
            margin: 10px 0;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .loading {
            display: none;
            text-align: center;
            margin: 20px 0;
        }
        
        .loading-spinner {
            border: 5px solid #f3f3f3;
            border-top: 5px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔤 OCR with Your Trained Models</h1>
        
        <div class="status-box">
            ''' + ('✅ YOUR MODELS ARE LOADED AND READY!' if models_loaded else '❌ MODELS NOT LOADED - Check Console') + '''
        </div>
        
        <div class="model-info">
            <h3>Model Information:</h3>
            <p>• Decision Tree: ''' + ('✅ Loaded' if dt_model else '❌ Not found') + '''</p>
            <p>• Random Forest: ''' + ('✅ Loaded' if rf_model else '❌ Not found') + '''</p>
            ''' + ('' if models_loaded else '<p style="color: red; margin-top: 10px;">Please train and save models from your notebooks first!</p>') + '''
        </div>
        
        <!-- Upload Area -->
        <div class="upload-area" id="uploadArea">
            <h3>📷 Upload Image</h3>
            <p>Drag & drop or click to select an image</p>
            <p style="color: #666; font-size: 14px; margin-top: 10px;">Supported: PNG, JPG, JPEG</p>
            <input type="file" id="imageInput" accept="image/*" style="display: none;">
            <div id="imagePreview"></div>
        </div>
        
        <!-- Model Selection -->
        <select class="model-select" id="modelSelect" ''' + ('' if models_loaded else 'disabled') + '''>
            <option value="dt">Decision Tree (Your trained model)</option>
            <option value="rf">Random Forest (Your trained model)</option>
        </select>
        
        <!-- Predict Button -->
        <button class="predict-btn" id="predictBtn" ''' + ('' if models_loaded else 'disabled') + '''>
            ''' + ('🎯 PREDICT WITH YOUR MODEL' if models_loaded else '❌ MODELS NOT LOADED') + '''
        </button>
        
        <!-- Loading Indicator -->
        <div class="loading" id="loading">
            <div class="loading-spinner"></div>
            <p>Processing your image...</p>
        </div>
        
        <!-- Results -->
        <div class="result-box" id="resultBox">
            <h2>📊 Prediction Result</h2>
            <div class="predicted-letter" id="predictedLetter">?</div>
            
            <div class="details">
                <p><strong>Model Used:</strong> <span id="modelName">-</span></p>
                <p><strong>Predicted Letter:</strong> <span id="letterText">-</span></p>
                <p><strong>Letter Index:</strong> <span id="letterIndex">-</span> (0-25, where 0=A, 25=Z)</p>
                <p><strong>Confidence:</strong> <span id="confidence">-</span></p>
                <p><strong>Image Size:</strong> <span id="imageSize">-</span></p>
            </div>
            
            <button onclick="resetForm()" style="
                background: #666;
                color: white;
                border: none;
                padding: 15px 30px;
                border-radius: 8px;
                cursor: pointer;
                font-size: 16px;
                margin-top: 10px;
            ">
                🔄 Try Another Image
            </button>
        </div>
    </div>

    <script>
        // Get elements
        const uploadArea = document.getElementById('uploadArea');
        const imageInput = document.getElementById('imageInput');
        const imagePreview = document.getElementById('imagePreview');
        const predictBtn = document.getElementById('predictBtn');
        const loading = document.getElementById('loading');
        const resultBox = document.getElementById('resultBox');
        const modelSelect = document.getElementById('modelSelect');
        
        // Upload area click
        uploadArea.addEventListener('click', () => {
            imageInput.click();
        });
        
        // Drag and drop
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, preventDefaults, false);
        });
        
        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }
        
        ['dragenter', 'dragover'].forEach(eventName => {
            uploadArea.addEventListener(eventName, () => {
                uploadArea.classList.add('dragover');
            }, false);
        });
        
        ['dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, () => {
                uploadArea.classList.remove('dragover');
            }, false);
        });
        
        uploadArea.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                imageInput.files = files;
                handleImageUpload(files[0]);
            }
        });
        
        // Handle file input change
        imageInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleImageUpload(e.target.files[0]);
            }
        });
        
        function handleImageUpload(file) {
            // Check if it's an image
            if (!file.type.match('image.*')) {
                alert('Please upload an image file');
                return;
            }
            
            // Show preview
            const reader = new FileReader();
            reader.onload = function(e) {
                imagePreview.innerHTML = `<img src="${e.target.result}" alt="Preview">`;
                imagePreview.style.display = 'block';
            };
            reader.readAsDataURL(file);
        }
        
        // Predict button click
        predictBtn.addEventListener('click', async () => {
            if (!imageInput.files[0]) {
                alert('Please select an image first');
                return;
            }
            
            // Show loading
            loading.style.display = 'block';
            resultBox.style.display = 'none';
            
            const formData = new FormData();
            formData.append('image', imageInput.files[0]);
            formData.append('model', modelSelect.value);
            
            try {
                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                // Hide loading
                loading.style.display = 'none';
                
                if (data.success) {
                    // Show results
                    document.getElementById('predictedLetter').textContent = data.letter;
                    document.getElementById('modelName').textContent = data.model;
                    document.getElementById('letterText').textContent = data.letter + ` (Index: ${data.prediction})`;
                    document.getElementById('letterIndex').textContent = data.prediction;
                    document.getElementById('confidence').textContent = (data.confidence * 100).toFixed(1) + '%';
                    document.getElementById('imageSize').textContent = data.image_shape ? `${data.image_shape[0]}x${data.image_shape[1]}` : 'Unknown';
                    resultBox.style.display = 'block';
                } else {
                    alert('Error: ' + data.error);
                }
            } catch (error) {
                loading.style.display = 'none';
                alert('Error connecting to server: ' + error.message);
            }
        });
        
        function resetForm() {
            imageInput.value = '';
            imagePreview.innerHTML = '';
            imagePreview.style.display = 'none';
            resultBox.style.display = 'none';
        }
        
        // Initialize
        ''' + ('' if models_loaded else 'alert("Models not loaded. Please check console and make sure .pkl files are in the same directory.");') + '''
    </script>
</body>
</html>
'''

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle image upload and prediction"""
    try:
        if not models_loaded:
            return jsonify({
                'success': False,
                'error': 'Models not loaded. Please train and save models first.'
            })
        
        # Check if image was uploaded
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image uploaded'})
        
        image_file = request.files['image']
        
        # Check if file is selected
        if image_file.filename == '':
            return jsonify({'success': False, 'error': 'No image selected'})
        
        # Read and process image
        img_bytes = image_file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            return jsonify({'success': False, 'error': 'Invalid image format'})
        
        # Get original image shape
        original_shape = img.shape
        
        # Get model type
        model_type = request.form.get('model', 'dt')
        
        # Make prediction based on model type
        if model_type == 'dt':
            # Use Decision Tree model
            features = extract_powerful_features_for_prediction(img)
            
            # Scale features using saved scaler
            if dt_scaler is not None:
                features_scaled = dt_scaler.transform(features)
            else:
                features_scaled = features
            
            # Predict
            prediction_idx = dt_model.predict(features_scaled)[0]
            
            # Get confidence
            try:
                proba = dt_model.predict_proba(features_scaled)[0]
                confidence = np.max(proba)
            except:
                confidence = 1.0
            
            model_name = "Decision Tree (Your trained model)"
            
        else:  # Random Forest
            # Use Random Forest model
            features = extract_simple_features_for_prediction(img)
            
            # Predict
            prediction_idx = rf_model.predict(features)[0]
            
            # Get confidence
            try:
                proba = rf_model.predict_proba(features)[0]
                confidence = np.max(proba)
            except:
                confidence = 1.0
            
            model_name = "Random Forest (Your trained model)"
        
        # Convert to letter (0=A, 1=B, ..., 25=Z)
        letter = chr(65 + int(prediction_idx))
        
        return jsonify({
            'success': True,
            'letter': letter,
            'model': model_name,
            'confidence': float(confidence),
            'prediction': int(prediction_idx),
            'image_shape': original_shape
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Prediction error: {str(e)}'
        })

@app.route('/test', methods=['GET'])
def test_endpoint():
    """Test if server is running"""
    return jsonify({
        'status': 'running',
        'models_loaded': models_loaded,
        'decision_tree': dt_model is not None,
        'random_forest': rf_model is not None
    })

if __name__ == '__main__':
    print("\n🌐 Open: http://localhost:5000")
    print("📤 Upload an image of a letter (A-Z)")
    print("🤖 Choose between your trained models")
    print("🎯 Get real-time predictions")
    print("="*60)
    app.run(host='0.0.0.0', port=5000, debug=True)