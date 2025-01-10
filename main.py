from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image
from tensorflow.keras.models import load_model

# Initialize FastAPI app
app = FastAPI()

# Load your trained model
model = load_model('captcha_ocr_model.h5')  # Replace with the path to your trained model

# Define character mappings (must match the ones used during training)
int_to_char = {
    0: '2', 1: '3', 2: '4', 3: '5', 4: '6', 5: '7',
    6: '8', 7: 'a', 8: 'b', 9: 'c', 10: 'd', 11: 'e',
    12: 'f', 13: 'g', 14: 'm', 15: 'n', 16: 'p', 17: 'w',
    18: 'x', 19: 'y'
}

# Preprocess the image (must match the preprocessing used during training)
def preprocess_image(img, target_size=(180, 80)):
    img = cv2.resize(img, target_size)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=2)  # Add channel dimension
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# Decode model predictions into CAPTCHA text
def decode_predictions(predictions, int_to_char):
    predicted_text = ''
    for pred in predictions:
        pred_class = np.argmax(pred[0])  # Get the index of the highest probability
        predicted_text += int_to_char[pred_class]  # Convert to character
    return predicted_text

# Define request body model
class ImageData(BaseModel):
    image: str  # Base64 encoded image

# FastAPI route to handle CAPTCHA prediction
@app.post("/predict")
async def predict(image_data: ImageData):
    try:
        # Decode base64 image
        image_data = image_data.image
        image_data = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_data))

        # Convert to grayscale if necessary
        if image.mode != 'L':
            image = image.convert('L')

        # Convert PIL image to OpenCV format
        img = np.array(image)

        # Preprocess the image
        img = preprocess_image(img)

        # Make predictions using the model
        predictions = model.predict(img)

        # Decode predictions into CAPTCHA text
        predicted_text = decode_predictions(predictions, int_to_char)

        # Return the predicted CAPTCHA text
        return {"predicted_text": predicted_text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Run the FastAPI app with Uvicorn
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)