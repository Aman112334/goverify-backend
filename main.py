from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import base64
import easyocr

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
reader = easyocr.Reader(['en', 'hi'], gpu=False)

def perform_ela(image):
    """
    Performs ELA and returns both the anomaly score and a base64 heatmap image.
    """
    # 1. Compress the image to 90% quality
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    _, encimg = cv2.imencode('.jpg', image, encode_param)
    decimg = cv2.imdecode(encimg, 1)
    
    # 2. Calculate the difference
    diff = cv2.absdiff(image, decimg)
    max_diff = np.amax(diff)
    if max_diff == 0:
        max_diff = 1 
        
    scale = 255.0 / max_diff
    ela_image = cv2.convertScaleAbs(diff, alpha=scale)
    
    # 3. Calculate the mathematical score
    score = np.mean(ela_image)
    
    # 4. Generate the glowing heatmap overlay using OpenCV Colormap
    gray_ela = cv2.cvtColor(ela_image, cv2.COLOR_BGR2GRAY)
    heatmap = cv2.applyColorMap(gray_ela, cv2.COLORMAP_JET)
    
    # 5. Convert the heatmap to a Base64 string to send to the frontend
    _, buffer = cv2.imencode('.jpg', heatmap)
    base64_heatmap = base64.b64encode(buffer).decode('utf-8')
    
    return score, base64_heatmap

@app.get("/")
def read_root():
    return {"message": "GoVerify AI Engine is running!"}

@app.post("/verify")
async def verify_document(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return {"status": "error", "message": "Could not read image"}

    # Get both the score and the image string from our new function
    anomaly_score, heatmap_base64 = perform_ela(img)
    
    threshold = 15.0 
    
    if anomaly_score > threshold:
        result_status = "forged"
        details = f"High pixel manipulation detected. ELA Anomaly Score: {anomaly_score:.2f}"
    else:
        result_status = "authentic"
        details = f"Document structure appears pristine. ELA Anomaly Score: {anomaly_score:.2f}"
# --- NEW: EasyOCR Text Extraction ---
    ocr_results = reader.readtext(img)
    extracted_text = " ".join([result[1] for result in ocr_results])
    print("Extracted Text:", extracted_text) # Prints to your terminal
    # ------------------------------------
    # Include the heatmap in the JSON response
    return {
        "result": result_status,
        "score": float(anomaly_score),
        "details": details,
        "extracted_text": extracted_text,
        "heatmap": heatmap_base64 # <-- The frontend is waiting for this!
    }