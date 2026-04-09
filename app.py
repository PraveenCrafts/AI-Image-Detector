from flask import Flask, request, render_template, jsonify
from PIL import Image
import torch
import timm
from torchvision import transforms
import torch.nn.functional as F
import os

app = Flask(__name__)

device = torch.device("cpu")
print("Using device:", device)

# ---------------- MODEL ----------------
MODEL_PATH = "efficientnet_best.pth"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file not found.")

model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# MUST match training order
class_names = ["fake", "real"]

# ---------------- PAGE ROUTE ----------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------- PREDICTION API ----------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]

        image = Image.open(file).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(image)
            probs = F.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, dim=1)

        prediction = class_names[pred.item()]
        confidence = float(conf.item())

        return jsonify({
            "prediction": prediction,
            "confidence": confidence
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)