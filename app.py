from taipy.gui import Gui
import numpy as np
from PIL import Image
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("model.h5")

prediction = "Upload an image of a digit"

image = None


def predict_digit(state):

    global prediction

    if state.image is None:
        prediction = "Please upload an image first"
        return

    img = Image.open(state.image)
    img = img.convert("L")
    img = img.resize((28, 28))

    img_array = np.array(img)

    img_array = 255 - img_array
    img_array = img_array / 255.0

    img_array = img_array.reshape(1, 28, 28)

    pred = model.predict(img_array)

    digit = np.argmax(pred)

    confidence = np.max(pred)

    prediction = f"Predicted Digit: {digit} (Confidence: {confidence:.2f})"


page = """
# Handwritten Digit Recognition

Upload an image containing a handwritten digit.

<|{image}|file_selector|>

<|Predict Digit|button|on_action=predict_digit|>

## {prediction}
"""

Gui(page).run()