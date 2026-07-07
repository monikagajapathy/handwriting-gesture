import tkinter as tk
from tkinter import ttk

from PIL import Image
from PIL import ImageDraw
from PIL import ImageOps

import numpy as np

from tensorflow.keras.models import load_model

# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = "models/letter_model.keras"

model = load_model(MODEL_PATH)

letters = [chr(i + 65) for i in range(26)]

# ============================================================
# WINDOW
# ============================================================

root = tk.Tk()

root.title("Handwritten Letter Recognition")

root.geometry("700x650")

root.configure(bg="black")

# ============================================================
# TITLE
# ============================================================

title = tk.Label(

    root,

    text="Handwritten Letter Recognition",

    font=("Arial", 20, "bold"),

    bg="black"

)

title.pack(pady=10)

# ============================================================
# RESULT LABELS
# ============================================================

prediction_label = tk.Label(

    root,

    text="Prediction : -",

    font=("Arial",16),

    bg="white"

)

prediction_label.pack()

confidence_label = tk.Label(

    root,

    text="Confidence : -",

    font=("Arial",14),

    bg="white"

)

confidence_label.pack()

# ============================================================
# DRAWING CANVAS
# ============================================================

CANVAS_SIZE = 400

canvas = tk.Canvas(

    root,

    width=CANVAS_SIZE,

    height=CANVAS_SIZE,

    bg="black",

    cursor="cross"

)

canvas.pack(pady=20)

# ============================================================
# PIL IMAGE
# Used for Prediction
# ============================================================

image = Image.new(

    "L",

    (CANVAS_SIZE, CANVAS_SIZE),

    255

)

draw = ImageDraw.Draw(image)

# ============================================================
# VARIABLES
# ============================================================

last_x = None

last_y = None

BRUSH_SIZE = 12

# ============================================================
# START DRAWING
# ============================================================

def start_draw(event):

    global last_x
    global last_y

    last_x = event.x
    last_y = event.y

# ============================================================
# DRAW
# ============================================================

def draw_letter(event):

    global last_x
    global last_y

    if last_x is not None:

        canvas.create_line(

            last_x,

            last_y,

            event.x,

            event.y,

            width=BRUSH_SIZE,

            fill="white",

            capstyle=tk.ROUND,

            smooth=True

        )

        draw.line(

            [last_x,last_y,event.x,event.y],

            fill=0,

            width=BRUSH_SIZE

        )

    last_x = event.x
    last_y = event.y

# ============================================================
# STOP DRAWING
# ============================================================

def stop_draw(event):

    global last_x
    global last_y

    last_x = None
    last_y = None

# ============================================================
# MOUSE EVENTS
# ============================================================

canvas.bind("<Button-1>", start_draw)

canvas.bind("<B1-Motion>", draw_letter)

canvas.bind("<ButtonRelease-1>", stop_draw)
# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image():

    # Resize to match training images
    img = image.resize((28, 28))

    img = np.array(img)

    # Invert colors (white letter -> black)
    img = 255 - img

    # Normalize
    img = img.astype("float32") / 255.0

    # Reshape for CNN
    img = img.reshape(1, 28, 28, 1)

    return img


# ============================================================
# PREDICT LETTER
# ============================================================

def predict():

    img = preprocess_image()

    prediction = model.predict(img, verbose=0)[0]

    index = np.argmax(prediction)

    confidence = prediction[index] * 100

    prediction_label.config(
        text=f"Prediction : {letters[index]}"
    )

    confidence_label.config(
        text=f"Confidence : {confidence:.2f}%"
    )


# ============================================================
# CLEAR CANVAS
# ============================================================

def clear_canvas():

    global image
    global draw

    canvas.delete("all")

    image = Image.new(
        "L",
        (CANVAS_SIZE, CANVAS_SIZE),
        255
    )

    draw = ImageDraw.Draw(image)

    prediction_label.config(
        text="Prediction : -"
    )

    confidence_label.config(
        text="Confidence : -"
    )


# ============================================================
# BUTTON FRAME
# ============================================================

button_frame = tk.Frame(
    root,
    bg="white"
)

button_frame.pack(pady=15)


predict_button = ttk.Button(

    button_frame,

    text="Predict",

    command=predict

)

predict_button.grid(
    row=0,
    column=0,
    padx=15
)


clear_button = ttk.Button(

    button_frame,

    text="Clear",

    command=clear_canvas

)

clear_button.grid(
    row=0,
    column=1,
    padx=15
)


exit_button = ttk.Button(

    button_frame,

    text="Exit",

    command=root.destroy

)

exit_button.grid(
    row=0,
    column=2,
    padx=15
)


# ============================================================
# KEYBOARD SHORTCUTS
# ============================================================

root.bind("p", lambda e: predict())

root.bind("P", lambda e: predict())

root.bind("c", lambda e: clear_canvas())

root.bind("C", lambda e: clear_canvas())


# ============================================================
# START APPLICATION
# ============================================================

root.mainloop()