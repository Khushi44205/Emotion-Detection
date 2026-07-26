import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model(r"C:\Users\\KHUSHI\\Documents\\python AI ML\\Project\\Human_expression_cnn.keras")
print("Model loaded successfully.")

emotion_labels = [
    "Angry",
    "Disgusted",
    "Fearful",
    "Happy",
    "Neutral",
    "Sad",
    "Surprised"
    ]

# Accessing the camera 
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    x, frame = camera.read()
    if not x:
        print("Frame not received")
        break

    # Preprocess the frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(gray, (48,48))

    resized = resized.astype("float32") / 255.0
    input_image = resized.reshape(1,48,48,1)

   
     #flattened is change the 3d image to 2d and again 2d to 1d
     #1 used for font scale , 255 blue green red , 3 is thickness of font

    prediction = model.predict(input_image, verbose=0)

    predicted_class = np.argmax(prediction)

    emotion = emotion_labels[predicted_class]

    cv2.putText(frame,
            f'Emotion: {emotion}',
            (30,40),
            cv2.FONT_HERSHEY_PLAIN,
            2,
            (255,0,0),
            2)


    # Show the frame
    cv2.imshow("Live Emotion Detection", frame)     #show it in a window

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):     #0xFF is syntax quit , waitkey is used to captured pictures waitkey use for wait until any key is pressed
        break

camera.release()
cv2.destroyAllWindows()                     #to close the all open cv windows