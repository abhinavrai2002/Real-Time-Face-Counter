import sys
import cv2

# Load the pre-trained Haar Cascade classifier for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_objects(image):
    # If image is None, return empty result
    if image is None:
        return None, 0

    # Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    # Draw rectangles around the detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)
    
    return image, len(faces)

def main():
    # Verify the cascade loaded correctly
    if face_cascade.empty():
        print('Error: failed to load Haar Cascade classifier. Make sure OpenCV data files are available.')
        sys.exit(1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Error: cannot open webcam (index 0).')
        sys.exit(1)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print('Warning: empty frame received from webcam. Exiting loop.')
                break

            detected_frame, num_faces = detect_objects(frame)
            if detected_frame is None:
                print('Warning: no frame to process. Exiting.')
                break

            # Draw text with an outline for better visibility
            text = f'Number of Faces: {num_faces}'
            org = (20, 30)
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.8
            thickness = 2

            # Outline (black)
            cv2.putText(detected_frame, text, org, font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            # Foreground (white)
            cv2.putText(detected_frame, text, org, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

            cv2.imshow('Face Detection', detected_frame)

            # Press 'q' to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()