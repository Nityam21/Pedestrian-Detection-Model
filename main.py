import cv2
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Prompting user to select a video file
def selectVideoFile():
  # Preventing main tkinter window from appearing
  Tk().withdraw()
  filePath = askopenfilename(
    title="Select a video file",
    filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
  )
  return filePath

# Main pedestrian detection script
def pedestrianDetection(videoPath):
  if not videoPath:
    print("No video file selected. Exiting.")
    return
  
  # Loading the video file
  cap = cv2.VideoCapture(videoPath)

  # Checking if video file opened successfully
  if not cap.isOpened():
    print(f"Error: Could not open video file {videoPath}")
    return
  
  # Loading the model
  pedestrianCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_fullbody.xml")

  print('Opening Pedestrian Detection...')
  while cap.isOpened():
    # Reading the frame
    ret, frame = cap.read()
    if not ret:
      break

    # Converting to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detecting pedestrians
    pedestrians = pedestrianCascade.detectMultiScale(
      gray,
      scaleFactor=1.1,
      minNeighbors=5,
      minSize=(30, 30)
    )

    # Drawing rectangles
    for (x, y, w, h) in pedestrians:
      cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Displaying the frame
    cv2.imshow('Pedestrian Detection (Press \'Q\' to Exit)', frame)

    # Break the loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
      print('Exiting.')
      break

  # Release the video capture object and close OpenCV windows
  cap.release()
  cv2.destroyAllWindows()

# Main function
if __name__ == "__main__":
  videoFile = selectVideoFile()
  pedestrianDetection(videoFile)