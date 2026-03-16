# Face Recognition Attendance System

This project is an automated student attendance system that uses a webcam to detect faces, recognize them against a known database, and log their attendance into a CSV file.

## Prerequisites

1.  **Python 3.8+**
2.  **C++ Build Tools and CMake** (Required for `dlib` and `face_recognition` on Windows).
    *   Install Visual Studio Community and include "Desktop development with C++".
    *   Install CMake and add it to your system PATH.

## Installation

1.  Open your terminal or command prompt in this directory.
2.  (Optional but recommended) Create and activate a virtual environment:
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```
3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Setup Student Images

1.  Open the `images` folder.
2.  Add a clear, forward-facing photo for each student.
3.  **Crucial:** Name the file exactly as the student's name (e.g., `John_Doe.jpg` or `Jane Smith.png`). The system uses the filename as the student's name for attendance.
4.  Each image should ideally contain only one face.

## Running the System

1.  Run the main script:
    ```bash
    python main.py
    ```
2.  The system will take a moment to load and encode the faces from the `images` directory.
3.  A webcam window will open.
4.  As students walk in front of the camera, the system will identify them, draw a green box around their face, and display their name.
5.  If a face is recognized, it's instantly recorded in an auto-generated CSV file named for the current date (e.g., `Attendance_2023-11-04.csv`).
6.  If a face is not in the database, it will draw a red box and label them "UNKNOWN".
7.  Press `q` on your keyboard (while the webcam window is focused) to stop the program and close the window.

## Attendance Records

The system automatically generates a daily CSV file (e.g., `Attendance_yyyy-mm-dd.csv`) in the same directory. It ensures that each student is only logged once per day to prevent duplicate entries.
