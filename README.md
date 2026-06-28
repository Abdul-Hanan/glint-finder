# glint-finder

Identifies potential shiny or metallic objects by detecting bright, localized reflections.

## What it Does

This project implements a simple computer vision algorithm to detect "shiny" regions in an image. It works by combining two key characteristics of specular reflections: extreme brightness and sharp intensity gradients. The script generates a synthetic image with both dull and shiny objects, then processes it to highlight detected shiny regions with green bounding boxes.

## How it Works

1.  **Grayscale and Blur**: Converts the input image to grayscale and applies a Gaussian blur to reduce noise.
2.  **High Intensity Threshold**: Creates a binary mask by thresholding pixels above a very high intensity value, isolating potentially reflective bright spots.
3.  **Gradient Detection**: Uses the Laplacian operator to find regions with strong intensity changes, characteristic of sharp reflection edges.
4.  **Mask Combination**: Combines the high-intensity mask and the gradient mask using a bitwise AND operation. This ensures only regions that are both very bright AND have sharp changes are considered.
5.  **Morphological Operations**: Cleans up the combined mask using morphological closing (to connect nearby components) and opening (to remove small noise).
6.  **Contour Detection**: Finds contours on the cleaned binary mask.
7.  **Filtering and Highlighting**: Filters contours by area to ignore noise, then draws green bounding boxes around the remaining contours on a copy of the original image.

## How to Run

1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Execute the script**:
    ```bash
    python main.py
    ```

The script will:
- Generate a synthetic test image (`glint-finder_input.png`).
- Process this image to detect shiny objects.
- Save the processed image with detections (`glint-finder_output.png`).
- Save the binary mask representing the detected regions (`glint-finder_mask.png`).

The script is designed to run non-interactively without any GUI windows, suitable for headless server environments.