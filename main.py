import cv2
import numpy as np

def generate_synthetic_image(width=640, height=480):
    """
    Generates a synthetic image with some dull objects and some shiny/reflective objects.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Background: A subtle gradient for visual interest
    for y in range(height):
        img[y, :, 0] = int(20 + 0.1 * y) # Blue channel
        img[y, :, 1] = int(20 + 0.05 * y) # Green channel
        img[y, :, 2] = int(20 + 0.02 * y) # Red channel

    # Dull object: A matte gray square
    cv2.rectangle(img, (50, 50), (200, 200), (100, 100, 100), -1)

    # Shiny object 1: A "metallic sphere" with a strong highlight
    center1 = (width // 3, height // 2)
    radius1 = 60
    # Simulate a gradient/shadow for sphere base
    for y in range(-radius1, radius1):
        for x in range(-radius1, radius1):
            if x*x + y*y < radius1*radius1:
                dist = np.sqrt(x*x + y*y)
                # Intensity decreases towards the edge, simulating spherical shading
                intensity_val = 255 - int((dist / radius1) * 150) 
                if intensity_val < 0: intensity_val = 0
                
                # Base metallic color (e.g., silver/blue-ish)
                base_color = np.array([120, 130, 140]) 
                
                # Blend base color with calculated intensity
                final_color_rgb = np.clip(base_color + intensity_val * np.array([0.5, 0.5, 0.5]), 0, 255).astype(np.uint8)
                
                # Ensure coordinates are within bounds
                if 0 <= center1[1]+y < height and 0 <= center1[0]+x < width:
                    img[center1[1]+y, center1[0]+x] = final_color_rgb
                
    # Add a specular highlight (very bright spot) on the sphere
    highlight_center1 = (center1[0] - radius1 // 3, center1[1] - radius1 // 3)
    cv2.circle(img, highlight_center1, 15, (255, 255, 255), -1) # Outer glow
    cv2.circle(img, highlight_center1, 8, (255, 255, 255), -1)  # Brighter core
    cv2.circle(img, highlight_center1, 3, (255, 255, 255), -1)  # Super bright core


    # Shiny object 2: A small, highly reflective spot (e.g., a screw head)
    center2 = (width * 3 // 4, height // 4)
    radius2 = 20
    cv2.circle(img, center2, radius2, (180, 180, 180), -1) # Base color
    # Add a very bright, small highlight
    cv2.circle(img, (center2[0] - radius2 // 2, center2[1] - radius2 // 2), 10, (255, 255, 255), -1)
    cv2.circle(img, (center2[0] - radius2 // 2, center2[1] - radius2 // 2), 5, (255, 255, 255), -1)
    
    # Shiny object 3: A long metallic bar/pipe section with a linear highlight
    bar_start = (width // 2, height - 100)
    bar_end = (width - 50, height - 50)
    cv2.rectangle(img, bar_start, bar_end, (150, 160, 170), -1)
    # Add a linear highlight
    cv2.line(img, (bar_start[0] + 10, bar_start[1] + 10), (bar_end[0] - 10, bar_end[1] - 10), (255, 255, 255), 5)
    
    # Add some random minor noise to make it less "perfect"
    noise = np.random.randint(-10, 10, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img

def detect_shiny_objects(image):
    """
    Detects shiny or metallic objects in an image based on reflection characteristics.
    Returns the image with detected objects highlighted and the binary detection mask.
    """
    output_img = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. Apply a small Gaussian blur to reduce high-frequency noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. High Intensity Threshold: Reflections are typically very bright.
    # Pixels above a very high intensity value are candidates for reflections.
    _, bright_mask = cv2.threshold(blurred, 220, 255, cv2.THRESH_BINARY) 

    # 3. Local Contrast / Gradient: Reflections often have sharp edges or rapid intensity changes.
    # Use the Laplacian operator to highlight areas of strong intensity change.
    laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
    laplacian_abs = cv2.convertScaleAbs(laplacian) # Convert to uint8 and absolute values
    
    # Threshold the Laplacian image to find areas with significant gradients.
    _, gradient_mask = cv2.threshold(laplacian_abs, 50, 255, cv2.THRESH_BINARY) 

    # 4. Combine masks: Only pixels that are BOTH very bright AND have strong gradients
    # are considered potential reflections. This helps filter out diffuse bright objects.
    combined_mask = cv2.bitwise_and(bright_mask, gradient_mask)

    # 5. Morphological operations to clean up the binary mask:
    kernel = np.ones((5, 5), np.uint8)
    
    # Close operation (dilation then erosion): Helps connect nearby bright spots and fill small holes.
    closed_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    
    # Open operation (erosion then dilation): Removes small isolated noise spots.
    final_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel)

    # 6. Find contours on the processed binary mask
    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 7. Filter contours by area and draw bounding boxes on the original image
    detected_count = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        # Filter out very small contours (likely noise) or very large ones (entire image highlights)
        if 50 < area < 10000: # Adjust min/max area as appropriate for your application
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(output_img, (x, y), (x + w, y + h), (0, 255, 0), 2) # Draw green bounding box
            detected_count += 1
            
    # Add text overlay for detected count
    cv2.putText(output_img, f"Shiny objects detected: {detected_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
    return output_img, final_mask

if __name__ == "__main__":
    PROJECT_NAME = "glint-finder"
    INPUT_IMAGE_FILE = f"{PROJECT_NAME}_input.png"
    OUTPUT_IMAGE_FILE = f"{PROJECT_NAME}_output.png"
    MASK_IMAGE_FILE = f"{PROJECT_NAME}_mask.png"

    print(f"[{PROJECT_NAME}] Starting project...")
    print(f"[{PROJECT_NAME}] Generating synthetic test image...")
    test_image = generate_synthetic_image()
    cv2.imwrite(INPUT_IMAGE_FILE, test_image)
    print(f"[{PROJECT_NAME}] Input image saved to {INPUT_IMAGE_FILE}")

    print(f"[{PROJECT_NAME}] Detecting shiny objects...")
    output_image, detection_mask = detect_shiny_objects(test_image)

    print(f"[{PROJECT_NAME}] Saving results...")
    cv2.imwrite(OUTPUT_IMAGE_FILE, output_image)
    cv2.imwrite(MASK_IMAGE_FILE, (detection_mask * 255).astype(np.uint8)) # Ensure mask is saved as 0 or 255
    print(f"[{PROJECT_NAME}] Output image with detections saved to {OUTPUT_IMAGE_FILE}")
    print(f"[{PROJECT_NAME}] Detection mask saved to {MASK_IMAGE_FILE}")
    print(f"[{PROJECT_NAME}] Project '{PROJECT_NAME}' finished successfully.")