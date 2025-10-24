from PIL import Image, ImageDraw
import numpy as np

def crop_tif_region(input_file, x, y, width, height):
    """
    Crop a specific rectangular region from a TIF file.

    Parameters:
        input_file (str): The path to the input TIF file.
        x (int): The x-coordinate of the top-left corner of the region to be cropped.
        y (int): The y-coordinate of the top-left corner of the region to be cropped.
        width (int): The width of the region to be cropped.
        height (int): The height of the region to be cropped.

    Returns:
        PIL.Image: The cropped region as a PIL Image.
    """
    # Open the input TIF file
    image = Image.open(input_file)

    # Convert the image to a NumPy array for efficient cropping
    image_array = np.array(image)

    # Crop the specific rectangular region
    cropped_image_array = image_array[y:y+height, x:x+width]

    # Convert the cropped NumPy array back to an Image
    cropped_image = Image.fromarray(cropped_image_array)

    return cropped_image

def crop_and_draw_boxes(input_file, output_files, regions, line_thickness=5):
    """
    Crop specific rectangular regions from a TIF file, draw white dotted lines around each region,
    and save the results in output files.

    Parameters:
        input_file (str): The path to the input TIF file.
        output_files (list): A list of file paths to save the cropped regions as separate TIF files.
        regions (list): A list of dictionaries containing the regions to crop and draw boxes around.
            Each dictionary should contain 'x', 'y', 'width', and 'height' keys representing the coordinates and dimensions of the region.
        line_thickness (int, optional): The thickness of the dotted lines when drawing boxes. Defaults to 5.
    """
    # Create an empty list to hold the cropped images
    cropped_images = []

    # Crop the regions
    for region in regions:
        cropped_image = crop_tif_region(input_file, region['x'], region['y'], region['width'], region['height'])
        cropped_images.append(cropped_image)

    # Save the cropped images as separate TIF files
    for i, output_file in enumerate(output_files[:-1]):
        cropped_images[i].save(output_file)

    # Draw boxes around the regions on the original image
    image = Image.open(input_file)
    image_with_boxes = image.copy()
    draw = ImageDraw.Draw(image_with_boxes)

    for region in regions:
        x1, y1 = region['x'], region['y']
        x2, y2 = x1 + region['width'], y1 + region['height']
        
        # Draw top and bottom lines
        draw.line([(x1, y1), (x2, y1)], fill='white', width=line_thickness)
        draw.line([(x1, y2-1), (x2, y2-1)], fill='white', width=line_thickness)
        
        # Draw left and right lines
        draw.line([(x1, y1), (x1, y2)], fill='white', width=line_thickness)
        draw.line([(x2-1, y1), (x2-1, y2)], fill='white', width=line_thickness)

    # Save the image with boxes drawn around the regions as a TIF file
    image_with_boxes.save(output_files[-1])

if __name__ == "__main__":
    # Specify relative file paths:
    input_tif_file = "./demix/Composite_RGB_demix.tif"
    output_tif_files = [
        "./demix/cropped_demix_1.tif",
        "./demix/cropped_demix_2.tif",
        "./demix/cropped_demix_3.tif",
        "./demix/demix_with_boxes.tif"
    ]

    # Specify the coordinates and dimensions of the regions to crop and draw boxes around
    # can visualize this in Fiji (move cursor and it shows the pixel location)
    regions = [
        {'x': 1000, 'y': 1000, 'width': 400, 'height': 400},
        {'x': 1300, 'y': 1600, 'width': 400, 'height': 400},
        {'x': 800, 'y': 300, 'width': 400, 'height': 400}
    ]

    # You can adjust the line_thickness value to control the thickness of the dotted lines
    line_thickness = 5

    crop_and_draw_boxes(input_tif_file, output_tif_files, regions, line_thickness)
