import os
import sys
import io
import argparse
from PIL import Image
from dotenv import load_dotenv

# pyrefly: ignore [missing-import]
from google import genai
from google.genai import types

load_dotenv()

def get_closest_aspect_ratio(width, height):
    ratio = width / height
    supported_ratios = {
        "1:1": 1.0,
        "4:3": 4/3,
        "3:4": 3/4,
        "16:9": 16/9,
        "9:16": 9/16
    }
    closest = min(supported_ratios.keys(), key=lambda k: abs(supported_ratios[k] - ratio))
    return closest

def main():
    parser = argparse.ArgumentParser(
        description="Generative Image Reconstruction using Gemini 2.5 Flash and Imagen 3"
    )
    parser.add_argument("-i", "--input", required=True, help="Path to input low-resolution image")
    parser.add_argument("-o", "--output", required=False, help="Path to save reconstructed high-resolution image")
    parser.add_argument("-k", "--key", required=False, help="Google Gemini API Key (or set GEMINI_API_KEY env var)")
    
    args = parser.parse_args()
    
    # Resolve API Key
    api_key = args.key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: Google Gemini API Key is required.", file=sys.stderr)
        print("Set the GEMINI_API_KEY environment variable, create a .env file, or pass it via -k/--key.", file=sys.stderr)
        sys.exit(1)
        
    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        # Fallback to input/ directory
        fallback_path = os.path.abspath(os.path.join("input", args.input))
        if os.path.exists(fallback_path):
            input_path = fallback_path
        else:
            print(f"Error: Input file not found: {input_path}", file=sys.stderr)
            sys.exit(1)
        
    # Resolve output path
    if args.output:
        output_path = os.path.abspath(args.output)
    else:
        file_name = os.path.basename(input_path)
        base_name, ext = os.path.splitext(file_name)
        output_path = os.path.abspath(os.path.join("output", f"{base_name}_reconstructed{ext}"))
        
    # Load input image
    try:
        img = Image.open(input_path)
    except Exception as e:
        print(f"Error loading image {input_path}: {e}", file=sys.stderr)
        sys.exit(1)
        
    w_orig, h_orig = img.size
    aspect_ratio = get_closest_aspect_ratio(w_orig, h_orig)
    print(f"Loaded image: {w_orig}x{h_orig} (Mapped to aspect ratio: {aspect_ratio})")
    
    print("Initializing Google GenAI Client...")
    try:
        client = genai.Client(api_key=api_key)
    except Exception as e:
        print(f"Error initializing client: {e}", file=sys.stderr)
        sys.exit(1)
        
    print("Calling Gemini 2.5 Flash to analyze and describe image...")
    description_prompt = (
        "You are a professional image analysis assistant. Your job is to write a highly detailed, descriptive "
        "reconstruction prompt for an image generation AI (Imagen 3) to recreate a high-resolution, pixel-perfect "
        "reconstruction of this low-resolution image.\n\n"
        "Instructions:\n"
        "1. Describe all visual elements in the image: subject, background, objects, placement, and spatial relations.\n"
        "2. Detail colors, lighting (source, quality, shadows), composition, perspective, camera angle, and lens type if applicable.\n"
        "3. Explicitly describe text content, exact words, spelling, fonts, colors, and placement if text is present.\n"
        "4. Identify and state the exact style (e.g., modern digital graphic, professional vector logo, photographic, oil painting, watercolor).\n"
        "5. Keep the description objective, descriptive, and direct. Do not include introductory or concluding words.\n"
        "6. Do not include markdown formatting or backticks. Output only the prompt text."
    )
    
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[img, description_prompt]
        )
        detailed_prompt = response.text.strip()
    except Exception as e:
        print(f"Error describing image with Gemini: {e}", file=sys.stderr)
        sys.exit(1)
        
    print("\n" + "="*60)
    print("GENERATED RECONSTRUCTION PROMPT:")
    print("="*60)
    print(detailed_prompt)
    print("="*60 + "\n")
    
    print(f"Calling Imagen 3 (imagen-3.0-generate-002) with aspect ratio '{aspect_ratio}'...")
    try:
        result = client.models.generate_images(
            model='imagen-3.0-generate-002',
            prompt=detailed_prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio=aspect_ratio,
                output_mime_type="image/png"
            )
        )
    except Exception as e:
        print(f"Error generating image with Imagen 3: {e}", file=sys.stderr)
        sys.exit(1)
        
    if not result.generated_images:
        print("Error: Imagen 3 returned no images.", file=sys.stderr)
        sys.exit(1)
        
    # Extract bytes and save image
    try:
        gen_img_obj = result.generated_images[0]
        
        # Safely get image bytes based on SDK version variations
        img_bytes = None
        if hasattr(gen_img_obj, 'image') and hasattr(gen_img_obj.image, 'image_bytes'):
            img_bytes = gen_img_obj.image.image_bytes
        elif hasattr(gen_img_obj, 'image_bytes'):
            img_bytes = gen_img_obj.image_bytes
            
        if not img_bytes:
            raise ValueError("Could not find image bytes in API response.")
            
        reconstructed_image = Image.open(io.BytesIO(img_bytes))
        
        # Save output
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        print(f"Saving reconstructed image to: {output_path}")
        reconstructed_image.save(output_path)
        
        print("\nSuccess details:")
        print(f"- Original size: {w_orig}x{h_orig}")
        print(f"- Reconstructed size: {reconstructed_image.width}x{reconstructed_image.height}")
        
    except Exception as e:
        print(f"Error decoding or saving output image: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
