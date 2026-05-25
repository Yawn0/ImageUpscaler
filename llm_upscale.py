import os
import sys
import io
import time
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

def retry_api_call(func, max_retries=5, initial_delay=2.0, backoff_factor=2.0):
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            err_msg = str(e)
            is_temporary = any(term in err_msg.lower() for term in ["503", "429", "unavailable", "temporary", "demand"])
            if is_temporary and attempt < max_retries - 1:
                print(f"API busy/unavailable. Retrying in {delay:.1f}s (Attempt {attempt+1}/{max_retries})...")
                time.sleep(delay)
                delay *= backoff_factor
            else:
                raise e

def generate_via_pollinations(prompt, target_ratio):
    import urllib.parse
    import requests
    
    # Target max dimension is 1024
    max_dim = 1024
    if target_ratio >= 1.0:
        width = max_dim
        height = int(max_dim / target_ratio)
    else:
        height = max_dim
        width = int(max_dim * target_ratio)
        
    # Snap to nearest multiple of 16 for stability
    width = (width // 16) * 16
    height = (height // 16) * 16
    
    # Ensure minimum sizes
    width = max(256, width)
    height = max(256, height)
    
    encoded_prompt = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width={width}&height={height}&model=flux&nologo=true"
    
    print(f"Sending request to Pollinations.ai (Flux) with dimensions {width}x{height}...")
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.content

def crop_to_aspect_ratio(image, target_ratio):
    w, h = image.size
    current_ratio = w / h
    
    if abs(current_ratio - target_ratio) < 0.02:
        return image
        
    if current_ratio > target_ratio:
        # Current image is wider than target. Crop left/right
        new_w = int(h * target_ratio)
        left = (w - new_w) // 2
        right = left + new_w
        top = 0
        bottom = h
    else:
        # Current image is taller than target. Crop top/bottom
        new_h = int(w / target_ratio)
        top = (h - new_h) // 2
        bottom = top + new_h
        left = 0
        right = w
        
    print(f"Cropping generated image from {w}x{h} to {right-left}x{bottom-top} to match input aspect ratio...")
    return image.crop((left, top, right, bottom))

def trim_padding(image, tolerance=248):
    # Support RGBA and RGB
    if image.mode == 'RGBA':
        alpha = image.split()[3]
        bbox = alpha.getbbox()
        if bbox:
            print(f"Trimming transparent padding: {image.size} -> {bbox}")
            return image.crop(bbox)
            
    # Otherwise, trim based on white background
    gray = image.convert("L")
    # Invert so white background (>= tolerance) becomes 0, content becomes 255
    mask = gray.point(lambda x: 0 if x >= tolerance else 255)
    bbox = mask.getbbox()
    if bbox:
        w, h = image.size
        # Add 2px margin to prevent cutting anti-aliased edges
        left = max(0, bbox[0])
        top = max(0, bbox[1])
        right = min(w, bbox[2])
        bottom = min(h, bbox[3])
        print(f"Trimming white padding: {image.size} -> ({left}, {top}, {right}, {bottom})")
        return image.crop((left, top, right, bottom))
    return image

def main():
    parser = argparse.ArgumentParser(
        description="Generative Image Reconstruction using Gemini 3.5 Flash and Imagen 3"
    )
    parser.add_argument("-i", "--input", required=True, help="Path to input low-resolution image")
    parser.add_argument("-o", "--output", required=False, help="Path to save reconstructed high-resolution image")
    parser.add_argument("-k", "--key", required=False, help="Google Gemini API Key (or set GEMINI_API_KEY env var)")
    parser.add_argument("--engine", choices=["imagen", "flux", "auto"], default="auto",
                        help="Image generation engine to use (default: auto)")
    parser.add_argument("--model", default="gemini-3.5-flash",
                        help="Gemini model to use for description (default: gemini-3.5-flash)")
    parser.add_argument("-p", "--prompt-file", required=False,
                        help="Path to a .txt file containing the prompt (skips Gemini analysis)")
    
    args = parser.parse_args()
    
    # Load custom prompt file if provided
    detailed_prompt = ""
    if args.prompt_file:
        prompt_file_path = os.path.abspath(args.prompt_file)
        if not os.path.exists(prompt_file_path):
            fallback_prompt_path = os.path.abspath(os.path.join("input", args.prompt_file))
            if os.path.exists(fallback_prompt_path):
                prompt_file_path = fallback_prompt_path
            else:
                print(f"Error: Prompt file not found: {prompt_file_path}", file=sys.stderr)
                sys.exit(1)
        
        print(f"Reading custom prompt from: {prompt_file_path}")
        try:
            with open(prompt_file_path, "r", encoding="utf-8") as f:
                detailed_prompt = f.read().strip()
        except Exception as e:
            print(f"Error reading prompt file: {e}", file=sys.stderr)
            sys.exit(1)

    # Resolve API Key
    api_key = args.key or os.environ.get("GEMINI_API_KEY")
    need_api_key = not args.prompt_file or args.engine in ["imagen", "auto"]
    
    if need_api_key and not api_key:
        # If engine is auto and we don't have a key but have a prompt file, we can default to flux
        if args.prompt_file and args.engine == "auto":
            print("No Google API key found. Defaulting engine to Flux.")
            args.engine = "flux"
        else:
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
    target_ratio = w_orig / h_orig
    aspect_ratio = get_closest_aspect_ratio(w_orig, h_orig)
    print(f"Loaded image: {w_orig}x{h_orig} (Mapped to aspect ratio: {aspect_ratio})")
    
    # Initialize client and call Gemini only if we don't have a prompt file
    client = None
    if not detailed_prompt:
        print("Initializing Google GenAI Client...")
        try:
            client = genai.Client(api_key=api_key)
        except Exception as e:
            print(f"Error initializing client: {e}", file=sys.stderr)
            sys.exit(1)
            
        print(f"Calling {args.model} to analyze and describe image...")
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
            response = retry_api_call(lambda: client.models.generate_content(
                model=args.model,
                contents=[img, description_prompt]
            ))
            detailed_prompt = response.text.strip()
        except Exception as e:
            print(f"Error describing image with Gemini: {e}", file=sys.stderr)
            sys.exit(1)
            
        print("\n" + "="*60)
        print("GENERATED RECONSTRUCTION PROMPT:")
        print("="*60)
        print(detailed_prompt)
        print("="*60 + "\n")
    else:
        # If we loaded the prompt from a file, but need to run Imagen, initialize the client
        if args.engine in ["imagen", "auto"] and api_key:
            print("Initializing Google GenAI Client for Imagen...")
            try:
                client = genai.Client(api_key=api_key)
            except Exception as e:
                print(f"Error initializing client: {e}", file=sys.stderr)
                sys.exit(1)
    
    img_bytes = None
    use_flux = (args.engine == "flux")
    
    if args.engine in ["imagen", "auto"]:
        print(f"Calling Imagen 4 (imagen-4.0-generate-001) with aspect ratio '{aspect_ratio}'...")
        try:
            result = retry_api_call(lambda: client.models.generate_images(
                model='imagen-4.0-generate-001',
                prompt=detailed_prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio=aspect_ratio,
                    output_mime_type="image/png"
                )
            ))
            if result.generated_images:
                gen_img_obj = result.generated_images[0]
                if hasattr(gen_img_obj, 'image') and hasattr(gen_img_obj.image, 'image_bytes'):
                    img_bytes = gen_img_obj.image.image_bytes
                elif hasattr(gen_img_obj, 'image_bytes'):
                    img_bytes = gen_img_obj.image_bytes
            else:
                raise ValueError("Imagen 4 returned no images.")
        except Exception as e:
            if args.engine == "auto":
                print(f"\nWarning: Imagen generation failed (likely free tier restrictions: {e})")
                print("Falling back to Pollinations.ai (Flux) for free reconstruction...")
                use_flux = True
            else:
                print(f"Error generating image with Imagen 4: {e}", file=sys.stderr)
                sys.exit(1)

    if use_flux:
        try:
            img_bytes = generate_via_pollinations(detailed_prompt, target_ratio)
        except Exception as e:
            print(f"Error generating image with Pollinations.ai (Flux): {e}", file=sys.stderr)
            sys.exit(1)
            
    if not img_bytes:
        print("Error: Failed to obtain image bytes from any engine.", file=sys.stderr)
        sys.exit(1)
            
    # Decode and save image
    try:
        reconstructed_image = Image.open(io.BytesIO(img_bytes))
        reconstructed_image = crop_to_aspect_ratio(reconstructed_image, target_ratio)
        reconstructed_image = trim_padding(reconstructed_image)
        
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
