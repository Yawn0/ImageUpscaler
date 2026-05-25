import os
import sys
import time
import argparse
import requests
# pyrefly: ignore [missing-import]
import cv2
from tqdm import tqdm

# Pre-trained model URLs from OpenCV/Tensorflow repositories
MODEL_URLS = {
    "edsr": {
        2: "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x2.pb",
        3: "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x3.pb",
        4: "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x4.pb",
    },
    "espcn": {
        2: "https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x2.pb",
        3: "https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x3.pb",
        4: "https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x4.pb",
    },
    "fsrcnn": {
        2: "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x2.pb",
        3: "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x3.pb",
        4: "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x4.pb",
    },
    "lapsrn": {
        2: "https://github.com/fannymonori/TF-LapSRN/raw/master/export/LapSRN_x2.pb",
        4: "https://github.com/fannymonori/TF-LapSRN/raw/master/export/LapSRN_x4.pb",
        8: "https://github.com/fannymonori/TF-LapSRN/raw/master/export/LapSRN_x8.pb",
    }
}

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

def download_model(model_name, scale, dest_path):
    url = MODEL_URLS[model_name][scale]
    print(f"Downloading {model_name} x{scale} model weights...")
    print(f"URL: {url}")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
    except Exception as e:
        print(f"Error starting download: {e}", file=sys.stderr)
        print("Please check internet connection or GitHub availability.", file=sys.stderr)
        sys.exit(1)
        
    total_size = int(response.headers.get('content-length', 0))
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    try:
        with open(dest_path, "wb") as f, tqdm(
            desc=os.path.basename(dest_path),
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    except Exception as e:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        print(f"\nError writing model file: {e}", file=sys.stderr)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Deep Learning Image Upscaler using OpenCV DNN Super Resolution")
    parser.add_argument("-i", "--input", required=True, help="Path to input image file")
    parser.add_argument("-o", "--output", required=False, help="Path to save upscaled image (default: input_upscaled.ext)")
    parser.add_argument("-m", "--model", choices=["edsr", "espcn", "fsrcnn", "lapsrn"], default="fsrcnn",
                        help="Inference model to use (default: fsrcnn)")
    parser.add_argument("-s", "--scale", type=int, choices=[2, 3, 4, 8], default=2,
                        help="Upscaling scale factor (default: 2)")
    parser.add_argument("--gpu", action="store_true", help="Use CUDA GPU acceleration if available")
    parser.add_argument("--sharpen", type=float, default=0.5,
                        help="Strength of definition enhancement/sharpening (0.0 to 2.0, default: 0.5)")
    
    args = parser.parse_args()

    # Validate scale compatibility
    if args.scale not in MODEL_URLS[args.model]:
        valid_scales = sorted(list(MODEL_URLS[args.model].keys()))
        print(f"Error: Model '{args.model}' only supports scale factors: {valid_scales}", file=sys.stderr)
        sys.exit(1)

    # Resolve paths
    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        # Fallback to input/ directory
        fallback_path = os.path.abspath(os.path.join("input", args.input))
        if os.path.exists(fallback_path):
            input_path = fallback_path
        else:
            print(f"Error: Input file not found: {input_path}", file=sys.stderr)
            sys.exit(1)

    if args.output:
        output_path = os.path.abspath(args.output)
    else:
        file_name = os.path.basename(input_path)
        base_name, ext = os.path.splitext(file_name)
        output_path = os.path.abspath(os.path.join("output", f"{base_name}_upscaled{ext}"))

    # Ensure model weights exist
    model_filename = f"{args.model.upper()}_x{args.scale}.pb"
    model_path = os.path.join(MODELS_DIR, model_filename)
    
    if not os.path.exists(model_path):
        download_model(args.model, args.scale, model_path)

    # Load image
    print(f"Loading image: {input_path}")
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Error: Failed to decode image: {input_path}", file=sys.stderr)
        sys.exit(1)

    # Check channels and split transparency
    h_orig, w_orig = img.shape[:2]
    has_alpha = False
    
    if len(img.shape) == 3 and img.shape[2] == 4:
        has_alpha = True
        print("Image has alpha channel (transparency). Splitting channels...")
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
    else:
        bgr = img

    # Initialize DNN Super Resolution
    print(f"Initializing {args.model.upper()} model (x{args.scale})...")
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    
    try:
        sr.readModel(model_path)
        sr.setModel(args.model, args.scale)
    except Exception as e:
        print(f"Error loading model weights into OpenCV: {e}", file=sys.stderr)
        sys.exit(1)

    # Setup GPU target if requested
    if args.gpu:
        print("Configuring GPU acceleration (CUDA)...")
        sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

    # Perform inference
    print("Running upscaling inference...")
    start_time = time.time()
    try:
        upscaled_bgr = sr.upsample(bgr)
    except Exception as e:
        print(f"Inference failed: {e}", file=sys.stderr)
        if args.gpu:
            print("Retrying on CPU...", file=sys.stderr)
            sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
            sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            try:
                upscaled_bgr = sr.upsample(bgr)
            except Exception as e2:
                print(f"CPU retry also failed: {e2}", file=sys.stderr)
                sys.exit(1)
        else:
            sys.exit(1)
    
    elapsed_time = time.time() - start_time
    print(f"Inference completed in {elapsed_time:.3f} seconds.")

    # Enhance definition if requested
    if args.sharpen > 0:
        print(f"Enhancing image definition (sharpen strength: {args.sharpen})...")
        blurred = cv2.GaussianBlur(upscaled_bgr, (0, 0), 1.0)
        upscaled_bgr = cv2.addWeighted(upscaled_bgr, 1.0 + args.sharpen, blurred, -args.sharpen, 0)

    # Recombine alpha channel if present
    if has_alpha:
        print("Upscaling alpha channel with bicubic interpolation...")
        h_new, w_new = upscaled_bgr.shape[:2]
        upscaled_alpha = cv2.resize(alpha, (w_new, h_new), interpolation=cv2.INTER_CUBIC)
        upscaled = cv2.merge([upscaled_bgr[:, :, 0], upscaled_bgr[:, :, 1], upscaled_bgr[:, :, 2], upscaled_alpha])
    else:
        upscaled = upscaled_bgr

    # Save output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"Saving output image: {output_path}")
    success = cv2.imwrite(output_path, upscaled)
    
    if not success:
        print(f"Error: Failed to save image to {output_path}", file=sys.stderr)
        sys.exit(1)

    print("\nSuccess details:")
    print(f"- Original size: {w_orig}x{h_orig}")
    print(f"- Upscaled size: {upscaled.shape[1]}x{upscaled.shape[0]}")
    print(f"- Processing time: {elapsed_time:.3f} seconds")

if __name__ == "__main__":
    main()
