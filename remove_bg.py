#!/usr/bin/env python3
import os
import sys
import argparse
from PIL import Image

def main():
    parser = argparse.ArgumentParser(
        description="Remove background and make transparent (PNG/WebP only)."
    )
    parser.add_argument(
        "-i", "--input", required=True, help="Path to input image file."
    )
    parser.add_argument(
        "-o", "--output", required=False, help="Path to save output image."
    )
    parser.add_argument(
        "-f", "--format", choices=["png", "webp"], required=False,
        help="Force output format (png or webp)."
    )
    
    args = parser.parse_args()
    
    # Resolve input path
    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        # Fallback to input/ directory
        fallback_path = os.path.abspath(os.path.join("input", args.input))
        if os.path.exists(fallback_path):
            input_path = fallback_path
        else:
            print(f"Error: Input file not found: {input_path}", file=sys.stderr)
            sys.exit(1)
            
    # Load rembg dynamically to print user-friendly error if not installed
    try:
        from rembg import remove
    except ImportError:
        print("Error: 'rembg' package is not installed.", file=sys.stderr)
        print("Please run: pip install -r requirements.txt", file=sys.stderr)
        sys.exit(1)
        
    # Resolve output path and format
    if args.output:
        out_abs = os.path.abspath(args.output)
        base_out, ext_out = os.path.splitext(out_abs)
        ext_lower = ext_out.lower()
        if ext_lower in [".png", ".webp"]:
            output_path = out_abs
        else:
            # Change extension to png/webp
            target_ext = f".{args.format}" if args.format else ".png"
            output_path = base_out + target_ext
            print(f"Warning: Output extension '{ext_out}' not supported for transparency.")
            print(f"Automatically converted output path to: {output_path}")
    else:
        # Default to output/ directory
        file_name = os.path.basename(input_path)
        base_name, ext_in = os.path.splitext(file_name)
        ext_in_lower = ext_in.lower()
        
        if args.format:
            target_ext = f".{args.format}"
        elif ext_in_lower in [".png", ".webp"]:
            target_ext = ext_in_lower
        else:
            target_ext = ".png"
            print(f"Note: Input format '{ext_in}' does not support transparency. Converting to PNG.")
            
        output_path = os.path.abspath(os.path.join("output", f"{base_name}_nobg{target_ext}"))
        
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Loading image: {input_path}")
    try:
        img = Image.open(input_path)
    except Exception as e:
        print(f"Error loading image {input_path}: {e}", file=sys.stderr)
        sys.exit(1)
        
    print("Removing background... (This might take a few seconds on first run to download U2Net model)")
    try:
        # rembg remove expects RGBA or RGB
        # If image has no alpha, convert to RGBA so it can be made transparent
        if img.mode != "RGBA":
            img = img.convert("RGBA")
            
        output_img = remove(img)
    except Exception as e:
        print(f"Error removing background: {e}", file=sys.stderr)
        sys.exit(1)
        
    print(f"Saving transparent image to: {output_path}")
    try:
        output_img.save(output_path)
        print("Success! Background removed.")
    except Exception as e:
        print(f"Error saving image: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
