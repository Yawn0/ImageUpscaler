import os
# pyrefly: ignore [missing-import]
import cv2
import numpy as np

def unsharp_mask(img, strength=1.0):
    blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)

def kernel_sharpen(img, strength=1.0):
    # strength scaling of the sharpening kernel
    # base kernel: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]
    # parameterized:
    k = np.array([
        [0, -strength, 0],
        [-strength, 1.0 + 4*strength, -strength],
        [0, -strength, 0]
    ])
    return cv2.filter2D(img, -1, k)

def detail_enhance(img, strength=1.0):
    # sigma_r controls the amount of detail. Lower is more detailed/sharper.
    # strength scales the result: blend original and detailEnhance
    enhanced = cv2.detailEnhance(img, sigma_s=10, sigma_r=0.15 * (1.0 / max(0.1, strength)))
    return cv2.addWeighted(img, 1.0 - strength, enhanced, strength, 0)

def edge_directed_sharpen(img, strength=1.0):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Use Laplacian for edge mask
    edges = cv2.Laplacian(gray, cv2.CV_64F)
    edges = np.abs(edges)
    edges = cv2.normalize(edges, None, 0.0, 1.0, cv2.NORM_MINMAX)
    edges = cv2.GaussianBlur(edges, (3, 3), 0)
    mask = np.stack([edges, edges, edges], axis=-1)
    
    # Sharpened version
    blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    
    output = img * (1.0 - mask) + sharpened * mask
    return np.clip(output, 0, 255).astype(np.uint8)

def clahe_sharpen(img, strength=1.0):
    # Convert BGR to LAB color space
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b_chan = cv2.split(lab)
    
    # Apply CLAHE to L-channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    # Merge back and convert to BGR
    limg = cv2.merge((cl, a, b_chan))
    enhanced_bgr = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    # Apply unsharp mask on top
    return unsharp_mask(enhanced_bgr, strength)

def main():
    input_path = os.path.join("input", "affittabile.png")
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        return
        
    print(f"Loading {input_path}...")
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    
    has_alpha = False
    if len(img.shape) == 3 and img.shape[2] == 4:
        has_alpha = True
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
    else:
        bgr = img
        
    # First upscale using EDSR x2
    print("Upscaling with EDSR x2...")
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    model_path = os.path.join("models", "EDSR_x2.pb")
    sr.readModel(model_path)
    sr.setModel("edsr", 2)
    upscaled_bgr = sr.upsample(bgr)
    
    # Generate variations
    methods = {
        "1_original_upscaled": lambda x: x,
        "2_unsharp_mask": lambda x: unsharp_mask(x, 1.0),
        "3_kernel_sharpen": lambda x: kernel_sharpen(x, 0.5),
        "4_detail_enhance": lambda x: detail_enhance(x, 1.0),
        "5_edge_directed": lambda x: edge_directed_sharpen(x, 1.2),
        "6_clahe_sharpen": lambda x: clahe_sharpen(x, 0.8)
    }
    
    for name, func in methods.items():
        print(f"Processing method: {name}")
        processed_bgr = func(upscaled_bgr)
        
        if has_alpha:
            h, w = processed_bgr.shape[:2]
            upscaled_alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_CUBIC)
            output = cv2.merge([processed_bgr[:, :, 0], processed_bgr[:, :, 1], processed_bgr[:, :, 2], upscaled_alpha])
        else:
            output = processed_bgr
        os.makedirs("output", exist_ok=True)
        out_name = os.path.join("output", f"compare_{name}.png")
        cv2.imwrite(out_name, output)
        print(f"Saved {out_name}")

if __name__ == "__main__":
    main()
