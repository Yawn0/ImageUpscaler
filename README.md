# AI Image Upscaler CLI

Command-line tool to upscale images using OpenCV's Deep Super Resolution (`dnn_superres`) models.

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

2. Activate the virtual environment:
   * **Windows:**
     ```bash
     .\venv\Scripts\activate
     ```
   * **Linux/macOS:**
     ```bash
     source venv/bin/activate
     ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

```bash
python upscale.py -i <input_image> [options]
```

### Options

* `-i`, `--input`: (Required) Path to the input image file.
* `-o`, `--output`: (Optional) Path to save the upscaled image. Defaults to `<input_name>_upscaled.<ext>`.
* `-m`, `--model`: Super-resolution model to use. Options:
  * `fsrcnn` (Default) - Fast and lightweight, excellent balance of speed/quality.
  * `edsr` - High quality, slower processing time, larger model size.
  * `espcn` - Very fast, low memory, lower detail quality.
  * `lapsrn` - Good quality, supports up to x8 scale.
* `-s`, `--scale`: Scale factor (Default: 2). Options:
  * `edsr`: 2, 3, 4
  * `espcn`: 2, 3, 4
  * `fsrcnn`: 2, 3, 4
  * `lapsrn`: 2, 4, 8
* `--gpu`: Use CUDA GPU acceleration (requires custom OpenCV build with CUDA enabled).
* `--sharpen`: Strength of definition enhancement/sharpening. Value between 0.0 and 2.0 (Default: 0.5. Use 0.0 to disable).

### Example

```bash
python upscale.py -i input.png -m fsrcnn -s 2 --sharpen 0.5
```

## How It Works

* Automatically downloads model weight files (`.pb`) on first run and saves them to local `models/` directory.
* Splits alpha channel (transparency) on PNG images to process RGB and transparency separately, avoiding artifacts.

---

# LLM Image Reconstruction CLI

Generative tool that reconstructs low-resolution images in high definition by leveraging Gemini's visual analysis and Imagen 3's generative synthesis.

## Setup

Ensure your virtual environment has the required packages installed:
```bash
pip install -r requirements.txt
```

Set your Google API key in a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_api_key_here
```

## Usage

```bash
python llm_upscale.py -i <input_image> [options]
```

### Options

* `-i`, `--input`: (Required) Path to the input image file.
* `-o`, `--output`: (Optional) Path to save the reconstructed image. Defaults to `<input_name>_reconstructed.<ext>`.
* `-k`, `--key`: (Optional) Google API Key. Can also be passed here directly.
* `-p`, `--prompt-file`: (Optional) Path to a `.txt` file containing the reconstruction prompt. If provided, Gemini analysis is skipped.
* `--model`: (Optional) Gemini model to use for description (Default: `gemini-3.5-flash`).
* `--engine`: (Optional) Image generation engine. Options: `imagen` (Google Imagen 4), `flux` (Pollinations.ai), or `auto` (Default: tries Imagen first, falls back to Flux).

### Example

```bash
python llm_upscale.py -i input.png
```

---

# Background Removal CLI

Command-line tool to remove the background of images, rendering them transparent. This tool supports saving in PNG and WebP formats. If the input image format does not support transparency (such as JPEG), the script automatically converts it.

## Usage

```bash
python remove_bg.py -i <input_image> [options]
```

### Options

* `-i`, `--input`: (Required) Path to the input image file.
* `-o`, `--output`: (Optional) Path to save the transparent image. Defaults to `output/<input_name>_nobg.<ext>`.
* `-f`, `--format`: (Optional) Force the output format. Options: `png` or `webp`.

### Example

```bash
# Basic background removal (outputs to output/photo_nobg.png)
python remove_bg.py -i input/photo.jpg

# Force output format to WebP
python remove_bg.py -i input/photo.jpg -f webp
```

