# Image to Lego Bricks Converter

Turns a photo or a 3D model into LEGO-style bricks you can 3D print and build. The app itself is called **BrickForge**.

3D files (STL, OBJ, GLB) give the sharpest results. From a single photo, an AI model guesses the sides it cannot see, so
the shape comes out rougher.

![A car made of clip-together pieces, assembled and pulled apart](docs/supercar.jpg)

You get print plates for a 3D printer, a parts list and a step-by-step building guide with a 3D view. Cars can have
wheels that roll. Everything runs on your own PC.

## Install (Windows 10 or 11)

1. Install **Python 3.11 or newer** from [python.org](https://www.python.org/downloads/).
   On the first screen, tick **Add python.exe to PATH**.
2. Get BrickForge: press the green **Code** button on this page, then **Download ZIP**, and unzip it.
   Or run `git clone https://github.com/sharannaik263/image-to-lego-bricks-converter.git`.
   Put the folder where you want to keep it: moving it later breaks the setup.
3. Double-click **Start BrickForge.bat**. The first start downloads about 350 MB of Python packages, then the app opens
   in your browser. If Windows warns about an unknown file, choose **More info**, then **Run anyway**.
4. Choose a file, for example `examples/supercar.glb`, and press **Make bricks**.

**Optional: turn one photo into a 3D shape.** Double-click **Install photo model.bat**. It downloads about 5 GB and needs
about 9 GB of free space. An NVIDIA graphics card with 6 GB of memory or more is recommended; without one it uses the
processor, which is slow. If the download stops, run it again. 3D files and flat figures work without this.

To update, download the new version over the old folder, or run `git pull`. To uninstall, delete the folder.

### If something goes wrong

- **"python is not recognized", or the Microsoft Store opens:** Python is missing or not on the PATH. Run its installer
  again and tick **Add python.exe to PATH**.
- **You moved or renamed the folder and it no longer starts:** delete the `.venv` folder and start again. For the photo
  model, also delete `ai/env` and run **Install photo model.bat** again.
- **The photo model fails on a very new graphics card:** it uses PyTorch for CUDA 11.8, which may not support the newest
  cards. 3D files are not affected.

### Mac and Linux

Not tested. The part that converts 3D files is plain Python, so this may work; the photo model is Windows only.

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m brickforge

## Print and build

1. Print `fit_test.3mf` first, a small test. It shows which clearance suits your printer. If the pieces are
   too tight or too loose, change the clearance in the app and convert again.
2. Print the files in `plates/`, one filament colour per plate. With an AMS, use `plates_multicolour/` instead.
   Plates with `supports` in the name need supports turned on in the slicer.
3. Open `instructions.html` and follow the steps. It also lists the print settings.

## Two styles

- **Detailed** (the default in the app): the model is cut into sculpted pieces that follow its real curves and clip
  together with studs. On cars, *Rolling wheels* finds the wheels and replaces them with separate tyres and spoked rims
  on axles that turn in a chassis. Nearly every piece is different, so keep each plate's pieces together.
- **Classic bricks:** ordinary rectangular bricks and plates. Blockier, and many parts are the same.

If the wheels end up in the wrong place, type their positions: front, rear and diameter in percent of the length.
The wheel finder looks at the side of the car, so the car must stand on its wheels.

Each result goes to `output/<name>/`:

| File | What it is |
|---|---|
| `instructions.html` | How to print the parts, parts list, and step-by-step building guide with a 3D view |
| `fit_test.3mf` | Small test print. Do this first to find your printer's clearance |
| `plates/` | Print plates, sorted by colour. Open in Bambu Studio or another slicer |
| `plates_multicolour/` | Detailed style: the same pieces for a printer with an AMS, with windows and lights in their own colour |
| `parts/` | One STL per kind of brick, for reprints |
| `parts_list.csv` | Quantities |
| `generated_shape.glb` | The 3D shape made from your pictures (picture input only) |

## What you can put in

- **3D files:** STL, OBJ, GLB, PLY, 3MF, OFF. Holes in the mesh are fine.
- **One photo:** an AI model (TripoSR) works out a full 3D shape. It takes about a minute. A photo from the front corner
  with the whole object visible works best; the background can be anything. The model guesses what the photo does not show.
  - *Real size:* type the true length, width and height. One photo often gets proportions wrong, mostly the length.
  - *Make left and right match:* copies the side the photo shows best. Turn it off for things that are not symmetric.
- **Two or three pictures:** a side view with the front facing left, plus a front and/or top view. Blueprint-style
  images work best. Backgrounds must be plain or transparent.
- **Flat figure:** any single picture on a plain background can also become a standing cut-out.

## Tips

- 28 studs (22 cm) suits a car. More studs give more detail and many more parts.
- If the model comes out on its side, change "Which way is up".
- Photos: 2 or 3 colours usually look cleanest.
- Bricks are 8 mm pitch, so at standard size they also clip onto LEGO. Real fit depends on your printer: use the fit test.

## Command line

    .venv\Scripts\python.exe -m brickforge photo.jpg --colors 2 --real-size 478 203 114
    .venv\Scripts\python.exe -m brickforge car.glb --style detailed --studs 28 --colors 3
    .venv\Scripts\python.exe -m brickforge car.glb --style detailed --wheels 18 78 15
    .venv\Scripts\python.exe -m brickforge car.stl --studs 32 --colors 2 --hollow
    .venv\Scripts\python.exe -m brickforge side.png --front front.png --top top.png
    .venv\Scripts\python.exe -m brickforge --help

## Tests

    .venv\Scripts\python.exe -m pip install pytest
    .venv\Scripts\python.exe -m pytest

## The photo model

Everything for it is in `ai/` (about 8 GB once installed): its own Python, PyTorch, the TripoSR code and model files, both MIT licensed.
It runs offline on the graphics card, or slowly on the processor if there is no suitable card. Your photos stay on this PC.
To remove it, delete `ai/env`, `ai/python`, `ai/models` and `ai/TripoSR`; the rest keeps working. Do not move or rename the project folder, because the
Python setups inside it remember where they are.

## Good to know

- The converted models have been checked on the computer and sliced in Bambu Studio, but not yet printed.
- Only publish or sell prints of models you have the rights to. LEGO is a trademark of the LEGO Group, which does not
  sponsor or endorse this project.

## Licence

[MIT](LICENSE). The optional photo model is downloaded separately and has its own licences.
