# F1 Texture Studio

A small Windows tool for opening the PS4 texture files from **F1 2020**, previewing them, and exporting them as DDS or PNG.

> **AI disclosure:** This tool was made with AI. The texture format was reverse engineered and the code was written by Claude (Anthropic), working from my F1 2020 PS4 files and my feedback, and I tested it on those files. It may have bugs, so please report any you find as an issue.

## What does it do?

- Can open PS4 specific `.mipmaps` and `vram001.image` that regular tools such as the Ego ERP Archiver can't.
- Shows a preview before you export anything. Zoom, pan, switch mip level, view single channels, change the background.
- Has support for texture arrays used by the game and can export them as a sheet or as separate files.
- Can export the files in both DDS and PNG.

## How to use it?

1. Click **Add files** or **Add folder** (you can also drag files in if `tkinterdnd2` is installed).
2. Click a texture in the list to preview it.
3. Choose what to export, then click **Export selected** or **Export all**.

Exports go to an `output` folder next to the app unless you pick another one.

## Running from source

Python 3.9 or newer is required to run this tool.

```
pip install -r requirements.txt
python f1_texture_studio.py
```

## Building an exe

Run `build_exe.bat` on Windows. It installs what it needs and builds `dist\F1TextureStudio.exe`.

## Good to know

**This tool has only been tested on the PS4 version of F1 2020, so support for older or newer titles is not guaranteed.**

## Images
<img width="1920" height="1032" alt="mipmaps" src="https://github.com/user-attachments/assets/601b0b14-7d85-4085-8939-431d34f7e72e" />
<img width="1920" height="1032" alt="texture" src="https://github.com/user-attachments/assets/be7727a9-43b8-4a8a-979e-baa135921d59" />
<img width="1920" height="1032" alt="texarray" src="https://github.com/user-attachments/assets/f6fa22dc-baa4-426f-8e0a-affa8d18b153" />
