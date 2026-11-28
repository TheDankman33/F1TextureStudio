# F1 PS4 Texture Studio

Preview and export textures from the PS4 version of F1 2020.

- Reads Codemasters `.mipmaps` files (LZ4 and raw chunks) and texture arrays (`...texarrayvram001.image`)
- Preview before exporting: zoom, pan, mip level, channel view, background, normal-map Z rebuild
- Texture arrays open as a contact sheet where you click slices to include or exclude them
- Exports DDS (and optionally PNG): highest-res mip only, every mip as its own file, or the full mip chain
- Windows 11 style theme, follows the system light/dark setting

## Run

```
pip install -r requirements.txt
python f1_texture_studio.py
```

Needs Python 3.9+ (Tkinter is included with the Windows installer). `tkinterdnd2` is optional and only adds drag-and-drop.

## Build an exe (Windows)

Double-click `build_exe.bat`. The result is `dist\F1TextureStudio.exe`.

## Output

By default files go to an `output` folder next to the app. A texture `williams_decal_da.tif.mipmaps` is exported as `williams_decal_da.tif.dds`; array slices are exported as `<name>_00.dds`, `<name>_01.dds`, ...

## Limitations

- Only the tiling mode seen in F1 2020 PS4 files (Thin_1dThin) is implemented.
- `.gnf` files are ignored.
- Previews of BC6/BC7 depend on your Pillow version; export always works.
