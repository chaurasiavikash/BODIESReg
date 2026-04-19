# Texture Loading Fix for Blender OBJ Import

## Problem
The previous texture loading code was trying to parse MTL files, but your OBJ files don't have accompanying MTL files, so textures weren't being loaded.

## Solution
The `load_obj_with_textures()` function has been updated to:

### 1. **Search for texture files directly in the OBJ directory**
   - Looks for common texture formats: `.jpg`, `.png`, `.jpeg`, `.bmp`
   - Prioritizes textures matching the OBJ file's base name
   - Falls back to any texture files in the directory

### 2. **Create a proper Blender material with texture nodes**
   - Creates a clean node tree: `ImageTexture → Principled BSDF → Material Output`
   - Assigns the material to all faces of the mesh
   - Sets up proper connections for correct texture rendering

### 3. **Handle missing textures gracefully**
   - Prints detailed debug information showing what's being searched for
   - Lists available files if no textures are found
   - Continues without crashing if textures are missing

### 4. **Configure viewport for texture display**
   - Added `setup_viewport_for_textures()` function
   - Automatically switches viewport to **Material Preview** mode
   - This mode is necessary to see textures in Blender's viewport

## What You Need to Do

### In Blender Viewport:
1. **If textures don't show automatically**, press `Z` key
2. Select **Material Preview** (the third sphere icon)
3. Or use the shading mode buttons in the top-right of the 3D viewport

### For Optimal Viewing:
- Use **Material Preview** mode to see textures with lighting
- Use **Rendered** mode for full quality rendering (slower)

### File Requirements:
- **Required**: Your OBJ file
- **Optional**: One or more texture files (`.jpg`, `.png`, etc.) in the **same directory** as the OBJ file
- **No longer needed**: MTL files are no longer required

## Example Directory Structure
```
/path/to/scans/
├── 3DScan_010_01_mesh_open.obj          # Your OBJ file
├── 3DScan_010_01_mesh_open.png          # Optional: texture file
└── texture.jpg                           # Optional: any texture file
```

## Debug Output
The script will now print:
```
Loading OBJ file: /path/to/file.obj

Searching for textures in: /path/to/
Object base name: 3DScan_010_01_mesh_open

Found textures matching '3DScan_010_01_mesh_open*.jpg': [...]
✓ Found X texture file(s)
Using texture: filename.png
✓ Loaded image: image.name
✓ Connected texture to material node tree
✓ Applied texture to all faces
✓ Texture setup complete!
```

## Troubleshooting

### Textures still not showing?
1. Check that texture files are in the same directory as the OBJ file
2. Make sure viewport is in **Material Preview** or **Rendered** mode
3. Check console output for error messages
4. Try switching to **Rendered** mode (V-Ray icon in viewport)

### Material looks wrong?
- This is normal if the OBJ file doesn't have proper UV coordinates
- UV mapping is stored in the OBJ file itself
- If the original works in MeshLab, it should work in Blender with the same texture

### Performance issues?
- Use **Material Preview** instead of **Rendered** mode for better performance
- Reduce texture resolution if needed
- Check Blender's memory usage (Shift+F2 → Memory)

## Technical Details

The updated function now:
1. Uses glob patterns to search for textures
2. Clears default nodes and creates a clean material setup
3. Properly connects texture to Base Color input
4. Assigns material index 0 to all polygons
5. Prints detailed debugging information
6. Handles exceptions gracefully

No MTL file parsing is needed - the textures are applied directly to the mesh's material!
