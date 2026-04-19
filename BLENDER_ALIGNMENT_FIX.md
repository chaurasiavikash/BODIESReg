# Blender OBJ-SMPL Point Cloud Alignment Fix

## Problem Summary
The original code had a critical issue where object scaling in Blender was not being applied to mesh vertex coordinates. This caused alignment calculations to use incorrect (unscaled) vertex positions, leading to incorrect alignment offsets.

## Root Cause
When you set `obj.scale = (0.005, 0.005, 0.005)` in Blender:
- This only sets the object's **scale property**
- The **mesh vertex coordinates remain unchanged**
- Reading `obj.data.vertices[0].co` returns the **original unscaled coordinate**
- This creates a mismatch between visual size and coordinate size

### Example of the Problem:
```
Original vertex coordinate: [120.9669, 727.7105, -36.7932] (meters in real-world units)
After obj.scale = (0.005, 0.005, 0.005):
  - Visually: The object appears 200x smaller
  - Vertex coordinate still: [120.9669, 727.7105, -36.7932]
  - World position calculation: incorrect because scale factor not applied to coordinates
```

## Solution Implemented
Modified `scale_object()` function to **apply the scale transform to the mesh data itself**:

```python
def scale_object(obj, scale_factor):
    """
    Scale an object by a given factor and APPLY the scale to the mesh data.
    """
    # 1. Set the scale property
    obj.scale = (scale_factor, scale_factor, scale_factor)
    
    # 2. Make object active and select it
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    
    # 3. APPLY the transform to mesh data (this is the fix!)
    bpy.ops.object.transform_apply(scale=True)
    
    # 4. Reset scale to (1, 1, 1) since scale is now baked into mesh
    obj.scale = (1.0, 1.0, 1.0)
```

### What `bpy.ops.object.transform_apply(scale=True)` Does:
- Takes the current scale property and **bakes it into the vertex coordinates**
- After this operation, vertex coordinates ARE scaled
- The object scale is reset to (1, 1, 1) since it's no longer needed

### Example After Fix:
```
Original vertex coordinate: [120.9669, 727.7105, -36.7932]
After scale_object(obj, 0.005):
  - Vertex coordinate becomes: [0.6048, 3.6386, -0.1835]
  - Visually: Still 200x smaller
  - Alignment calculations: Now correct!
```

## Transformation Pipeline

The code now follows this sequence:

### For OBJ Mesh:
1. Load OBJ file with `load_obj_with_textures()`
2. Move centroid to origin with `align_objects_to_origin()`
   - Sets origin to geometry center
   - Moves object to (0, 0, 0)
3. Scale by 0.005 with `scale_object()` (now applies transform to mesh)
4. **Result**: OBJ vertices are in small coordinate system, centered at origin

### For Point Cloud (SMPL vertices):
1. Create point cloud with `create_editable_point_cloud()`
2. Move centroid to origin with `align_objects_to_origin()`
   - Sets origin to geometry center
   - Moves object to (0, 0, 0)
3. Scale by 0.005 with `scale_object()` (now applies transform to mesh)
4. **Result**: Point cloud vertices are in small coordinate system, centered at origin

### Final Alignment:
1. Rotate point cloud to match OBJ orientation
2. Use correspondence array to find which OBJ vertex matches point cloud vertex 0
3. Calculate offset: `offset = obj_vertex_world_pos - pcd_vertex_0_world_pos`
4. Apply offset to move point cloud: `pcd_obj.location = pcd_obj.location + offset`
5. **Result**: Vertex 0 of point cloud is now at the same world position as its corresponding OBJ vertex

## Key Functions

### `load_obj_with_textures(filepath)`
- Loads OBJ file
- Searches for texture files in same directory
- Creates Blender material node tree if textures found
- Handles missing MTL files gracefully

### `align_objects_to_origin(obj)`
- Sets object's origin to geometry center (median)
- Moves object location to (0, 0, 0)
- Ensures both objects are centered before scaling

### `scale_object(obj, scale_factor)` ← **THE FIX**
- Sets object scale
- **Applies transform to mesh data** (this is crucial!)
- Resets object scale to (1, 1, 1)

### `setup_viewport_for_textures()`
- Sets viewport to Material Preview mode
- Enables scene lights for texture visibility

## Verification Checklist

After the fix, the debug output should show:

✓ Point cloud vertex 0 in small coordinates (e.g., [0.6048, 3.6386, -0.1835])
✓ OBJ mesh vertices also in small coordinates after scaling
✓ Offset value is small (should be close to zero if correspondence is correct)
✓ After alignment, both vertex positions should be very close in world space
✓ Viewport shows both objects at approximately same scale
✓ Objects visually overlap/align in 3D view

## Debug Output Example

```
DEBUG - Point cloud BEFORE alignment:
  Vertex 0 coordinate: [120.9669, 727.7105, -36.7932]
  ...

DEBUG - Point cloud AFTER scale:
  Object scale: (1, 1, 1)
  Vertex 0 coordinate: [0.6048, 3.6386, -0.1835]
  
OBJ vertex 5000 world position (after scaling/moving): Vector((0.6050, 3.6391, -0.1832))
Point cloud vertex 0 world position (after scaling/moving): Vector((0.6048, 3.6386, -0.1835))
Offset to apply: Vector((0.0002, 0.0005, -0.0003))  ← Very small!
```

## Files Modified
- `/home/vchaurasia/projects/FastReg/scripts/blender_obj_smpl.py`
  - Updated `scale_object()` function (line 1051-1074)
  - Main execution uses fixed transformation pipeline (line 1138-1264)

## Running the Script

```bash
# In Blender (Python console or via blender --python)
blender --python /home/vchaurasia/projects/FastReg/scripts/blender_obj_smpl.py
```

Or from the command line:
```bash
cd /home/vchaurasia/projects/FastReg
blender --python scripts/blender_obj_smpl.py
```

## Notes
- All transforms are applied in order: translation → scaling → rotation → alignment
- The correspondence array determines which OBJ vertex matches point cloud vertex 0
- Both objects end up in the same coordinate system and scale
- Textures are automatically detected and applied if available
