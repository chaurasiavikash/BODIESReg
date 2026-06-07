#!/usr/bin/env python3
"""
Batch process all CHI3D JSON files to generate colored SMPLX PLY meshes
Processes all subjects (s02, s03, s04, etc.) and all JSON files in their smplx folders
"""

import json
import numpy as np
import torch
from pathlib import Path
from scipy.spatial.transform import Rotation

def load_segmentation_and_colors():
    """Load segmentation and colors once for reuse"""
    try:
        with open('smplx_vert_segmentation.json', 'r') as f:
            vertex_segmentation = json.load(f)
        
        with open('smplx_part_colors.json', 'r') as f:
            part_colors = json.load(f)
        
        print(f"✅ Loaded {len(vertex_segmentation)} parts, {len(part_colors)} colors")
        return vertex_segmentation, part_colors
        
    except FileNotFoundError as e:
        print(f"❌ Missing file: {e}")
        return None, None

def load_smplx_model():
    """Load SMPLX model once for reuse"""
    try:
        import smplx
        
        smplx_model = smplx.SMPLX(
            model_path="smplx_body_models/smplx",
            gender='neutral',
            use_pca=False,
            create_global_orient=True,
            create_body_pose=True,
            create_betas=True,
            create_left_hand_pose=True,
            create_right_hand_pose=True,
            create_expression=True,
            create_jaw_pose=True,
            create_leye_pose=True,
            create_reye_pose=True,
            create_transl=True
        )
        print("✅ SMPLX model loaded")
        return smplx_model
        
    except Exception as e:
        print(f"❌ Failed to load SMPLX model: {e}")
        return None

def generate_colored_smplx_ply(json_file, person_idx, frame_idx, output_name, 
                              smplx_model, vertex_segmentation, part_colors):
    """Generate colored SMPLX PLY and OBJ files"""
    
    # Create output directories
    ply_dir = Path("colored_meshes_ply")
    obj_dir = Path("colored_meshes_obj")
    ply_dir.mkdir(exist_ok=True)
    obj_dir.mkdir(exist_ok=True)
    
    ply_file = ply_dir / f"{output_name}.ply"
    obj_file = obj_dir / f"{output_name}.obj"
    
    # Skip if both already exist
    if ply_file.exists() and obj_file.exists():
        return True
    
    try:
        # Load JSON data
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        # Extract parameters
        params = {}
        for key in data.keys():
            if len(data[key]) > person_idx and len(data[key][person_idx]) > frame_idx:
                params[key] = np.array(data[key][person_idx][frame_idx])
            else:
                return False
        
        # Convert rotation matrices to axis-angle
        def rotmat_to_axis_angle(rotmat):
            if rotmat.shape[-2:] == (3, 3):
                original_shape = rotmat.shape[:-2]
                rotmat_flat = rotmat.reshape(-1, 3, 3)
                axis_angles = []
                for i in range(rotmat_flat.shape[0]):
                    rot = Rotation.from_matrix(rotmat_flat[i])
                    axis_angles.append(rot.as_rotvec())
                return np.array(axis_angles).reshape(*original_shape, 3)
            return rotmat
        
        # Prepare tensor parameters
        tensor_params = {
            'transl': torch.tensor(params['transl'], dtype=torch.float32).unsqueeze(0),
            'betas': torch.tensor(params['betas'], dtype=torch.float32).unsqueeze(0),
            'expression': torch.tensor(params['expression'], dtype=torch.float32).unsqueeze(0),
            'global_orient': torch.tensor(rotmat_to_axis_angle(params['global_orient']), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
            'body_pose': torch.tensor(rotmat_to_axis_angle(params['body_pose']), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
            'left_hand_pose': torch.tensor(rotmat_to_axis_angle(params['left_hand_pose']), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
            'right_hand_pose': torch.tensor(rotmat_to_axis_angle(params['right_hand_pose']), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
            'jaw_pose': torch.tensor(rotmat_to_axis_angle(params['jaw_pose']), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
            'leye_pose': torch.tensor(rotmat_to_axis_angle(params['leye_pose']), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
            'reye_pose': torch.tensor(rotmat_to_axis_angle(params['reye_pose']), dtype=torch.float32).unsqueeze(0).reshape(1, -1)
        }
        
        # Generate mesh
        with torch.no_grad():
            smplx_output = smplx_model(**tensor_params, return_verts=True)
        
        vertices = smplx_output.vertices[0].cpu().numpy()
        # Explicitly cast to int32 to avoid any uint32 overflow issues in face writers
        faces = smplx_model.faces.astype(np.int32)
        
        # Sanity-check faces: all indices must be within [0, len(vertices))
        assert faces.min() >= 0 and faces.max() < len(vertices), \
            f"Face index out of range: min={faces.min()}, max={faces.max()}, num_verts={len(vertices)}"
        
        # Assign per-vertex colors (uint8 0-255 for PLY; will convert to 0-1 float for OBJ)
        vertex_colors = np.full((len(vertices), 3), [180, 180, 180], dtype=np.uint8)
        
        for part_name, vertex_indices in vertex_segmentation.items():
            if part_name in part_colors:
                color = part_colors[part_name]
                
                if isinstance(color, list) and len(color) == 3:
                    if all(c <= 1.0 for c in color):
                        color = [int(c * 255) for c in color]
                    else:
                        color = [int(c) for c in color]
                else:
                    color = [180, 180, 180]
                
                color = [max(0, min(255, c)) for c in color]
                
                valid_indices = [idx for idx in vertex_indices if 0 <= idx < len(vertices)]
                if valid_indices:
                    vertex_colors[valid_indices] = color
        
        # ── Write PLY file ──────────────────────────────────────────────────────
        if not ply_file.exists():
            with open(ply_file, 'w') as f:
                f.write("ply\n")
                f.write("format ascii 1.0\n")
                f.write(f"element vertex {len(vertices)}\n")
                f.write("property float x\n")
                f.write("property float y\n")
                f.write("property float z\n")
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
                f.write(f"element face {len(faces)}\n")
                f.write("property list uchar int vertex_indices\n")
                f.write("end_header\n")
                for i, vertex in enumerate(vertices):
                    c = vertex_colors[i]
                    f.write(f"{vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} {c[0]} {c[1]} {c[2]}\n")
                for face in faces:
                    f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
        
        # ── Write OBJ file (vertex colors as v x y z r g b, faces are 1-based) ─
        if not obj_file.exists():
            with open(obj_file, 'w') as f:
                f.write(f"# CHI3D SMPLX mesh – {output_name}\n")
                f.write(f"# Vertices: {len(vertices)}  Faces: {len(faces)}\n")
                # Vertex lines: v x y z r g b  (r,g,b in 0.0–1.0 float range)
                for i, vertex in enumerate(vertices):
                    c = vertex_colors[i]
                    r, g, b = c[0] / 255.0, c[1] / 255.0, c[2] / 255.0
                    f.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} {r:.6f} {g:.6f} {b:.6f}\n")
                f.write("\n")
                # Face lines: OBJ indices are 1-based
                for face in faces:
                    f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
        
        return True
        
    except Exception as e:
        print(f"    ❌ Error: {e}")
        return False

def process_all_subjects():
    """Process all CHI3D subjects and their JSON files"""
    
    print("🚀 Batch Processing All CHI3D Files")
    print("=" * 40)
    
    # Load shared resources once
    print("📂 Loading shared resources...")
    vertex_segmentation, part_colors = load_segmentation_and_colors()
    if not vertex_segmentation or not part_colors:
        return
    
    smplx_model = load_smplx_model()
    if not smplx_model:
        return
    
    # Find all subject directories
    datasets_path = Path("datasets/chi3d/train")
    if not datasets_path.exists():
        print(f"❌ Dataset path not found: {datasets_path}")
        return
    
    subjects = [d for d in datasets_path.iterdir() if d.is_dir() and d.name.startswith('s')]
    subjects.sort()  # Sort for consistent processing order
    
    print(f"📂 Found {len(subjects)} subjects: {[s.name for s in subjects]}")
    
    if not subjects:
        print("❌ No subjects found!")
        return
    
    total_processed = 0
    total_skipped = 0
    total_failed = 0
    
    # Process each subject
    for subject_dir in subjects:
        smplx_dir = subject_dir / "smplx"
        if not smplx_dir.exists():
            print(f"⚠️  No smplx directory for {subject_dir.name}")
            continue
        
        # Find all JSON files
        json_files = list(smplx_dir.glob("*.json"))
        json_files.sort()  # Sort for consistent processing
        
        print(f"\n📂 Processing {subject_dir.name}: {len(json_files)} JSON files")
        
        subject_processed = 0
        
        for json_file in json_files:
            try:
                # Load JSON to determine number of people
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                if not data or not isinstance(data, dict):
                    print(f"    ⚠️  Invalid JSON: {json_file.name}")
                    continue
                
                # Get number of people
                first_key = list(data.keys())[0]
                num_people = len(data[first_key]) if isinstance(data[first_key], list) else 1
                
                # Process each person (first frame only)
                for person_idx in range(num_people):
                    frame_idx = 0  # Always use first frame
                    
                    # Create output name
                    action_name = json_file.stem.replace(' ', '_').replace('-', '_')
                    output_name = f"{subject_dir.name}_{action_name}_person{person_idx}_frame{frame_idx}"
                    
                    # Generate colored mesh
                    success = generate_colored_smplx_ply(
                        json_file, person_idx, frame_idx, output_name,
                        smplx_model, vertex_segmentation, part_colors
                    )
                    
                    if success:
                        total_processed += 1
                        subject_processed += 1
                    else:
                        total_failed += 1
                
                # Progress update
                if subject_processed > 0 and subject_processed % 20 == 0:
                    print(f"    ✅ {subject_processed} files processed for {subject_dir.name}")
                
            except Exception as e:
                print(f"    ❌ Error processing {json_file.name}: {e}")
                total_failed += 1
                continue
        
        print(f"    ✅ {subject_dir.name} completed: {subject_processed} files processed")
    
    # Final statistics
    print(f"\n🎉 Batch Processing Completed!")
    print(f"📊 Statistics:")
    print(f"   ✅ Successfully processed: {total_processed}")
    print(f"   ❌ Failed: {total_failed}")
    
    # Show PLY file count and size
    ply_dir = Path("colored_meshes_ply")
    if ply_dir.exists():
        ply_files = list(ply_dir.glob("*.ply"))
        if ply_files:
            total_size = sum(f.stat().st_size for f in ply_files)
            print(f"   📁 PLY output: colored_meshes_ply/")
            print(f"   📈 PLY files created: {len(ply_files)}")
            print(f"   💾 PLY total size: {total_size / (1024*1024):.1f} MB")
        else:
            print(f"   ⚠️  No PLY files found in colored_meshes_ply/")
    
    # Show OBJ file count and size
    obj_dir = Path("colored_meshes_obj")
    if obj_dir.exists():
        obj_files = list(obj_dir.glob("*.obj"))
        if obj_files:
            total_size = sum(f.stat().st_size for f in obj_files)
            print(f"   � OBJ output: colored_meshes_obj/")
            print(f"   �📈 OBJ files created: {len(obj_files)}")
            print(f"   💾 OBJ total size: {total_size / (1024*1024):.1f} MB")
        else:
            print(f"   ⚠️  No OBJ files found in colored_meshes_obj/")

def main():
    """Main function"""
    try:
        process_all_subjects()
    except KeyboardInterrupt:
        print("\n⚠️  Processing interrupted by user")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    main()