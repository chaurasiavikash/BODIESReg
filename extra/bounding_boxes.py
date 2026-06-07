import open3d as o3d
import numpy as np
import trimesh

def analyze_reference_geometry(reference_path):
    """
    Load the reference geometry and split into connected components.
    Visualize each component with its bounding box.
    """
    # Load with trimesh (better at splitting components)
    mesh = trimesh.load(reference_path)
    
    print(f"Total vertices: {len(mesh.vertices)}")
    print(f"Total faces: {len(mesh.faces)}")
    
    # Split into connected components
    components = mesh.split(only_watertight=False)
    print(f"\nFound {len(components)} connected components:")
    
    component_info = []
    for i, comp in enumerate(components):
        bbox_min = comp.vertices.min(axis=0)
        bbox_max = comp.vertices.max(axis=0)
        extent = bbox_max - bbox_min
        volume = np.prod(extent)
        
        info = {
            'index': i,
            'vertices': len(comp.vertices),
            'faces': len(comp.faces),
            'bbox_min': bbox_min,
            'bbox_max': bbox_max,
            'extent': extent,
            'volume': volume,
            'center': (bbox_min + bbox_max) / 2
        }
        component_info.append(info)
        
        print(f"\n  Component {i}:")
        print(f"    Vertices: {len(comp.vertices)}")
        print(f"    Faces: {len(comp.faces)}")
        print(f"    Bounding box min: [{bbox_min[0]:.2f}, {bbox_min[1]:.2f}, {bbox_min[2]:.2f}]")
        print(f"    Bounding box max: [{bbox_max[0]:.2f}, {bbox_max[1]:.2f}, {bbox_max[2]:.2f}]")
        print(f"    Extent (size): [{extent[0]:.2f}, {extent[1]:.2f}, {extent[2]:.2f}]")
        print(f"    Center: [{info['center'][0]:.2f}, {info['center'][1]:.2f}, {info['center'][2]:.2f}]")
    
    return components, component_info

import numpy as np
import trimesh
import plotly.graph_objects as go


def visualize_components_with_bboxes(reference_path, output_html="components_visualization.html"):
    """
    Visualize the reference geometry with each component in a different color
    and show bounding boxes using Plotly.
    """
    mesh = trimesh.load(reference_path)
    components = mesh.split(only_watertight=False)
    
    # Colors for different components
    colors = ['red', 'green', 'blue', 'yellow', 'magenta', 'cyan']
    color_names = ['Red', 'Green', 'Blue', 'Yellow', 'Magenta', 'Cyan']
    
    fig = go.Figure()
    
    for i, comp in enumerate(components):
        color = colors[i % len(colors)]
        verts = comp.vertices
        faces = comp.faces
        
        # Add mesh component
        fig.add_trace(go.Mesh3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color=color,
            opacity=0.7,
            name=f'Component {i}'
        ))
        
        # Create bounding box
        bbox_min = verts.min(axis=0)
        bbox_max = verts.max(axis=0)
        
        # Bounding box corners
        corners = np.array([
            [bbox_min[0], bbox_min[1], bbox_min[2]],
            [bbox_max[0], bbox_min[1], bbox_min[2]],
            [bbox_max[0], bbox_max[1], bbox_min[2]],
            [bbox_min[0], bbox_max[1], bbox_min[2]],
            [bbox_min[0], bbox_min[1], bbox_max[2]],
            [bbox_max[0], bbox_min[1], bbox_max[2]],
            [bbox_max[0], bbox_max[1], bbox_max[2]],
            [bbox_min[0], bbox_max[1], bbox_max[2]],
        ])
        
        # Bounding box edges
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom
            [4, 5], [5, 6], [6, 7], [7, 4],  # Top
            [0, 4], [1, 5], [2, 6], [3, 7]   # Vertical
        ]
        
        for edge in edges:
            fig.add_trace(go.Scatter3d(
                x=[corners[edge[0], 0], corners[edge[1], 0]],
                y=[corners[edge[0], 1], corners[edge[1], 1]],
                z=[corners[edge[0], 2], corners[edge[1], 2]],
                mode='lines',
                line=dict(color=color, width=4),
                showlegend=False
            ))
        
        # Add center marker
        center = verts.mean(axis=0)
        fig.add_trace(go.Scatter3d(
            x=[center[0]],
            y=[center[1]],
            z=[center[2]],
            mode='markers',
            marker=dict(size=8, color=color, symbol='diamond'),
            name=f'Center {i}',
            showlegend=False
        ))
    
    # Print info
    print(f"\nVisualization colors:")
    for i in range(len(components)):
        color_name = color_names[i % 6]
        bbox_min = components[i].vertices.min(axis=0)
        bbox_max = components[i].vertices.max(axis=0)
        print(f"  Component {i}: {color_name}")
        print(f"    Vertices: {len(components[i].vertices)}")
        print(f"    BBox Min: [{bbox_min[0]:.1f}, {bbox_min[1]:.1f}, {bbox_min[2]:.1f}]")
        print(f"    BBox Max: [{bbox_max[0]:.1f}, {bbox_max[1]:.1f}, {bbox_max[2]:.1f}]")
    
    # Layout
    fig.update_layout(
        title="Components with Bounding Boxes",
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        ),
        showlegend=True
    )
    
    # Save and show
    fig.write_html(output_html)
    print(f"\nSaved to: {output_html}")
    print("Open this file in your web browser to interact with the 3D view")
    
    return fig



# Run analysis
reference_path = "/scratch/vchaurasia/SkinMeshes/003/3DScan_003/3DScan_003_03/chair_footrest.obj" # Adjust path

print("="*60)
print("ANALYZING REFERENCE GEOMETRY")
print("="*60)

components, component_info = analyze_reference_geometry(reference_path)

print("\n" + "="*60)
print("VISUALIZING COMPONENTS")
print("="*60)

visualize_components_with_bboxes(reference_path)