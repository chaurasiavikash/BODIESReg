import vtk
import numpy as np
import os
from pathlib import Path

class VTKToOBJConverter:
    """
    Convert VTK files to OBJ format while preserving colors and visual properties
    for visualization in Blender.
    """
    
    def __init__(self):
        self.reader = None
        self.mesh = None
        
    def read_vtk_file(self, vtk_file_path):
        """
        Read VTK file and extract mesh data.
        
        Parameters:
        -----------
        vtk_file_path : str
            Path to the VTK file
            
        Returns:
        --------
        bool
            True if successful, False otherwise
        """
        try:
            # Determine VTK file type and use appropriate reader
            file_extension = Path(vtk_file_path).suffix.lower()
            
            if file_extension == '.vtk':
                # Legacy VTK format
                self.reader = vtk.vtkPolyDataReader()
            elif file_extension == '.vtp':
                # VTK XML PolyData format
                self.reader = vtk.vtkXMLPolyDataReader()
            elif file_extension == '.vtu':
                # VTK XML Unstructured Grid format
                self.reader = vtk.vtkXMLUnstructuredGridReader()
            elif file_extension == '.vts':
                # VTK XML Structured Grid format
                self.reader = vtk.vtkXMLStructuredGridReader()
            else:
                print(f"Unsupported file format: {file_extension}")
                return False
            
            # Read the file
            self.reader.SetFileName(vtk_file_path)
            self.reader.Update()
            
            # Get the output
            output = self.reader.GetOutput()
            
            # Convert to PolyData if necessary
            if isinstance(output, vtk.vtkPolyData):
                self.mesh = output
            else:
                # Convert to surface mesh
                geometry_filter = vtk.vtkGeometryFilter()
                geometry_filter.SetInputData(output)
                geometry_filter.Update()
                self.mesh = geometry_filter.GetOutput()
            
            print(f"Successfully loaded VTK file: {vtk_file_path}")
            print(f"Number of points: {self.mesh.GetNumberOfPoints()}")
            print(f"Number of cells: {self.mesh.GetNumberOfCells()}")
            
            return True
            
        except Exception as e:
            print(f"Error reading VTK file: {e}")
            return False
    
    def extract_vertices(self):
        """
        Extract vertex coordinates from the mesh.
        
        Returns:
        --------
        numpy.ndarray
            Array of vertex coordinates (N x 3)
        """
        if not self.mesh:
            return None
            
        points = self.mesh.GetPoints()
        num_points = points.GetNumberOfPoints()
        
        vertices = np.zeros((num_points, 3))
        for i in range(num_points):
            point = points.GetPoint(i)
            vertices[i] = [point[0], point[1], point[2]]
            
        return vertices
    
    def extract_faces(self):
        """
        Extract face indices from the mesh.
        
        Returns:
        --------
        list
            List of face indices (each face is a list of vertex indices)
        """
        if not self.mesh:
            return None
            
        faces = []
        for i in range(self.mesh.GetNumberOfCells()):
            cell = self.mesh.GetCell(i)
            if cell.GetNumberOfPoints() >= 3:  # Only process faces with 3+ vertices
                face = []
                for j in range(cell.GetNumberOfPoints()):
                    face.append(cell.GetPointId(j))
                faces.append(face)
                
        return faces
    
    def extract_vertex_colors(self):
        """
        Extract vertex colors from the mesh.
        
        Returns:
        --------
        numpy.ndarray or None
            Array of vertex colors (N x 3) in RGB format [0-1], or None if no colors
        """
        if not self.mesh:
            return None
            
        point_data = self.mesh.GetPointData()
        
        # Try to get colors from different possible arrays
        color_arrays = []
        for i in range(point_data.GetNumberOfArrays()):
            array_name = point_data.GetArrayName(i)
            array = point_data.GetArray(i)
            
            # Look for color-related arrays
            if (array_name and any(keyword in array_name.lower() 
                                 for keyword in ['color', 'rgb', 'scalar'])) or array.GetNumberOfComponents() == 3:
                color_arrays.append((array_name, array))
        
        # Also check scalars
        scalars = point_data.GetScalars()
        if scalars:
            color_arrays.append(("scalars", scalars))
        
        if not color_arrays:
            print("No color data found in VTK file")
            return None
        
        # Use the first suitable color array
        array_name, color_array = color_arrays[0]
        print(f"Using color array: {array_name}")
        
        num_points = self.mesh.GetNumberOfPoints()
        num_components = color_array.GetNumberOfComponents()
        
        colors = np.zeros((num_points, 3))
        
        for i in range(num_points):
            if num_components == 1:
                # Scalar data - convert to grayscale
                value = color_array.GetValue(i)
                # Normalize if needed
                if value > 1.0:
                    value = value / 255.0
                colors[i] = [value, value, value]
            elif num_components >= 3:
                # RGB data
                rgb = [color_array.GetComponent(i, j) for j in range(3)]
                # Normalize if values are in 0-255 range
                if max(rgb) > 1.0:
                    rgb = [c / 255.0 for c in rgb]
                colors[i] = rgb[:3]
        
        return colors
    
    def extract_texture_coordinates(self):
        """
        Extract texture coordinates from the mesh.
        
        Returns:
        --------
        numpy.ndarray or None
            Array of texture coordinates (N x 2), or None if no texture coordinates
        """
        if not self.mesh:
            return None
            
        point_data = self.mesh.GetPointData()
        
        # Look for texture coordinate arrays
        for i in range(point_data.GetNumberOfArrays()):
            array_name = point_data.GetArrayName(i)
            array = point_data.GetArray(i)
            
            if (array_name and 'tex' in array_name.lower()) or array.GetNumberOfComponents() == 2:
                num_points = self.mesh.GetNumberOfPoints()
                tex_coords = np.zeros((num_points, 2))
                
                for j in range(num_points):
                    tex_coords[j] = [array.GetComponent(j, 0), array.GetComponent(j, 1)]
                
                print(f"Found texture coordinates: {array_name}")
                return tex_coords
        
        print("No texture coordinates found")
        return None
    
    def write_obj_file(self, obj_file_path, include_colors=True, include_texture_coords=True):
        """
        Write mesh data to OBJ file format.
        
        Parameters:
        -----------
        obj_file_path : str
            Path for the output OBJ file
        include_colors : bool
            Whether to include vertex colors in the OBJ file
        include_texture_coords : bool
            Whether to include texture coordinates
        """
        if not self.mesh:
            print("No mesh data available. Load a VTK file first.")
            return False
        
        try:
            # Extract mesh data
            vertices = self.extract_vertices()
            faces = self.extract_faces()
            vertex_colors = self.extract_vertex_colors() if include_colors else None
            tex_coords = self.extract_texture_coordinates() if include_texture_coords else None
            
            # Write OBJ file
            with open(obj_file_path, 'w') as f:
                f.write("# OBJ file converted from VTK\n")
                f.write(f"# Original VTK file vertices: {len(vertices)}\n")
                f.write(f"# Original VTK file faces: {len(faces)}\n\n")
                
                # Write vertices with colors (if available)
                for i, vertex in enumerate(vertices):
                    if vertex_colors is not None:
                        # OBJ doesn't have standard vertex colors, but some software supports this extension
                        f.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} "
                               f"{vertex_colors[i][0]:.6f} {vertex_colors[i][1]:.6f} {vertex_colors[i][2]:.6f}\n")
                    else:
                        f.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
                
                # Write texture coordinates
                if tex_coords is not None:
                    f.write("\n")
                    for tex_coord in tex_coords:
                        f.write(f"vt {tex_coord[0]:.6f} {tex_coord[1]:.6f}\n")
                
                # Write faces
                f.write("\n")
                for face in faces:
                    if tex_coords is not None:
                        # Include texture coordinate indices
                        face_str = "f " + " ".join([f"{idx+1}/{idx+1}" for idx in face])
                    else:
                        # Just vertex indices
                        face_str = "f " + " ".join([str(idx+1) for idx in face])
                    f.write(face_str + "\n")
            
            print(f"Successfully wrote OBJ file: {obj_file_path}")
            
            # Also create a material file if colors are present
            if vertex_colors is not None:
                self.write_mtl_file(obj_file_path, vertex_colors)
            
            return True
            
        except Exception as e:
            print(f"Error writing OBJ file: {e}")
            return False
    
    def write_mtl_file(self, obj_file_path, vertex_colors):
        """
        Write a material file (.mtl) for the OBJ file with vertex color information.
        
        Parameters:
        -----------
        obj_file_path : str
            Path of the OBJ file (MTL file will have same name with .mtl extension)
        vertex_colors : numpy.ndarray
            Array of vertex colors
        """
        mtl_file_path = obj_file_path.replace('.obj', '.mtl')
        obj_filename = os.path.basename(obj_file_path)
        
        try:
            with open(mtl_file_path, 'w') as f:
                f.write("# Material file for VTK to OBJ conversion\n")
                f.write("# This file contains average color information\n\n")
                
                # Calculate average color
                avg_color = np.mean(vertex_colors, axis=0)
                
                f.write("newmtl vertex_colors\n")
                f.write(f"Kd {avg_color[0]:.6f} {avg_color[1]:.6f} {avg_color[2]:.6f}\n")
                f.write("Ka 0.2 0.2 0.2\n")  # Ambient
                f.write("Ks 0.8 0.8 0.8\n")  # Specular
                f.write("Ns 50.0\n")          # Shininess
                f.write("illum 2\n")          # Illumination model
            
            # Update OBJ file to reference the material
            with open(obj_file_path, 'r') as f:
                content = f.read()
            
            # Add material reference at the beginning
            mtl_reference = f"mtllib {os.path.basename(mtl_file_path)}\n"
            mtl_reference += "usemtl vertex_colors\n\n"
            
            # Find where to insert the material reference (after comments, before vertices)
            lines = content.split('\n')
            insert_index = 0
            for i, line in enumerate(lines):
                if line.startswith('v '):
                    insert_index = i
                    break
            
            lines.insert(insert_index, "usemtl vertex_colors")
            lines.insert(insert_index, f"mtllib {os.path.basename(mtl_file_path)}")
            
            with open(obj_file_path, 'w') as f:
                f.write('\n'.join(lines))
            
            print(f"Created material file: {mtl_file_path}")
            
        except Exception as e:
            print(f"Error creating material file: {e}")
    
    def convert_vtk_to_obj(self, vtk_file_path, obj_file_path=None, 
                          include_colors=True, include_texture_coords=True):
        """
        Complete conversion from VTK to OBJ format.
        
        Parameters:
        -----------
        vtk_file_path : str
            Path to the input VTK file
        obj_file_path : str, optional
            Path for the output OBJ file. If None, uses same name as VTK file
        include_colors : bool
            Whether to preserve color information
        include_texture_coords : bool
            Whether to preserve texture coordinates
            
        Returns:
        --------
        bool
            True if conversion successful, False otherwise
        """
        # Set default output path
        if obj_file_path is None:
            obj_file_path = vtk_file_path.replace('.vtk', '.obj').replace('.vtp', '.obj').replace('.vtu', '.obj')
        
        # Read VTK file
        if not self.read_vtk_file(vtk_file_path):
            return False
        
        # Write OBJ file
        return self.write_obj_file(obj_file_path, include_colors, include_texture_coords)

def convert_vtk_to_obj_simple(vtk_file_path, obj_file_path=None):
    """
    Simple function to convert VTK to OBJ with color preservation.
    
    Parameters:
    -----------
    vtk_file_path : str
        Path to the input VTK file
    obj_file_path : str, optional
        Path for the output OBJ file
        
    Returns:
    --------
    bool
        True if successful, False otherwise
    """
    converter = VTKToOBJConverter()
    return converter.convert_vtk_to_obj(vtk_file_path, obj_file_path)

# Example usage
if __name__ == "__main__":
    # Example 1: Simple conversion
    vtk_file = "input_mesh.vtk"
    obj_file = "output_mesh.obj"
    
    # Check if input file exists
    if os.path.exists(vtk_file):
        success = convert_vtk_to_obj_simple(vtk_file, obj_file)
        if success:
            print(f"Conversion completed! Output saved to: {obj_file}")
        else:
            print("Conversion failed!")
    else:
        print(f"Input file not found: {vtk_file}")
    
    # Example 2: Advanced usage with custom options
    converter = VTKToOBJConverter()
    
    # Load VTK file
    if converter.read_vtk_file("example.vtk"):
        # Convert with all features enabled
        converter.write_obj_file("output_with_colors.obj", 
                               include_colors=True, 
                               include_texture_coords=True)
        
        # Convert without colors
        converter.write_obj_file("output_geometry_only.obj", 
                               include_colors=False, 
                               include_texture_coords=False)
    
    # Example 3: Batch conversion
    vtk_files = ["mesh1.vtk", "mesh2.vtp", "mesh3.vtu"]
    
    for vtk_file in vtk_files:
        if os.path.exists(vtk_file):
            print(f"\nConverting {vtk_file}...")
            success = convert_vtk_to_obj_simple(vtk_file)
            if success:
                print(f"✓ Converted {vtk_file}")
            else:
                print(f"✗ Failed to convert {vtk_file}")
        else:
            print(f"File not found: {vtk_file}")




import vtk
import numpy as np
import os

def save_vtk_to_obj(vtk_data, output_path, include_colors=True):
    """
    Save a VTK variable (object) to OBJ file format with color preservation.
    
    Parameters:
    -----------
    vtk_data : vtk object
        VTK data object (vtkPolyData, vtkUnstructuredGrid, etc.)
    output_path : str
        Path for the output OBJ file
    include_colors : bool
        Whether to include vertex colors
    """
    
    # Convert to PolyData if necessary
    if isinstance(vtk_data, vtk.vtkPolyData):
        mesh = vtk_data
    else:
        # Convert to surface mesh
        geometry_filter = vtk.vtkGeometryFilter()
        geometry_filter.SetInputData(vtk_data)
        geometry_filter.Update()
        mesh = geometry_filter.GetOutput()
    
    # Extract vertices
    points = mesh.GetPoints()
    num_points = points.GetNumberOfPoints()
    vertices = []
    for i in range(num_points):
        point = points.GetPoint(i)
        vertices.append([point[0], point[1], point[2]])
    
    # Extract faces
    faces = []
    for i in range(mesh.GetNumberOfCells()):
        cell = mesh.GetCell(i)
        if cell.GetNumberOfPoints() >= 3:
            face = []
            for j in range(cell.GetNumberOfPoints()):
                face.append(cell.GetPointId(j))
            faces.append(face)
    
    # Extract colors if available
    vertex_colors = None
    if include_colors:
        point_data = mesh.GetPointData()
        
        # Try to find color data
        color_array = None
        
        # Check scalars first
        if point_data.GetScalars():
            color_array = point_data.GetScalars()
        else:
            # Look for arrays with color-related names
            for i in range(point_data.GetNumberOfArrays()):
                array_name = point_data.GetArrayName(i)
                if array_name and any(keyword in array_name.lower() 
                                    for keyword in ['color', 'rgb', 'scalar']):
                    color_array = point_data.GetArray(i)
                    break
        
        if color_array:
            vertex_colors = []
            num_components = color_array.GetNumberOfComponents()
            
            for i in range(num_points):
                if num_components == 1:
                    # Scalar to grayscale
                    value = color_array.GetValue(i)
                    if value > 1.0:
                        value = value / 255.0
                    vertex_colors.append([value, value, value])
                elif num_components >= 3:
                    # RGB data
                    rgb = [color_array.GetComponent(i, j) for j in range(3)]
                    if max(rgb) > 1.0:
                        rgb = [c / 255.0 for c in rgb]
                    vertex_colors.append(rgb[:3])
    
    # Write OBJ file
    with open(output_path, 'w') as f:
        f.write("# OBJ file generated from VTK data\n")
        f.write(f"# Vertices: {len(vertices)}\n")
        f.write(f"# Faces: {len(faces)}\n\n")
        
        # Write vertices with colors if available
        for i, vertex in enumerate(vertices):
            if vertex_colors:
                f.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} "
                       f"{vertex_colors[i][0]:.6f} {vertex_colors[i][1]:.6f} {vertex_colors[i][2]:.6f}\n")
            else:
                f.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
        
        # Write faces
        f.write("\n")
        for face in faces:
            face_str = "f " + " ".join([str(idx + 1) for idx in face])
            f.write(face_str + "\n")
    
    print(f"Saved VTK data to: {output_path}")
    print(f"Vertices: {len(vertices)}, Faces: {len(faces)}")
    if vertex_colors:
        print("Colors preserved in OBJ file")

# Simple usage function
def vtk_to_obj(vtk_variable, filename):
    """
    Simple function to save VTK variable to OBJ file.
    
    Parameters:
    -----------
    vtk_variable : vtk object
        Your VTK data object
    filename : str
        Output filename (e.g., "mesh.obj")
    """
    save_vtk_to_obj(vtk_variable, filename, include_colors=True)



def save_aligned_vtk_as_obj(original_vtk_path, aligned_vertices, output_obj_path, verbose=True):
    """
    Save aligned vertices as OBJ while preserving original face structure from VTK file.
    This mirrors the approach used in visualize_two_vtk_meshes.
    
    Args:
        original_vtk_path: Path to original VTK file (to get faces)
        aligned_vertices: New vertex positions as numpy array
        output_obj_path: Output OBJ file path
        verbose: Print progress info
    """
    
    def load_vtk_with_faces(file_path):
        """Load VTK file and return vertices and faces - same as visualize_two_vtk_meshes"""
        # Try PyVista first (best for VTK files)
        try:
            import pyvista as pv
            mesh = pv.read(file_path)
            
            vertices = mesh.points
            
            # Extract triangular faces
            faces = []
            if mesh.n_cells > 0:
                i = 0
                while i < len(mesh.faces):
                    n_vertices = mesh.faces[i]
                    if n_vertices == 3:  # Triangle
                        faces.append(mesh.faces[i+1:i+4])
                    elif n_vertices == 4:  # Quad - split into triangles
                        quad = mesh.faces[i+1:i+5]
                        faces.append([quad[0], quad[1], quad[2]])
                        faces.append([quad[0], quad[2], quad[3]])
                    i += n_vertices + 1
            
            if verbose:
                print(f"PyVista loaded: {len(vertices)} vertices, {len(faces)} faces")
            
            return vertices, np.array(faces) if faces else None
            
        except ImportError:
            if verbose:
                print("PyVista not available, trying VTK library...")
        except Exception as e:
            if verbose:
                print(f"PyVista loading failed: {e}")
        
        # Try VTK library directly
        try:
            import vtk
            from vtk.util.numpy_support import vtk_to_numpy
            
            reader = vtk.vtkPolyDataReader()
            reader.SetFileName(file_path)
            reader.Update()
            
            polydata = reader.GetOutput()
            
            # Get vertices
            points = polydata.GetPoints()
            vertices = vtk_to_numpy(points.GetData()) if points else None
            
            # Get faces
            faces = None
            if polydata.GetNumberOfCells() > 0:
                cells = polydata.GetPolys()
                if cells.GetNumberOfCells() > 0:
                    cells.InitTraversal()
                    faces_list = []
                    
                    for i in range(cells.GetNumberOfCells()):
                        cell = vtk.vtkIdList()
                        cells.GetNextCell(cell)
                        
                        if cell.GetNumberOfIds() == 3:  # Triangle
                            faces_list.append([cell.GetId(j) for j in range(3)])
                        elif cell.GetNumberOfIds() == 4:  # Quad
                            quad = [cell.GetId(j) for j in range(4)]
                            faces_list.append([quad[0], quad[1], quad[2]])
                            faces_list.append([quad[0], quad[2], quad[3]])
                    
                    faces = np.array(faces_list) if faces_list else None
            
            if verbose and vertices is not None:
                face_count = len(faces) if faces is not None else 0
                print(f"VTK library loaded: {len(vertices)} vertices, {face_count} faces")
            
            return vertices, faces
            
        except ImportError:
            if verbose:
                print("VTK library not available")
        except Exception as e:
            if verbose:
                print(f"VTK library loading failed: {e}")
        
        raise ValueError(f"Could not load mesh from VTK file: {file_path}")
    
    # Load original VTK to get face connectivity
    if verbose:
        print(f"Loading original VTK file to extract faces: {original_vtk_path}")
    
    original_vertices, faces = load_vtk_with_faces(original_vtk_path)
    
    if faces is None or len(faces) == 0:
        if verbose:
            print("Warning: No faces found in original VTK file. Creating point cloud OBJ.")
        faces = None
    
    # Ensure aligned_vertices is numpy array
    aligned_vertices = np.asarray(aligned_vertices)
    
    # Verify vertex count matches
    if len(original_vertices) != len(aligned_vertices):
        raise ValueError(f"Vertex count mismatch: original has {len(original_vertices)}, aligned has {len(aligned_vertices)}")
    
    # Write OBJ file
    with open(output_obj_path, 'w') as f:
        f.write("# OBJ file with aligned vertices and original face structure\n")
        f.write(f"# Vertices: {len(aligned_vertices)}\n")
        if faces is not None:
            f.write(f"# Faces: {len(faces)}\n")
        f.write("\n")
        
        # Write vertices
        for vertex in aligned_vertices:
            f.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
        
        # Write faces if available
        if faces is not None:
            f.write("\n")
            for face in faces:
                face_str = "f " + " ".join([str(idx + 1) for idx in face])  # OBJ uses 1-based indexing
                f.write(face_str + "\n")
    
    if verbose:
        face_info = f" with {len(faces)} faces" if faces is not None else " (point cloud only)"
        print(f"Saved OBJ file: {output_obj_path}{face_info}")
    
    return True

# Simple wrapper function for your specific use case
def save_aligned_meshes_as_obj(template_vtk_path, target_vtk_path, 
                              template_aligned_vertices, target_aligned_vertices):
    """
    Save both aligned meshes as OBJ files.
    
    Args:
        template_vtk_path: Path to original template VTK
        target_vtk_path: Path to original target VTK  
        template_aligned_vertices: Aligned template vertices
        target_aligned_vertices: Aligned target vertices
    """
    
    print("Saving aligned meshes as OBJ files...")
    
    # Save template
    success1 = save_aligned_vtk_as_obj(
        template_vtk_path, 
        template_aligned_vertices, 
        "./template_aligned.obj",
        verbose=True
    )
    
    # Save target  
    success2 = save_aligned_vtk_as_obj(
        target_vtk_path,
        target_aligned_vertices, 
        "./target_aligned.obj",
        verbose=True
    )
    
    if success1 and success2:
        print("✓ Both OBJ files created successfully!")
        print("  - template_aligned.obj")
        print("  - target_aligned.obj")
        return True
    else:
        print("✗ Failed to create one or more OBJ files")
        return False

# Example usage:
if __name__ == "__main__":
    # Example: if you have a vtk variable called 'my_vtk_data'
    # vtk_to_obj(my_vtk_data, "output.obj")
    pass