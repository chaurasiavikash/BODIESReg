import os
import open3d as o3d
import numpy as np
import sys 



def load_mesh(file_path, verbose=True):
    """
    Load a 3D mesh from various standard formats with enhanced error checking
    
    Args:
        file_path (str): Path to the mesh file
        verbose (bool): Whether to print detailed information
        
    Returns:
        open3d.geometry.TriangleMesh or open3d.geometry.PointCloud: Loaded mesh or point cloud
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    file_extension = os.path.splitext(file_path)[1].lower()
    
    if verbose:
        print(f"Loading file: {file_path}")
        print(f"File extension detected: {file_extension}")
    
    # For VTK files, use additional methods if Open3D fails
    if file_extension == '.vtk':
        try:
            # First try Open3D's built-in reader
            mesh = o3d.io.read_triangle_mesh(file_path)
            
            if len(mesh.vertices) > 0:
                if verbose:
                    print(f"Successfully loaded as triangle mesh with {len(mesh.vertices)} vertices")
                return mesh
            
            # If mesh has no vertices, try as point cloud
            pcd = o3d.io.read_point_cloud(file_path)
            if len(pcd.points) > 0:
                if verbose:
                    print(f"Successfully loaded as point cloud with {len(pcd.points)} points")
                return pcd
                
            # If both fail, try PyVista for VTK files
            try:
                import pyvista as pv
                if verbose:
                    print("Attempting to load with PyVista...")
                
                mesh_pv = pv.read(file_path)
                
                if mesh_pv.n_points > 0:
                    # Convert PyVista mesh to Open3D
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(mesh_pv.points)
                    
                    if verbose:
                        print(f"Successfully loaded with PyVista: {mesh_pv.n_points} points")
                        
                    # If we have faces, convert to triangle mesh
                    if mesh_pv.n_cells > 0 and hasattr(mesh_pv, 'faces'):
                        try:
                            mesh = o3d.geometry.TriangleMesh()
                            mesh.vertices = o3d.utility.Vector3dVector(mesh_pv.points)
                            
                            # Extract triangular faces
                            faces = []
                            i = 0
                            while i < len(mesh_pv.faces):
                                n_vertices_in_face = mesh_pv.faces[i]
                                if n_vertices_in_face == 3:  # Triangle
                                    faces.append(mesh_pv.faces[i+1:i+4])
                                i += n_vertices_in_face + 1
                                
                            if faces:
                                mesh.triangles = o3d.utility.Vector3iVector(np.array(faces))
                                if verbose:
                                    print(f"Converted to triangle mesh with {len(faces)} faces")
                                return mesh
                        except Exception as e:
                            if verbose:
                                print(f"Could not convert to triangle mesh: {e}")
                            
                    return pcd
            except ImportError:
                if verbose:
                    print("PyVista not available, cannot use alternative VTK loader")
            except Exception as e:
                if verbose:
                    print(f"PyVista loading failed: {e}")
            
            raise ValueError(f"The VTK file {file_path} appears to be empty or in an unsupported format")
            
        except Exception as e:
            print(f"Error loading VTK file {file_path}: {e}")
            raise
    
    # For non-VTK files, use standard Open3D loaders
    try:
        # First try to load as a mesh
        if file_extension in ['.obj', '.ply', '.stl', '.off', '.gltf']:
            mesh = o3d.io.read_triangle_mesh(file_path)
            
            # Check if the mesh has vertices
            if len(mesh.vertices) == 0:
                if verbose:
                    print(f"Warning: No vertices found in mesh. Trying to load as point cloud.")
                pcd = o3d.io.read_point_cloud(file_path)
                if len(pcd.points) == 0:
                    raise ValueError(f"Both mesh and point cloud loading failed for {file_path}")
                return pcd
            
            # Ensure normals are computed for better ICP results
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()
                
            if verbose:
                print(f"Loaded triangle mesh with {len(mesh.vertices)} vertices")
            return mesh
        
        # For formats that are typically point clouds
        elif file_extension in ['.pcd', '.pts', '.xyz']:
            pcd = o3d.io.read_point_cloud(file_path)
            if len(pcd.points) == 0:
                raise ValueError(f"Empty point cloud loaded from {file_path}")
            
            if verbose:
                print(f"Loaded point cloud with {len(pcd.points)} points")
            return pcd
        
        else:
            raise ValueError(f"Unsupported file extension: {file_extension}")
            
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        raise

def load_with_fallbacks(file_path, verbose=True):
    """
    Load a mesh or point cloud with multiple fallback methods
    
    Args:
        file_path: Path to the file
        verbose: Whether to print detailed information
        
    Returns:
        Data object (Open3D geometry or NumPy array)
    """
    # First try Open3D loader
    try:
        data = load_mesh(file_path, verbose=verbose)
        if isinstance(data, o3d.geometry.TriangleMesh) and len(data.vertices) > 0:
            return data
        if isinstance(data, o3d.geometry.PointCloud) and len(data.points) > 0:
            return data
    except Exception as e:
        if verbose:
            print(f"Standard loading failed: {e}")
    
    # If Open3D fails, try numpy direct load for VTK
    try:
        from vtk.util.numpy_support import vtk_to_numpy
        import vtk
        
        if verbose:
            print("Attempting to load with VTK library...")
            
        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(file_path)
        reader.Update()
        
        polydata = reader.GetOutput()
        points = polydata.GetPoints()
        
        if points and points.GetNumberOfPoints() > 0:
            points_array = vtk_to_numpy(points.GetData())
            
            if verbose:
                print(f"Loaded {points_array.shape[0]} points using VTK library")
                
            # Create an Open3D point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points_array)
            return pcd
    except ImportError:
        if verbose:
            print("VTK library not available for fallback loading")
    except Exception as e:
        if verbose:
            print(f"VTK direct loading failed: {e}")
    
    # Last resort - try other libraries or methods
    try:
        import meshio
        if verbose:
            print("Attempting to load with meshio...")
        
        mesh = meshio.read(file_path)
        
        if len(mesh.points) > 0:
            if verbose:
                print(f"Loaded {len(mesh.points)} points using meshio")
                
            # Convert to Open3D point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(mesh.points)
            
            # Check if we have triangular cells to make a mesh
            if len(mesh.cells) > 0:
                for cell_block in mesh.cells:
                    if cell_block.type == "triangle":
                        o3d_mesh = o3d.geometry.TriangleMesh()
                        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.points)
                        o3d_mesh.triangles = o3d.utility.Vector3iVector(cell_block.data)
                        if verbose:
                            print(f"Converted to triangle mesh with {len(cell_block.data)} faces")
                        return o3d_mesh
            
            return pcd
    except ImportError:
        if verbose:
            print("meshio library not available for fallback loading")
    except Exception as e:
        if verbose:
            print(f"meshio loading failed: {e}")
    
    raise ValueError(f"All loading methods failed for {file_path}")

def visualize_aligned_meshes(template_aligned, target, shift_distance=0, 
                            verbose=True, output_path=None, point_size=1,
                            template_color='blue', target_color='red',
                            sample_points=10000):
    """
    Create a visualization of aligned template and target meshes/point clouds.
    
    Args:
        template_aligned: Aligned template (Open3D mesh, point cloud or numpy array)
        target: Target mesh/point cloud (Open3D mesh, point cloud or numpy array)
        shift_distance: Distance to shift meshes apart for side-by-side visualization (0 for overlay)
        verbose: Whether to display the plot interactively
        output_path: Path to save the output image
        point_size: Size of points for visualization
        template_color: Color for template points
        target_color: Color for target points
        sample_points: Number of points to sample from meshes (for better visualization)
    
    Returns:
        output_path: Path where visualization was saved, if applicable
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import open3d as o3d
    
    # Helper function to convert various input types to numpy arrays of points
    def get_points_from_input(input_data, num_samples=None):
        """Convert input data to numpy array of points"""
        if input_data is None:
            print("Warning: Input data is None")
            return np.array([[0, 0, 0]])  # Return dummy point to avoid crashes
            
        if isinstance(input_data, o3d.geometry.TriangleMesh):
            # If it's a mesh, either sample points or use vertices
            if len(input_data.vertices) == 0:
                print("Warning: Mesh has no vertices")
                return np.array([[0, 0, 0]])  # Return dummy point
                
            if num_samples and num_samples > 0 and len(input_data.triangles) > 0:
                try:
                    pcd = input_data.sample_points_uniformly(number_of_points=num_samples)
                    points = np.asarray(pcd.points)
                    if len(points) > 0:
                        return points
                except Exception as e:
                    print(f"Sampling failed: {e}, using vertices instead")
            
            # Fall back to vertices
            return np.asarray(input_data.vertices)
                
        elif isinstance(input_data, o3d.geometry.PointCloud):
            # If it's a point cloud, use points directly
            points = np.asarray(input_data.points)
            if len(points) == 0:
                print("Warning: Point cloud has no points")
                return np.array([[0, 0, 0]])  # Return dummy point
            return points
            
        elif isinstance(input_data, np.ndarray):
            # If it's already a numpy array
            data = np.asarray(input_data)
            if len(data) == 0:
                print("Warning: Empty numpy array")
                return np.array([[0, 0, 0]])  # Return dummy point
                
            if len(data.shape) != 2 or data.shape[1] != 3:
                print(f"Warning: Reshaping input from {data.shape}")
                try:
                    data = np.reshape(data, (-1, 3))
                except:
                    print("Reshaping failed, returning dummy point")
                    return np.array([[0, 0, 0]])
            return data
            
        else:
            print(f"Warning: Unsupported input type: {type(input_data)}")
            return np.array([[0, 0, 0]])  # Return dummy point
    
    # Get points from both inputs
    template_points = get_points_from_input(template_aligned, sample_points)
    target_points = get_points_from_input(target, sample_points)
    
    # Check if we have valid points
    if len(template_points) <= 1 or len(target_points) <= 1:
        print("Error: Not enough points for visualization")
        if output_path:
            # Create a simple error image
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, "ERROR: Could not load points for visualization", 
                   ha='center', va='center', fontsize=14)
            plt.savefig(output_path)
            plt.close()
        return output_path
    
    print(f"Point counts: Template {template_points.shape[0]}, Target {target_points.shape[0]}")
    
    # Create figure with 3D subplot
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")
    
    # For overlay visualization (shift_distance=0), use alpha transparency
    alpha = 0.5 if shift_distance == 0 else 0.7
    
    # Plot template points (using specified color)
    points1 = template_points.copy()
    if shift_distance != 0:
        points1[:, 0] = points1[:, 0] - shift_distance/2
    ax.scatter(points1[:, 0], points1[:, 1], points1[:, 2], 
               c=template_color, s=point_size, alpha=alpha, label='Template')
    
    # Plot target points (using specified color)
    points2 = target_points.copy()
    if shift_distance != 0:
        points2[:, 0] = points2[:, 0] + shift_distance/2
    ax.scatter(points2[:, 0], points2[:, 1], points2[:, 2], 
               c=target_color, s=point_size, alpha=alpha, label='Target')
    
    # Calculate centroids
    centroid_1 = np.mean(template_points, axis=0)
    centroid_2 = np.mean(target_points, axis=0)
    
    # Create distance metrics for comparison
    distance = np.linalg.norm(centroid_1 - centroid_2)
    
    # Adjust centroid x-coordinates for shifted visualization
    centroid_1_shifted = centroid_1.copy()
    centroid_2_shifted = centroid_2.copy()
    if shift_distance != 0:
        centroid_1_shifted[0] -= shift_distance/2
        centroid_2_shifted[0] += shift_distance/2
    
    # Plot centroids
    ax.scatter(centroid_1_shifted[0], centroid_1_shifted[1], centroid_1_shifted[2], 
               c='black', s=30, marker='*', label='Template Centroid')
    ax.scatter(centroid_2_shifted[0], centroid_2_shifted[1], centroid_2_shifted[2], 
               c='black', s=30, marker='^', label='Target Centroid')
    
    # Add distance information to plot title
    title = 'Visualization'
    if shift_distance == 0:
        title += f' (Overlay) - Centroid Distance: {distance:.4f}'
    else:
        title += f' (Side-by-Side) - Centroid Distance: {distance:.4f}'
    
    ax.set_title(title)
    
    # Make axis limits consistent
    all_points = np.vstack([points1, points2])
    
    # Calculate ranges safely
    try:
        x_range = np.ptp(all_points[:, 0])
        y_range = np.ptp(all_points[:, 1])
        z_range = np.ptp(all_points[:, 2])
        
        # Use the largest non-zero range, or a default if all are zero
        ranges = [r for r in [x_range, y_range, z_range] if r > 0]
        if ranges:
            max_range = max(ranges) / 2
        else:
            max_range = 1.0  # Default value if all ranges are zero
            
        mid = np.mean(all_points, axis=0)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    except Exception as e:
        print(f"Error setting axis limits: {e}")
        # Set some default limits
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
    
    # Add legend
    ax.legend()
    
    # Set plot styling
    if shift_distance == 0:
        # For overlay view - keep some reference axes
        ax.set_facecolor('none')  # Transparent background
        ax.grid(True, linestyle='--', alpha=0.3)  # Subtle grid
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
    else:
        # For side-by-side view - clean visualization
        ax.set_facecolor('none')  # Transparent background
        ax.grid(False)  # Remove grid
        ax.set_xticks([])  # Remove x-axis ticks
        ax.set_yticks([])  # Remove y-axis ticks
        ax.set_zticks([])  # Remove z-axis ticks
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_zlabel('')
        ax.axis('off')  # Turn off axis lines and labels
        
        # Handle 3D axes properties safely
        try:
            ax.xaxis.pane.fill = False  # Remove x-pane fill
            ax.yaxis.pane.fill = False  # Remove y-pane fill
            ax.zaxis.pane.fill = False  # Remove z-pane fill
            ax.xaxis.pane.set_edgecolor('w')  # White edges for panes
            ax.yaxis.pane.set_edgecolor('w')
            ax.zaxis.pane.set_edgecolor('w')
        except:
            # Some matplotlib versions might not support these properties
            pass
    
    # Save figure
    plt.tight_layout()
    if output_path is not None:
        try:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {output_path}")
        except Exception as e:
            print(f"Error saving visualization: {e}")
    
    # Try to display, but don't fail if it doesn't work
    if verbose:
        try:
            plt.show()
        except Exception as e:
            print(f"Could not display interactive plot: {e}")
    
    return output_path

def visualize_alignment_comparison(template, target, output_dir=None):
    """
    Create both overlay and side-by-side visualizations for alignment comparison.
    
    Args:
        template: Template (Open3D mesh, point cloud or numpy array)
        target: Target mesh/point cloud (Open3D mesh, point cloud or numpy array)
        output_dir: Directory to save output images (None for no saving)
    
    Returns:
        tuple: Paths to saved visualizations (overlay, side_by_side)
    """
    import os
    
    outputs = []
    
    # Create overlay visualization
    overlay_path = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        overlay_path = os.path.join(output_dir, "visualization_overlay.png")
    
    visualize_aligned_meshes(
        template, 
        target, 
        shift_distance=0, 
        verbose=True,
        output_path=overlay_path,
        point_size=1.5,
        template_color='blue',
        target_color='red'
    )
    outputs.append(overlay_path)
     
    
    return tuple(outputs)

def alignment_using_icp(template, target, max_correspondence_distance=0.05, 
                        max_iteration=100, voxel_downsample_size=None,
                        verbose=True):
    """
    Align template to target using ICP (Iterative Closest Point) algorithm with fallbacks
    
    Args:
        template: Template mesh or point cloud (Open3D geometry)
        target: Target mesh or point cloud (Open3D geometry)
        max_correspondence_distance (float): Maximum correspondence distance
        max_iteration (int): Maximum iteration for ICP
        voxel_downsample_size (float, optional): If provided, downsample both meshes 
                                                for faster processing
        verbose (bool): Whether to print detailed information
    
    Returns:
        template_aligned: The aligned template mesh or point cloud
        transformation: 4x4 transformation matrix
        fitness: ICP fitness score (higher is better)
        rmse: Root mean square error (lower is better)
    """
    import numpy as np
    import open3d as o3d
    import copy
    
    if verbose:
        print("\n=== PREPARING FOR ICP ALIGNMENT ===")
    
    # Clone the template to avoid modifying the original
    template_aligned = copy.deepcopy(template)
    
    # Function to convert mesh to point cloud if needed
    def ensure_point_cloud(geom, name="geometry"):
        if isinstance(geom, o3d.geometry.TriangleMesh):
            if verbose:
                print(f"Converting {name} from mesh to point cloud")
            pcd = o3d.geometry.PointCloud()
            pcd.points = geom.vertices
            if geom.has_vertex_normals():
                pcd.normals = geom.vertex_normals
            else:
                if verbose:
                    print(f"Computing normals for {name}")
                pcd.estimate_normals()
            return pcd
        elif isinstance(geom, o3d.geometry.PointCloud):
            pcd = copy.deepcopy(geom)
            if not pcd.has_normals():
                if verbose:
                    print(f"Computing normals for {name}")
                pcd.estimate_normals()
            return pcd
        else:
            raise TypeError(f"Unsupported geometry type for {name}: {type(geom)}")
    
    # Try Open3D's built-in ICP first
    try:
        # Convert to point clouds if needed
        source_pcd = ensure_point_cloud(template, "template")
        target_pcd = ensure_point_cloud(target, "target")
        
        # Optionally downsample for faster processing
        if voxel_downsample_size is not None and voxel_downsample_size > 0:
            if verbose:
                print(f"Downsampling point clouds with voxel size {voxel_downsample_size}")
            source_pcd = source_pcd.voxel_down_sample(voxel_downsample_size)
            target_pcd = target_pcd.voxel_down_sample(voxel_downsample_size)
            
            if verbose:
                print(f"After downsampling: Source {len(source_pcd.points)} points, Target {len(target_pcd.points)} points")
        
        # Try different variants of ICP for best results
        methods = [
            ("Point-to-plane ICP", o3d.pipelines.registration.TransformationEstimationPointToPlane()),
            ("Point-to-point ICP", o3d.pipelines.registration.TransformationEstimationPointToPoint()),
        ]
        
        best_result = None
        best_fitness = -1
        
        for method_name, method in methods:
            if verbose:
                print(f"\nTrying {method_name}...")
            
            # Initial alignment with current method
            result_icp = o3d.pipelines.registration.registration_icp(
                source_pcd, target_pcd, max_correspondence_distance, 
                np.identity(4),
                method,
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iteration)
            )
            
            if verbose:
                print(f"  Fitness: {result_icp.fitness:.6f}, RMSE: {result_icp.inlier_rmse:.6f}")
            
            # Keep track of the best result
            if result_icp.fitness > best_fitness:
                best_fitness = result_icp.fitness
                best_result = result_icp
                if verbose:
                    print(f"  New best method: {method_name}")
        
        if best_result is None:
            raise RuntimeError("All ICP methods failed")
            
        transformation = best_result.transformation
        
        if verbose:
            print(f"\nBest ICP result - Fitness: {best_result.fitness:.6f}, RMSE: {best_result.inlier_rmse:.6f}")
            print("Transformation matrix:")
            print(transformation)
        
        # Apply transformation to the original template
        if isinstance(template, o3d.geometry.TriangleMesh):
            template_aligned.transform(transformation)
        elif isinstance(template, o3d.geometry.PointCloud):
            template_aligned.transform(transformation)
        
        return template_aligned, transformation, best_result.fitness, best_result.inlier_rmse
        
    except Exception as e:
        if verbose:
            print(f"Open3D ICP failed: {e}")
            print("Trying fallback methods...")
        
        # Fallback: Manual ICP implementation using NumPy
        try:
            import numpy as np
            from scipy.spatial import cKDTree
            from scipy.spatial.transform import Rotation
            
            # Extract points
            if isinstance(template, o3d.geometry.TriangleMesh):
                source_points = np.asarray(template.vertices)
            else:
                source_points = np.asarray(template.points)
                
            if isinstance(target, o3d.geometry.TriangleMesh):
                target_points = np.asarray(target.vertices)
            else:
                target_points = np.asarray(target.points)
            
            # Downsample if needed (simple random sampling)
            if voxel_downsample_size is not None:
                # For simplicity, use random sampling instead of voxel downsampling
                sample_size = min(5000, len(source_points), len(target_points))
                source_indices = np.random.choice(len(source_points), sample_size, replace=False)
                target_indices = np.random.choice(len(target_points), sample_size, replace=False)
                
                source_downsampled = source_points[source_indices]
                target_downsampled = target_points[target_indices]
            else:
                source_downsampled = source_points
                target_downsampled = target_points
            
            if verbose:
                print(f"Manual ICP with {len(source_downsampled)} source points and {len(target_downsampled)} target points")
            
            # Center the point clouds
            source_centroid = np.mean(source_downsampled, axis=0)
            target_centroid = np.mean(target_downsampled, axis=0)
            
            source_centered = source_downsampled - source_centroid
            target_centered = target_downsampled - target_centroid
            
            # Initial transformation: just the translation between centroids
            translation = target_centroid - source_centroid
            rotation = np.eye(3)
            
            # Build the initial transformation matrix
            transformation = np.eye(4)
            transformation[:3, :3] = rotation
            transformation[:3, 3] = translation
            
            # Create a KD-tree for nearest neighbor search
            target_tree = cKDTree(target_downsampled)
            
            # ICP loop
            current_source = source_downsampled.copy()
            prev_error = float('inf')
            
            for iteration in range(max_iteration):
                # Find nearest neighbors
                distances, indices = target_tree.query(current_source, k=1)
                
                # Filter out correspondences above the distance threshold
                valid_idx = distances < max_correspondence_distance
                if np.sum(valid_idx) < 10:
                    if verbose:
                        print(f"Too few valid correspondences ({np.sum(valid_idx)}) at iteration {iteration}")
                    break
                
                # Get valid correspondences
                src_valid = current_source[valid_idx]
                tgt_valid = target_downsampled[indices[valid_idx]]
                
                # Compute centroids of valid points
                src_centroid = np.mean(src_valid, axis=0)
                tgt_centroid = np.mean(tgt_valid, axis=0)
                
                # Center the points
                src_centered = src_valid - src_centroid
                tgt_centered = tgt_valid - tgt_centroid
                
                # Compute covariance matrix
                covariance = np.dot(src_centered.T, tgt_centered)
                
                # Compute optimal rotation using SVD
                try:
                    U, _, Vt = np.linalg.svd(covariance)
                    R = np.dot(Vt.T, U.T)
                    
                    # Ensure it's a proper rotation matrix (det=1)
                    if np.linalg.det(R) < 0:
                        Vt[-1,:] *= -1
                        R = np.dot(Vt.T, U.T)
                except np.linalg.LinAlgError:
                    if verbose:
                        print(f"SVD failed at iteration {iteration}, using identity rotation")
                    R = np.eye(3)
                
                # Compute optimal translation
                t = tgt_centroid - np.dot(R, src_centroid)
                
                # Update current source points
                current_source = np.dot(source_downsampled, R.T) + t
                
                # Update transformation matrix
                current_transformation = np.eye(4)
                current_transformation[:3, :3] = R
                current_transformation[:3, 3] = t
                transformation = np.dot(current_transformation, transformation)
                
                # Compute error
                current_error = np.mean(np.square(distances[valid_idx]))
                
                if verbose and iteration % 10 == 0:
                    print(f"Iteration {iteration}: RMSE = {np.sqrt(current_error):.6f}, Valid correspondences: {np.sum(valid_idx)}")
                
                # Check for convergence
                if abs(prev_error - current_error) < 1e-6:
                    if verbose:
                        print(f"Converged at iteration {iteration}")
                    break
                
                prev_error = current_error
            
            # Compute fitness (ratio of inliers)
            final_distances, _ = target_tree.query(
                np.dot(source_downsampled, transformation[:3, :3].T) + transformation[:3, 3], 
                k=1
            )
            fitness = np.sum(final_distances < max_correspondence_distance) / len(final_distances)
            rmse = np.sqrt(np.mean(np.square(final_distances[final_distances < max_correspondence_distance])))
            
            if verbose:
                print(f"Manual ICP result - Fitness: {fitness:.6f}, RMSE: {rmse:.6f}")
                print("Transformation matrix:")
                print(transformation)
            
            # Apply transformation to the original template
            if isinstance(template, o3d.geometry.TriangleMesh):
                template_aligned.transform(transformation)
            elif isinstance(template, o3d.geometry.PointCloud):
                template_aligned.transform(transformation)
            
            return template_aligned, transformation, fitness, rmse
            
        except Exception as e:
            if verbose:
                print(f"Manual ICP fallback also failed: {e}")
            
            # Last resort: Try basic centroid alignment
            try:
                if verbose:
                    print("Trying basic centroid alignment as last resort")
                
                # Extract points
                if isinstance(template, o3d.geometry.TriangleMesh):
                    source_points = np.asarray(template.vertices)
                else:
                    source_points = np.asarray(template.points)
                    
                if isinstance(target, o3d.geometry.TriangleMesh):
                    target_points = np.asarray(target.vertices)
                else:
                    target_points = np.asarray(target.points)
                
                # Compute centroids
                source_centroid = np.mean(source_points, axis=0)
                target_centroid = np.mean(target_points, axis=0)
                
                # Compute translation
                translation = target_centroid - source_centroid
                
                # Create transformation matrix (translation only)
                transformation = np.eye(4)
                transformation[:3, 3] = translation
                
                if verbose:
                    print("Centroid alignment transformation:")
                    print(transformation)
                
                # Apply transformation
                if isinstance(template, o3d.geometry.TriangleMesh):
                    template_aligned.transform(transformation)
                elif isinstance(template, o3d.geometry.PointCloud):
                    template_aligned.transform(transformation)
                
                return template_aligned 
                
            except Exception as e:
                if verbose:
                    print(f"All alignment methods failed: {e}")
                raise RuntimeError("All alignment methods failed") from e

import numpy as np
import open3d as o3d
import copy

def pca_based_alignment(template, target, verbose=True):
    """
    Align template to target using PCA-based dominant axis alignment.
    Based on the working code but with specific modifications:
    1. Don't rotate the target anywhere
    2. Calculate dominant axes at origin, record template axes after alignment
    3. Record original target centroid, translate both back to that point
    4. Return aligned template and recorded dominant axes
    
    Args:
        template: Template mesh or point cloud (Open3D geometry)
        target: Target mesh or point cloud (Open3D geometry)
        verbose: Whether to print detailed information
    
    Returns:
        template_aligned: The aligned template
        template_dominant_axes: 3x3 matrix where each column is a dominant axis of aligned template
    """
    
    def extract_points(geometry):
        if isinstance(geometry, o3d.geometry.TriangleMesh):
            return np.asarray(geometry.vertices)
        elif isinstance(geometry, o3d.geometry.PointCloud):
            return np.asarray(geometry.points)
        else:
            raise TypeError(f"Unsupported geometry type: {type(geometry)}")
    
    def compute_principal_axes_and_centroid(points):
        """Compute principal axes and centroid of points"""
        centroid = np.mean(points, axis=0)
        centered_points = points - centroid
        
        covariance_matrix = np.cov(centered_points.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
        
        # Sort eigenvectors by eigenvalues in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1]
        principal_axes = eigenvectors[:, sorted_indices]
        
        return principal_axes, centroid
    
    # Extract points
    template_points = extract_points(template)
    target_points = extract_points(target)
    
    if verbose:
        print(f"Template points: {template_points.shape[0]}")
        print(f"Target points: {target_points.shape[0]}")
    
    # Step 1: Record original target centroid
    target_centroid = np.mean(target_points, axis=0)
    
    if verbose:
        print(f"Original target centroid: {target_centroid}")
    
    # Step 2: Translate both template and target to origin
    template_at_origin = template_points - target_centroid
    target_at_origin = target_points - target_centroid
    
    if verbose:
        print("Both template and target translated to origin")
    
    # Step 3: Calculate dominant axes of both at origin
    template_axes, _ = compute_principal_axes_and_centroid(template_at_origin)
    target_axes, _ = compute_principal_axes_and_centroid(target_at_origin)
    
    if verbose:
        print("Principal axes calculated at origin")
    
    # Step 4: Align template to target (don't rotate target anywhere)
    # First alignment: align dominant axes
    template_axis1 = template_axes[:, 0]
    target_axis1 = target_axes[:, 0]
    
    def compute_rotation_matrix(from_vec, to_vec):
        from_vec = from_vec / np.linalg.norm(from_vec)
        to_vec = to_vec / np.linalg.norm(to_vec)
        
        dot_product = np.dot(from_vec, to_vec)
        
        if abs(dot_product - 1.0) < 1e-10:
            return np.eye(3)
        elif abs(dot_product + 1.0) < 1e-10:
            if abs(from_vec[0]) < abs(from_vec[1]):
                perp = np.array([0, from_vec[2], -from_vec[1]])
            else:
                perp = np.array([from_vec[2], 0, -from_vec[0]])
            perp = perp / np.linalg.norm(perp)
            rotation_matrix = 2 * np.outer(perp, perp) - np.eye(3)
            return rotation_matrix
        else:
            rotation_axis = np.cross(from_vec, to_vec)
            rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
            angle = np.arccos(np.clip(dot_product, -1.0, 1.0))
            
            K = np.array([
                [0, -rotation_axis[2], rotation_axis[1]],
                [rotation_axis[2], 0, -rotation_axis[0]],
                [-rotation_axis[1], rotation_axis[0], 0]
            ])
            
            rotation_matrix = (np.eye(3) + 
                             np.sin(angle) * K + 
                             (1 - np.cos(angle)) * np.dot(K, K))
            return rotation_matrix
    
    # First rotation: align dominant axes
    rotation_matrix1 = compute_rotation_matrix(template_axis1, target_axis1)
    template_after_rot1 = template_at_origin @ rotation_matrix1.T
    
    if verbose:
        angle1 = np.arccos(np.clip(np.dot(template_axis1, target_axis1), -1.0, 1.0)) * 180 / np.pi
        print(f"First rotation angle: {angle1:.2f} degrees")
    
    # Second alignment: align second dominant axes
    template_axes_after_rot1, _ = compute_principal_axes_and_centroid(template_after_rot1)
    template_axis2_rotated = template_axes_after_rot1[:, 1]
    target_axis2 = target_axes[:, 1]
    
    # Project onto plane perpendicular to dominant axis
    template_axis2_proj = template_axis2_rotated - np.dot(template_axis2_rotated, target_axis1) * target_axis1
    target_axis2_proj = target_axis2 - np.dot(target_axis2, target_axis1) * target_axis1
    
    template_axis2_proj = template_axis2_proj / np.linalg.norm(template_axis2_proj)
    target_axis2_proj = target_axis2_proj / np.linalg.norm(target_axis2_proj)
    
    dot_product_2 = np.dot(template_axis2_proj, target_axis2_proj)
    angle2 = np.arccos(np.clip(dot_product_2, -1.0, 1.0))
    
    cross_product = np.cross(template_axis2_proj, target_axis2_proj)
    if np.dot(cross_product, target_axis1) < 0:
        angle2 = -angle2
    
    K2 = np.array([
        [0, -target_axis1[2], target_axis1[1]],
        [target_axis1[2], 0, -target_axis1[0]],
        [-target_axis1[1], target_axis1[0], 0]
    ])
    
    rotation_matrix2 = np.eye(3) + np.sin(angle2) * K2 + (1 - np.cos(angle2)) * np.dot(K2, K2)
    template_after_rot2 = template_after_rot1 @ rotation_matrix2.T
    
    if verbose:
        print(f"Second rotation angle: {abs(angle2) * 180 / np.pi:.2f} degrees")
    
    # Step 5: Record template dominant axes after alignment is done
    template_final_axes, _ = compute_principal_axes_and_centroid(template_after_rot2)
    
    if verbose:
        print("Template dominant axes recorded after alignment")
    
    # Step 6: Keep everything at origin (no translation back)
    template_final = template_after_rot2  # Stay at origin
    
    if verbose:
        print("Template and target remain at origin")
        template_final_centroid = np.mean(template_final, axis=0)
        print(f"Final template centroid: {template_final_centroid}")
    
     
    combined_rotation = rotation_matrix2 @ rotation_matrix1
    
    # Calculate the full transformation (keeping at origin)
    template_original_centroid = np.mean(template_points, axis=0)
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = combined_rotation
    transformation_matrix[:3, 3] = -combined_rotation @ template_original_centroid
    
    template_aligned = copy.deepcopy(template)
    template_aligned.transform(transformation_matrix)
    
    # Apply any hard-coded rotations to the Open3D geometry as well
    # Example: uncomment and modify as needed
    # additional_rotation = np.eye(4)
    # additional_rotation[:3, :3] = compute rotation matrix for hard-coded rotations
    # template_aligned.transform(additional_rotation)
    
    if verbose:
        print("Alignment completed successfully")
    
    # Step 8: Return aligned template, original target centroid, and all dominant axes
    return template_aligned, target_at_origin, target_centroid, template_final_axes


import numpy as np
import open3d as o3d
import copy

def rotate_template_about_axis(template_aligned, template_final_axes, axis_number, angle_degrees, verbose=True):
    """
    Rotate the aligned template about a specified dominant axis by given degrees.
    
    Args:
        template_aligned: Aligned template mesh or point cloud (Open3D geometry)
        template_final_axes: 3x3 matrix where each column is a dominant axis of aligned template
        axis_number: 1, 2, or 3 (for first, second, third dominant axis)
        angle_degrees: Rotation angle in degrees
        verbose: Whether to print detailed information
    
    Returns:
        rotated_template: The rotated template (Open3D geometry)
    """
    
    if axis_number not in [1, 2, 3]:
        raise ValueError("axis_number must be 1, 2, or 3")
    
    if verbose:
        print(f"Rotating template about axis {axis_number} by {angle_degrees} degrees")
    
    # Get the specified axis (convert to 0-based indexing)
    rotation_axis = template_final_axes[:, axis_number - 1]
    angle_rad = np.radians(angle_degrees)
    
    if verbose:
        print(f"Rotation axis: {rotation_axis}")
        print(f"Rotation angle: {angle_rad:.4f} radians")
    
    # Create rotation matrix using Rodrigues' formula
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    
    # Skew-symmetric matrix for the rotation axis
    K = np.array([
        [0, -rotation_axis[2], rotation_axis[1]],
        [rotation_axis[2], 0, -rotation_axis[0]],
        [-rotation_axis[1], rotation_axis[0], 0]
    ])
    
    # Rodrigues' rotation formula
    rotation_matrix_3x3 = np.eye(3) + sin_angle * K + (1 - cos_angle) * np.dot(K, K)
    
    # Create 4x4 transformation matrix for Open3D
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = rotation_matrix_3x3
    
    if verbose:
        print("Rotation matrix (3x3):")
        print(rotation_matrix_3x3)
    
    # Apply rotation to the template
    rotated_template = copy.deepcopy(template_aligned)
    rotated_template.transform(transformation_matrix)
    
    # Translate template to origin after rotation
    def extract_points(geometry):
        if isinstance(geometry, o3d.geometry.TriangleMesh):
            return np.asarray(geometry.vertices)
        elif isinstance(geometry, o3d.geometry.PointCloud):
            return np.asarray(geometry.points)
        else:
            raise TypeError(f"Unsupported geometry type: {type(geometry)}")
    
    # Get current centroid and translate to origin
    current_points = extract_points(rotated_template)
    current_centroid = np.mean(current_points, axis=0)
    
    # Create translation matrix to move centroid to origin
    translation_matrix = np.eye(4)
    translation_matrix[:3, 3] = -current_centroid
    
    # Apply translation
    rotated_template.transform(translation_matrix)
    
    if verbose:
        print("Rotation applied successfully")
        print(f"Template translated to origin (centroid was: {current_centroid})")
        
        # Verify centroid is now at origin
        final_points = extract_points(rotated_template)
        final_centroid = np.mean(final_points, axis=0)
        print(f"Final centroid: {final_centroid}")
    
    return rotated_template

def translate_target_to_centroid(target, target_centroid, verbose=True):
    """
    Translate the target to a specified centroid.
    
    Args:
        target: Target mesh, point cloud (Open3D geometry) or numpy array
        target_centroid: Desired centroid position as numpy array [x, y, z]
        verbose: Whether to print detailed information
    
    Returns:
        translated_target: The translated target (same type as input)
    """
    
    def extract_points(geometry):
        if isinstance(geometry, o3d.geometry.TriangleMesh):
            return np.asarray(geometry.vertices)
        elif isinstance(geometry, o3d.geometry.PointCloud):
            return np.asarray(geometry.points)
        elif isinstance(geometry, np.ndarray):
            return geometry
        else:
            raise TypeError(f"Unsupported geometry type: {type(geometry)}")
    
    # Handle numpy array input
    if isinstance(target, np.ndarray):
        current_points = target
        current_centroid = np.mean(current_points, axis=0)
        
        # Calculate translation vector
        translation_vector = target_centroid - current_centroid
        
        if verbose:
            print(f"Current target centroid: {current_centroid}")
            print(f"Desired target centroid: {target_centroid}")
            print(f"Translation vector: {translation_vector}")
        
        # Apply translation to numpy array
        translated_target = current_points + translation_vector
        
        if verbose:
            final_centroid = np.mean(translated_target, axis=0)
            print(f"Final target centroid: {final_centroid}")
            print(f"Translation completed successfully")
        
        return translated_target
    
    # Handle Open3D geometry input
    else:
        # Get current centroid of target
        current_points = extract_points(target)
        current_centroid = np.mean(current_points, axis=0)
        
        # Calculate translation vector
        translation_vector = target_centroid - current_centroid
        
        if verbose:
            print(f"Current target centroid: {current_centroid}")
            print(f"Desired target centroid: {target_centroid}")
            print(f"Translation vector: {translation_vector}")
        
        # Create translation matrix
        translation_matrix = np.eye(4)
        translation_matrix[:3, 3] = translation_vector
        
        # Apply translation to target
        translated_target = copy.deepcopy(target)
        translated_target.transform(translation_matrix)
        
        if verbose:
            # Verify final centroid
            final_points = extract_points(translated_target)
            final_centroid = np.mean(final_points, axis=0)
            print(f"Final target centroid: {final_centroid}")
            print(f"Translation completed successfully")
        
        return translated_target
    

## visualization code
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import open3d as o3d

def visualize_two_vtk_meshes(vtk_file1, vtk_file2, shift_distance=0.5, 
                            color1='lightblue', color2='lightcoral', 
                            alpha=0.7, show_edges=True, edge_color='black',
                            output_path=None, verbose=True):
    """
    Load and visualize two VTK files as full meshes with faces and edges.
    
    Args:
        vtk_file1: Path to first VTK file
        vtk_file2: Path to second VTK file
        shift_distance: Distance to shift meshes apart (0 for overlay)
        color1: Color for first mesh
        color2: Color for second mesh
        alpha: Transparency (0-1)
        show_edges: Whether to show mesh edges
        edge_color: Color for mesh edges
        output_path: Path to save visualization (None for no saving)
        verbose: Whether to print detailed information
    
    Returns:
        tuple: (mesh1, mesh2) - loaded mesh data
    """
    
    def load_vtk_mesh(file_path):
        """Load VTK file and return vertices and faces"""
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
                print("PyVista not available, trying other methods...")
        except Exception as e:
            if verbose:
                print(f"PyVista loading failed: {e}")
        
        # Try Open3D
        try:
            mesh = o3d.io.read_triangle_mesh(file_path)
            if len(mesh.vertices) > 0 and len(mesh.triangles) > 0:
                vertices = np.asarray(mesh.vertices)
                faces = np.asarray(mesh.triangles)
                
                if verbose:
                    print(f"Open3D loaded: {len(vertices)} vertices, {len(faces)} faces")
                
                return vertices, faces
        except Exception as e:
            if verbose:
                print(f"Open3D loading failed: {e}")
        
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
    
    if verbose:
        print(f"Loading first VTK mesh: {vtk_file1}")
    
    # Load first mesh
    vertices1, faces1 = load_vtk_mesh(vtk_file1)
    
    if verbose:
        print(f"Loading second VTK mesh: {vtk_file2}")
    
    # Load second mesh
    vertices2, faces2 = load_vtk_mesh(vtk_file2)
    
    # Create visualization
    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(111, projection='3d')
    
    # Prepare vertices for visualization
    viz_vertices1 = vertices1.copy()
    viz_vertices2 = vertices2.copy()
    
    # Apply shift if requested
    if shift_distance != 0:
        viz_vertices1[:, 0] -= shift_distance / 2
        viz_vertices2[:, 0] += shift_distance / 2
        title = f'VTK Meshes Visualization (Side-by-Side)'
    else:
        title = f'VTK Meshes Visualization (Overlay)'
    
    # Plot first mesh
    if faces1 is not None and len(faces1) > 0:
        mesh1_triangles = viz_vertices1[faces1]
        mesh1_collection = Poly3DCollection(mesh1_triangles, alpha=alpha, 
                                          facecolors=color1, linewidths=0.5 if show_edges else 0,
                                          edgecolors=edge_color if show_edges else 'none')
        ax.add_collection3d(mesh1_collection)
        
        if verbose:
            print(f"Rendered mesh 1 with {len(faces1)} faces")
    else:
        # Fallback to point cloud if no faces
        ax.scatter(viz_vertices1[:, 0], viz_vertices1[:, 1], viz_vertices1[:, 2], 
                  c=color1, s=1, alpha=alpha, label='Mesh 1 (points only)')
        if verbose:
            print("Mesh 1: No faces found, showing as point cloud")
    
    # Plot second mesh
    if faces2 is not None and len(faces2) > 0:
        mesh2_triangles = viz_vertices2[faces2]
        mesh2_collection = Poly3DCollection(mesh2_triangles, alpha=alpha, 
                                          facecolors=color2, linewidths=0.5 if show_edges else 0,
                                          edgecolors=edge_color if show_edges else 'none')
        ax.add_collection3d(mesh2_collection)
        
        if verbose:
            print(f"Rendered mesh 2 with {len(faces2)} faces")
    else:
        # Fallback to point cloud if no faces
        ax.scatter(viz_vertices2[:, 0], viz_vertices2[:, 1], viz_vertices2[:, 2], 
                  c=color2, s=1, alpha=alpha, label='Mesh 2 (points only)')
        if verbose:
            print("Mesh 2: No faces found, showing as point cloud")
    
    # Calculate and show centroids
    centroid1 = np.mean(vertices1, axis=0)
    centroid2 = np.mean(vertices2, axis=0)
    
    viz_centroid1 = centroid1.copy()
    viz_centroid2 = centroid2.copy()
    if shift_distance != 0:
        viz_centroid1[0] -= shift_distance / 2
        viz_centroid2[0] += shift_distance / 2
    
    ax.scatter(viz_centroid1[0], viz_centroid1[1], viz_centroid1[2], 
               c='red', s=100, marker='*', label='Centroid 1')
    ax.scatter(viz_centroid2[0], viz_centroid2[1], viz_centroid2[2], 
               c='red', s=100, marker='^', label='Centroid 2')
    
    # Set equal aspect ratio
    all_vertices = np.vstack([viz_vertices1, viz_vertices2])
    max_range = np.max(np.ptp(all_vertices, axis=0)) / 2
    mid = np.mean(all_vertices, axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    
    # Labels and styling
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.legend()
    
    # Calculate distance between centroids
    centroid_distance = np.linalg.norm(centroid1 - centroid2)
    
    if verbose:
        print(f"Centroid 1: {centroid1}")
        print(f"Centroid 2: {centroid2}")
        print(f"Distance between centroids: {centroid_distance:.4f}")
    
    # Save if requested
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        if verbose:
            print(f"Visualization saved to: {output_path}")
    
    # Show plot
    try:
        plt.show()
    except Exception as e:
        if verbose:
            print(f"Could not display plot: {e}")
    
    return (vertices1, faces1), (vertices2, faces2)


## code for creating new vtk files 
import numpy as np

def update_vtk_vertices(original_vtk_path, new_vertices, output_vtk_path, verbose=True):
    """
    Create a new VTK file by replacing vertices while keeping original mesh structure.
    
    Args:
        original_vtk_path: Path to original VTK file
        new_vertices: New vertices as numpy array (N, 3)
        output_vtk_path: Path for output VTK file
        verbose: Whether to print detailed information
    
    Returns:
        bool: True if successful, False otherwise
    """
    
    # Ensure new_vertices is a numpy array
    new_vertices = np.asarray(new_vertices)
    
    if verbose:
        print(f"Original VTK: {original_vtk_path}")
        print(f"New vertices shape: {new_vertices.shape}")
        print(f"Output VTK: {output_vtk_path}")
    
    # Try PyVista first (best for VTK files)
    try:
        import pyvista as pv
        
        # Load original mesh
        mesh = pv.read(original_vtk_path)
        
        if verbose:
            print(f"Original mesh: {mesh.n_points} points, {mesh.n_cells} cells")
        
        # Verify vertex count matches
        if mesh.n_points != len(new_vertices):
            raise ValueError(f"Vertex count mismatch: original has {mesh.n_points}, new has {len(new_vertices)}")
        
        # Update vertices
        mesh.points = new_vertices
        
        # Save new VTK file
        mesh.save(output_vtk_path)
        
        if verbose:
            print("Successfully updated VTK file using PyVista")
        
        return True
        
    except ImportError:
        if verbose:
            print("PyVista not available, trying VTK library...")
    except Exception as e:
        if verbose:
            print(f"PyVista failed: {e}, trying VTK library...")
    
    # Try VTK library directly
    try:
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        
        # Read original VTK file
        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(original_vtk_path)
        reader.Update()
        
        polydata = reader.GetOutput()
        
        if verbose:
            print(f"Original mesh: {polydata.GetNumberOfPoints()} points, {polydata.GetNumberOfCells()} cells")
        
        # Verify vertex count matches
        if polydata.GetNumberOfPoints() != len(new_vertices):
            raise ValueError(f"Vertex count mismatch: original has {polydata.GetNumberOfPoints()}, new has {len(new_vertices)}")
        
        # Create new points
        new_points = vtk.vtkPoints()
        new_points.SetData(numpy_to_vtk(new_vertices))
        
        # Create new polydata with updated vertices
        new_polydata = vtk.vtkPolyData()
        new_polydata.SetPoints(new_points)
        
        # Copy all other data (cells, connectivity, etc.)
        if polydata.GetPolys():
            new_polydata.SetPolys(polydata.GetPolys())
        if polydata.GetVerts():
            new_polydata.SetVerts(polydata.GetVerts())
        if polydata.GetLines():
            new_polydata.SetLines(polydata.GetLines())
        if polydata.GetStrips():
            new_polydata.SetStrips(polydata.GetStrips())
        
        # Copy point data (if any)
        if polydata.GetPointData():
            new_polydata.GetPointData().ShallowCopy(polydata.GetPointData())
        
        # Copy cell data (if any)
        if polydata.GetCellData():
            new_polydata.GetCellData().ShallowCopy(polydata.GetCellData())
        
        # Write new VTK file
        writer = vtk.vtkPolyDataWriter()
        writer.SetFileName(output_vtk_path)
        writer.SetInputData(new_polydata)
        writer.Write()
        
        if verbose:
            print("Successfully updated VTK file using VTK library")
        
        return True
        
    except ImportError:
        if verbose:
            print("VTK library not available, trying manual approach...")
    except Exception as e:
        if verbose:
            print(f"VTK library failed: {e}, trying manual approach...")
    
    # Manual approach - read and write VTK text format
    try:
        if verbose:
            print("Using manual VTK text file approach...")
        
        # Read original VTK file
        with open(original_vtk_path, 'r') as f:
            lines = f.readlines()
        
        # Find where points data starts and ends
        points_start = -1
        points_count = 0
        cells_start = -1
        
        for i, line in enumerate(lines):
            if line.strip().startswith('POINTS'):
                points_start = i
                points_count = int(line.split()[1])
                break
        
        for i, line in enumerate(lines[points_start+1:], points_start+1):
            if line.strip().startswith('POLYGONS') or line.strip().startswith('CELLS') or line.strip().startswith('TRIANGLE_STRIPS'):
                cells_start = i
                break
        
        if points_start == -1:
            raise ValueError("Could not find POINTS section in VTK file")
        
        if verbose:
            print(f"Found {points_count} points starting at line {points_start}")
        
        # Verify vertex count matches
        if points_count != len(new_vertices):
            raise ValueError(f"Vertex count mismatch: original has {points_count}, new has {len(new_vertices)}")
        
        # Create new lines with updated vertices
        new_lines = lines[:points_start+1].copy()  # Header + POINTS line
        
        # Add new vertex data
        for vertex in new_vertices:
            new_lines.append(f"{vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
        
        # Add remaining lines (cells, etc.)
        if cells_start != -1:
            new_lines.extend(lines[cells_start:])
        
        # Write new VTK file
        with open(output_vtk_path, 'w') as f:
            f.writelines(new_lines)
        
        if verbose:
            print("Successfully updated VTK file using manual approach")
        
        return True
        
    except Exception as e:
        if verbose:
            print(f"Manual approach failed: {e}")
        
        # Last resort - create minimal VTK with just points (no faces)
        try:
            if verbose:
                print("Creating minimal VTK file with points only...")
            
            with open(output_vtk_path, 'w') as f:
                f.write("# vtk DataFile Version 3.0\n")
                f.write("Updated vertices\n")
                f.write("ASCII\n")
                f.write("DATASET POLYDATA\n")
                f.write(f"POINTS {len(new_vertices)} float\n")
                
                for vertex in new_vertices:
                    f.write(f"{vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f}\n")
            
            if verbose:
                print("Created minimal VTK file (points only)")
            
            return True
            
        except Exception as e:
            if verbose:
                print(f"All methods failed: {e}")
            return False

def batch_update_vtk_vertices(vtk_template_path, vertices_list, output_paths, verbose=True):
    """
    Update multiple VTK files with different vertex sets.
    
    Args:
        vtk_template_path: Path to original VTK file (used as template)
        vertices_list: List of numpy arrays, each containing new vertices
        output_paths: List of output paths for new VTK files
        verbose: Whether to print detailed information
    
    Returns:
        list: List of booleans indicating success/failure for each file
    """
    
    if len(vertices_list) != len(output_paths):
        raise ValueError("vertices_list and output_paths must have same length")
    
    results = []
    
    for i, (new_vertices, output_path) in enumerate(zip(vertices_list, output_paths)):
        if verbose:
            print(f"\nProcessing {i+1}/{len(vertices_list)}: {output_path}")
        
        success = update_vtk_vertices(vtk_template_path, new_vertices, output_path, verbose=verbose)
        results.append(success)
    
    if verbose:
        successful = sum(results)
        print(f"\nBatch update complete: {successful}/{len(results)} files successful")
    
    return results

def create_aligned_filename(original_path):
    """
    Create aligned filename by adding '_aligned' before the file extension.
    
    Args:
        original_path: Original file path
        
    Returns:
        str: New filename with '_aligned' suffix
    """
    # Split the path into name and extension
    name_part, ext_part = original_path.rsplit('.', 1)
    
    # Create aligned filename
    aligned_filename = f"{name_part}_aligned.{ext_part}"
    
    return aligned_filename



######################################################################################################################## 
########################## util functions done, below is the main function
########################################################################################################################










from vtk_to_obj_converter import *





# Set default paths for testing
template_path = "./3DScan_smpl_vertices.vtk"
target_path = "./MRI_smpl_vertices.vtk"
# Your paths
template_path = "./template_pelvis.vtk"
target_path = "./target_pelvis_downsampled_OGorigin.vtk"

# Generate aligned filenames
template_aligned_path = create_aligned_filename(template_path)
target_aligned_path = create_aligned_filename(target_path)


success = convert_vtk_to_obj_simple(template_path, "./template_original.obj")
success = convert_vtk_to_obj_simple(target_path, "./target_original.obj")


visualize_two_vtk_meshes(template_path, target_path, verbose=False)
output_dir = "."







 # Load meshes
template = load_with_fallbacks(template_path, verbose=False)
target = load_with_fallbacks(target_path, verbose=False)

# Visualize original meshes
print("Creating original mesh comparison...")
overlay_path = visualize_alignment_comparison(template, target, output_dir)

# Perform alignment
print("Performing PCA-based alignment...")
template_aligned_geom, target_at_origin, target_centroid, template_final_axes = pca_based_alignment(template, target, verbose=False)

# Extract vertices from aligned template
if hasattr(template_aligned_geom, 'vertices'):
    template_aligned = np.asarray(template_aligned_geom.vertices)
elif hasattr(template_aligned_geom, 'points'):
    template_aligned = np.asarray(template_aligned_geom.points)

# Apply hard-coded rotation
axis_number = 1
angle_degrees = 180
print(f"Applying {angle_degrees}° rotation about axis {axis_number}...")
template_rotated_geom = rotate_template_about_axis(template_aligned_geom, template_final_axes, axis_number, angle_degrees, verbose=False)

# Extract final vertices
if hasattr(template_rotated_geom, 'vertices'):
    template_aligned_final = np.asarray(template_rotated_geom.vertices)
elif hasattr(template_rotated_geom, 'points'):
    template_aligned_final = np.asarray(template_rotated_geom.points)

# Visualize aligned meshes
print("Creating aligned mesh comparison...")
visualize_alignment_comparison(template_aligned_final, target_at_origin, output_dir)

# Create updated VTK files
print("Creating aligned VTK files...")
success1 = update_vtk_vertices(template_path, template_aligned_final, template_aligned_path, verbose=False)
success2 = update_vtk_vertices(target_path, target_at_origin, target_aligned_path, verbose=False)

if success1 and success2:
    print("VTK files created successfully. Visualizing final result...")
    visualize_two_vtk_meshes(template_aligned_path, target_aligned_path, verbose=False)
else:
    print("VTK file creation failed")

# Move target back to original position
target_original = translate_target_to_centroid(target_at_origin, target_centroid, verbose=False)

print("Alignment process completed.")


#save_vtk_to_obj(template_aligned_final,"./template_aligned.obj", include_colors=True)
#save_vtk_to_obj(target_at_origin, "./target_aligned.obj", include_colors=True)


#success = convert_vtk_to_obj_simple(template_aligned_final, "./template_aligned.obj")
#success = convert_vtk_to_obj_simple(target_at_origin, "./target_aligned.obj")

# Replace the end of your code with this simple call:
print("Alignment process completed.")
print("Converting aligned meshes to OBJ format...")

success = save_aligned_meshes_as_obj(
    template_path,           # Your original template VTK path
    target_path,            # Your original target VTK path  
    template_aligned_final, # Your aligned template vertices
    target_at_origin       # Your aligned target vertices
)

if success:
    print("You can now import these OBJ files into Blender with full mesh structure!")
else:
    print("OBJ conversion failed.")