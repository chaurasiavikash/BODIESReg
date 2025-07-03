import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import LassoSelector, Button
from matplotlib.path import Path
import matplotlib.colors as mcolors
import json
import time

class MeshCleaner:
    def __init__(self, vertices, max_display_points=50000):
        """
        A tool for selecting unwanted objects in 3D mesh data for cleaning.
        
        Args:
            vertices: numpy array of shape (N, 3) representing 3D point cloud
            max_display_points: int, maximum points to display for performance
        """
        self.original_vertices = vertices
        self.vertices = vertices  # Full resolution for mask creation
        self.max_display_points = max_display_points
        
        # Setup display vertices (potentially downsampled for visualization only)
        self.setup_display_vertices()
        
        self.current_selection = []  # Indices in DISPLAY vertices
        self.object_groups = []      # List of lists: [[obj1_indices], [obj2_indices], ...] in ORIGINAL vertices
        self.mask_definitions = {}   # Spatial masks for batch processing
        
        if self.using_downsampling:
            print(f"Display: {len(self.vertices)} → {len(self.display_vertices)} vertices (downsampled for performance)")
            print(f"Masks will be created from full {len(self.vertices)} vertex resolution")
        else:
            print(f"Working directly with {len(vertices)} vertices (no downsampling needed)")
        
        # Create main figure with 1x3 layout - DOUBLED SIZE
        self.fig, self.axes = plt.subplots(1, 3, figsize=(36, 12))
        self.ax_xy, self.ax_yz, self.ax_xz = self.axes
        
        # Remove tick labels for cleaner look and increase font sizes
        for ax in self.axes:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.tick_params(labelsize=16)  # Doubled font size
        
        # Set up lasso selectors for each projection
        self.lasso_xy = LassoSelector(
            self.ax_xy, self.select_callback_xy, 
            button=1, useblit=True
        )
        self.lasso_yz = LassoSelector(
            self.ax_yz, self.select_callback_yz, 
            button=1, useblit=True
        )
        self.lasso_xz = LassoSelector(
            self.ax_xz, self.select_callback_xz, 
            button=1, useblit=True
        )
        
        # Set up buttons
        self.setup_buttons()
        
        # Define colors for object groups
        self.group_colors = ['red', 'orange', 'purple', 'brown', 'pink', 'cyan', 
                           'magenta', 'yellow', 'green', 'blue']
        
        # Selection info text - DOUBLED FONT SIZE
        self.info_text = self.fig.text(0.5, 0.02, '', ha='center', fontsize=24)
        
        # Optimize layout
        plt.subplots_adjust(left=0.02, right=0.98, bottom=0.12, top=0.95, wspace=0.05)
        
        # Update plot
        self.update_plot()
    
    def setup_buttons(self):
        """Set up interaction buttons."""
        # Create button axes - INCREASED SIZE
        ax_add = plt.axes([0.15, 0.02, 0.12, 0.08])
        ax_undo = plt.axes([0.28, 0.02, 0.12, 0.08])
        ax_preview = plt.axes([0.41, 0.02, 0.12, 0.08])
        ax_clear = plt.axes([0.54, 0.02, 0.12, 0.08])
        ax_save = plt.axes([0.67, 0.02, 0.12, 0.08])
        ax_done = plt.axes([0.80, 0.02, 0.15, 0.08])
        
        # Create styled buttons
        self.btn_add = Button(ax_add, 'Add Object', 
                             color='lightgreen', hovercolor='palegreen')
        self.btn_undo = Button(ax_undo, 'Undo Last', 
                              color='lightyellow', hovercolor='khaki')
        self.btn_preview = Button(ax_preview, 'Preview Clean', 
                                 color='lightblue', hovercolor='skyblue')
        self.btn_clear = Button(ax_clear, 'Clear Selection', 
                               color='lightcoral', hovercolor='salmon')
        self.btn_save = Button(ax_save, 'Save Masks', 
                              color='lightgray', hovercolor='silver')
        self.btn_done = Button(ax_done, 'Done', 
                              color='coral', hovercolor='lightcoral')
        
        # Add font styling - DOUBLED FONT SIZE
        for btn in [self.btn_add, self.btn_undo, self.btn_preview, 
                   self.btn_clear, self.btn_save, self.btn_done]:
            btn.label.set_fontweight('bold')
            btn.label.set_fontsize(20)  # Doubled from 10 to 20
        
        # Connect button callbacks
        self.btn_add.on_clicked(self.add_object)
        self.btn_undo.on_clicked(self.undo_last_object)
        self.btn_preview.on_clicked(self.show_preview)
        self.btn_clear.on_clicked(self.clear_selection)
        self.btn_save.on_clicked(self.save_masks)
        self.btn_done.on_clicked(self.done_selection)
    
    def setup_display_vertices(self):
        """Setup display vertices with optional downsampling for performance."""
        if len(self.vertices) > self.max_display_points:
            # Calculate downsampling step
            self.downsample_step = len(self.vertices) // self.max_display_points
            self.display_vertices = self.vertices[::self.downsample_step]
            self.using_downsampling = True
            
            # Create spatial index for fast lookup from display to original
            from scipy.spatial import cKDTree
            self.original_tree = cKDTree(self.vertices)
            
            print(f"Created spatial index for {len(self.vertices)} vertices")
        else:
            # No downsampling needed
            self.display_vertices = self.vertices
            self.downsample_step = 1
            self.using_downsampling = False
            self.original_tree = None
    
    # Selection callbacks for each projection - WORK ON DISPLAY VERTICES
    def select_callback_xy(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.display_vertices[:, 0], self.display_vertices[:, 1]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection = selected.tolist()
        print(f"XY selection: {len(self.current_selection)} display vertices")
        self.update_plot()
    
    def select_callback_yz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.display_vertices[:, 1], self.display_vertices[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection = selected.tolist()
        print(f"YZ selection: {len(self.current_selection)} display vertices")
        self.update_plot()
    
    def select_callback_xz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.display_vertices[:, 0], self.display_vertices[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection = selected.tolist()
        print(f"XZ selection: {len(self.current_selection)} display vertices")
        self.update_plot()
    
    def add_object(self, event):
        """Add current selection as a new object to remove."""
        if self.current_selection:
            # Convert display selection to original vertex indices using SPATIAL mapping
            if self.using_downsampling:
                print(f"Converting {len(self.current_selection)} display selections to original space...")
                
                # Get 3D coordinates of selected display vertices
                selected_display_coords = self.display_vertices[self.current_selection]
                
                # Find original vertices near each selected display vertex
                original_indices = []
                search_radius = self.estimate_local_density()
                
                for coord in selected_display_coords:
                    # Find all original vertices within search radius
                    nearby_indices = self.original_tree.query_ball_point(coord, search_radius)
                    original_indices.extend(nearby_indices)
                
                # Remove duplicates and sort
                original_indices = sorted(list(set(original_indices)))
                
                print(f"Spatial mapping: {len(self.current_selection)} display → {len(original_indices)} original vertices")
                print(f"Mapping ratio: {len(original_indices)/len(self.current_selection):.1f}x")
                
                # Store both original indices (for mask creation) AND display indices (for visualization)
                self.object_groups.append(original_indices)
                
                # For display purposes, keep track of which DISPLAY vertices to color
                # This is just the current selection in display space
                if not hasattr(self, 'object_display_groups'):
                    self.object_display_groups = []
                self.object_display_groups.append(self.current_selection.copy())
                
            else:
                # No downsampling - direct mapping
                self.object_groups.append(self.current_selection.copy())
                if not hasattr(self, 'object_display_groups'):
                    self.object_display_groups = []
                self.object_display_groups.append(self.current_selection.copy())
            
            # Create spatial mask for this object
            self.create_spatial_mask_for_latest_object()
            
            print(f"Added Object {len(self.object_groups)}:")
            print(f"  - Display selection: {len(self.current_selection)} vertices")
            if self.using_downsampling:
                print(f"  - Original vertices: {len(original_indices)} vertices")
            
            self.current_selection = []
            self.update_plot()
    
    def estimate_local_density(self):
        """Estimate appropriate search radius based on local mesh density."""
        # Sample vertices to estimate average nearest neighbor distance
        sample_size = min(1000, len(self.vertices))
        sample_indices = np.random.choice(len(self.vertices), sample_size, replace=False)
        sample_vertices = self.vertices[sample_indices]
        
        from scipy.spatial import cKDTree
        tree = cKDTree(sample_vertices)
        
        # Find distance to nearest neighbor for each sample point
        distances, _ = tree.query(sample_vertices, k=2)  # k=2 to exclude self
        avg_nn_distance = np.mean(distances[:, 1])  # distances[:, 1] is nearest neighbor
        
        # Use 3x the average nearest neighbor distance as search radius
        search_radius = 3.0 * avg_nn_distance
        
        print(f"    Estimated mesh density: avg NN distance = {avg_nn_distance:.3f}")
        print(f"    Using search radius: {search_radius:.3f}")
        
        return search_radius
    
    def create_spatial_mask_for_latest_object(self):
        """Create spatial bounding box mask for the most recently added object."""
        if not self.object_groups:
            return
            
        # Get indices of the latest object
        latest_indices = self.object_groups[-1]
        if len(latest_indices) > 0:
            # Use selected vertices for mask creation
            selected_verts = self.vertices[latest_indices]
            
            obj_name = f'object_{len(self.object_groups)}'
            
            # Calculate bounding box
            x_min, x_max = float(np.min(selected_verts[:, 0])), float(np.max(selected_verts[:, 0]))
            y_min, y_max = float(np.min(selected_verts[:, 1])), float(np.max(selected_verts[:, 1]))
            z_min, z_max = float(np.min(selected_verts[:, 2])), float(np.max(selected_verts[:, 2]))
            
            self.mask_definitions[obj_name] = {
                'x_min': x_min, 'x_max': x_max,
                'y_min': y_min, 'y_max': y_max,
                'z_min': z_min, 'z_max': z_max,
                'vertex_count': len(latest_indices),
                'created_at': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            # DEBUG: Print bounding box details
            print(f"Created bounding box for {obj_name}:")
            print(f"  X: [{x_min:.3f}, {x_max:.3f}] (range: {x_max-x_min:.3f})")
            print(f"  Y: [{y_min:.3f}, {y_max:.3f}] (range: {y_max-y_min:.3f})")
            print(f"  Z: [{z_min:.3f}, {z_max:.3f}] (range: {z_max-z_min:.3f})")
            print(f"  Selected vertices: {len(latest_indices)}")
            
            # DEBUG: Test how many vertices this bounding box would affect
            test_inside = (
                (self.vertices[:, 0] >= x_min) & 
                (self.vertices[:, 0] <= x_max) &
                (self.vertices[:, 1] >= y_min) & 
                (self.vertices[:, 1] <= y_max) &
                (self.vertices[:, 2] >= z_min) & 
                (self.vertices[:, 2] <= z_max)
            )
            total_affected = np.sum(test_inside)
            print(f"  Bounding box would affect {total_affected} vertices total")
            print(f"  Ratio: {total_affected/len(latest_indices):.1f}x more than selected")
    
    def undo_last_object(self, event):
        """Remove the most recently added object."""
        if self.object_groups:
            removed_obj = self.object_groups.pop()
            
            # Also remove from display groups if they exist
            if hasattr(self, 'object_display_groups') and self.object_display_groups:
                self.object_display_groups.pop()
                
            # Remove corresponding mask
            obj_name = f'object_{len(self.object_groups) + 1}'
            if obj_name in self.mask_definitions:
                del self.mask_definitions[obj_name]
            print(f"Removed Object {len(self.object_groups) + 1} ({len(removed_obj)} vertices)")
            self.update_plot()
    
    def show_preview(self, event):
        """Show preview of cleaned mesh using SEQUENTIAL cleaning."""
        if not self.object_groups and not self.current_selection:
            print("No objects selected for removal preview")
            return
            
        print("Generating cleaning preview with sequential removal...")
        
        # Start with a boolean mask for the ENTIRE original mesh
        keep_mask = np.ones(len(self.vertices), dtype=bool)
        
        # Apply each object mask sequentially to the FULL original mesh
        for i, (obj_name, bbox) in enumerate(self.mask_definitions.items()):
            print(f"  Applying {obj_name} mask to full mesh...")
            print(f"    Bounding box: X[{bbox['x_min']:.3f}, {bbox['x_max']:.3f}], "
                  f"Y[{bbox['y_min']:.3f}, {bbox['y_max']:.3f}], "
                  f"Z[{bbox['z_min']:.3f}, {bbox['z_max']:.3f}]")
            
            # Find vertices to remove in the FULL original mesh
            # ALL THREE CONDITIONS must be true (using &, not |)
            x_condition = (self.vertices[:, 0] >= bbox['x_min']) & (self.vertices[:, 0] <= bbox['x_max'])
            y_condition = (self.vertices[:, 1] >= bbox['y_min']) & (self.vertices[:, 1] <= bbox['y_max'])
            z_condition = (self.vertices[:, 2] >= bbox['z_min']) & (self.vertices[:, 2] <= bbox['z_max'])
            
            # Combine with AND - all must be true
            inside_box = x_condition & y_condition & z_condition
            
            # DEBUG: Show how many vertices satisfy each condition
            print(f"    Vertices satisfying X condition: {np.sum(x_condition)}")
            print(f"    Vertices satisfying Y condition: {np.sum(y_condition)}")
            print(f"    Vertices satisfying Z condition: {np.sum(z_condition)}")
            print(f"    Vertices satisfying ALL conditions: {np.sum(inside_box)}")
            
            # Update the keep_mask: remove vertices that are inside this box
            keep_mask &= ~inside_box
            
            removed_count = np.sum(inside_box)
            remaining_count = np.sum(keep_mask)
            print(f"    → Would remove {removed_count} vertices, {remaining_count} would remain")
        
        # Also apply current selection if any
        if self.current_selection:
            print("  Applying current selection...")
            keep_mask[self.current_selection] = False
            
            removed_count = len(self.current_selection)
            remaining_count = np.sum(keep_mask)
            print(f"    → Would remove {removed_count} vertices from current selection, {remaining_count} would remain")
        
        # Get final cleaned vertices
        cleaned_vertices = self.vertices[keep_mask]
        
        print(f"Sequential Preview: {len(self.vertices)} → {len(cleaned_vertices)} vertices "
              f"({len(cleaned_vertices)/len(self.vertices)*100:.1f}% remaining)")
        
        # Update plot with preview
        self.update_plot(preview_mode=True, cleaned_vertices=cleaned_vertices)
    
    def clear_selection(self, event):
        """Clear current selection."""
        self.current_selection = []
        self.update_plot()
    
    def save_masks(self, event):
        """Save mask definitions to JSON file."""
        if not self.mask_definitions:
            print("No masks to save")
            return
            
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        filename = f"mesh_cleaning_masks_{timestamp}.json"
        
        # Add metadata
        save_data = {
            'metadata': {
                'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                'original_vertex_count': len(self.vertices),
                'object_count': len(self.mask_definitions),
                'mesh_bounds': {
                    'x_min': float(np.min(self.vertices[:, 0])),
                    'x_max': float(np.max(self.vertices[:, 0])),
                    'y_min': float(np.min(self.vertices[:, 1])),
                    'y_max': float(np.max(self.vertices[:, 1])),
                    'z_min': float(np.min(self.vertices[:, 2])),
                    'z_max': float(np.max(self.vertices[:, 2]))
                }
            },
            'masks': self.mask_definitions
        }
        
        try:
            with open(filename, 'w') as f:
                json.dump(save_data, f, indent=2)
            print(f"Saved {len(self.mask_definitions)} masks to {filename}")
        except Exception as e:
            print(f"Error saving masks: {e}")
    
    def done_selection(self, event):
        """Finish selection and close the interface."""
        print("\nMesh cleaning setup complete!")
        print(f"Created {len(self.mask_definitions)} object masks:")
        
        total_removed = 0
        for obj_name, mask_info in self.mask_definitions.items():
            print(f"  - {obj_name}: {mask_info['vertex_count']} vertices")
            total_removed += mask_info['vertex_count']
            
        if self.mask_definitions:
            removal_percentage = (total_removed / len(self.vertices)) * 100
            print(f"Total vertices to remove: {total_removed} ({removal_percentage:.1f}%)")
        
        plt.close(self.fig)
    
    def update_plot(self, preview_mode=False, cleaned_vertices=None):
        """Update all projection plots."""
        # Clear previous plots
        for ax in self.axes:
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        
        if preview_mode and cleaned_vertices is not None:
            # Show cleaned mesh preview - downsample if needed for display
            if len(cleaned_vertices) > self.max_display_points:
                step = len(cleaned_vertices) // self.max_display_points
                vertices_to_plot = cleaned_vertices[::step]
                print(f"    Preview downsampled: {len(cleaned_vertices)} → {len(vertices_to_plot)} vertices for display")
            else:
                vertices_to_plot = cleaned_vertices
            plot_title_suffix = " (PREVIEW - After Cleaning)"
            base_color = 'green'
            base_alpha = 0.8
        else:
            # Show original mesh with selections - use display vertices
            vertices_to_plot = self.display_vertices
            plot_title_suffix = ""
            base_color = 'gray'
            base_alpha = 0.6
        
        # Create 2D projections
        xy_points = np.column_stack((vertices_to_plot[:, 0], vertices_to_plot[:, 1]))
        yz_points = np.column_stack((vertices_to_plot[:, 1], vertices_to_plot[:, 2]))
        xz_points = np.column_stack((vertices_to_plot[:, 0], vertices_to_plot[:, 2]))
        
        if not preview_mode:
            # Prepare masks for original visualization
            mask = np.ones(len(self.display_vertices), dtype=bool)
            if self.current_selection:
                mask[self.current_selection] = False
            
            # Remove points that are part of saved objects - use DISPLAY indices for visualization
            if hasattr(self, 'object_display_groups'):
                for i, display_indices in enumerate(self.object_display_groups):
                    if display_indices:
                        mask[display_indices] = False
            else:
                # Fallback for non-downsampled case
                for i, indices in enumerate(self.object_groups):
                    if indices:
                        mask[indices] = False
            
            # Plot unselected points
            if np.any(mask):
                self.ax_xy.scatter(xy_points[mask, 0], xy_points[mask, 1], 
                                 c=base_color, s=2, alpha=base_alpha)
                self.ax_yz.scatter(yz_points[mask, 0], yz_points[mask, 1], 
                                 c=base_color, s=2, alpha=base_alpha)
                self.ax_xz.scatter(xz_points[mask, 0], xz_points[mask, 1], 
                                 c=base_color, s=2, alpha=base_alpha)
            
            # Plot current selection (red)
            if self.current_selection:
                self.ax_xy.scatter(xy_points[self.current_selection, 0], 
                                 xy_points[self.current_selection, 1],
                                 c='red', s=8, alpha=1.0)
                self.ax_yz.scatter(yz_points[self.current_selection, 0], 
                                 yz_points[self.current_selection, 1],
                                 c='red', s=8, alpha=1.0)
                self.ax_xz.scatter(xz_points[self.current_selection, 0], 
                                 xz_points[self.current_selection, 1],
                                 c='red', s=8, alpha=1.0)
            
            # Plot each saved object group with different colors - use DISPLAY indices
            if hasattr(self, 'object_display_groups'):
                for i, display_indices in enumerate(self.object_display_groups):
                    if display_indices:
                        color = self.group_colors[i % len(self.group_colors)]
                        self.ax_xy.scatter(xy_points[display_indices, 0], 
                                         xy_points[display_indices, 1],
                                         c=color, s=6, alpha=0.9, label=f'Obj {i+1}')
                        self.ax_yz.scatter(yz_points[display_indices, 0], 
                                         yz_points[display_indices, 1],
                                         c=color, s=6, alpha=0.9)
                        self.ax_xz.scatter(xz_points[display_indices, 0], 
                                         xz_points[display_indices, 1],
                                         c=color, s=6, alpha=0.9)
            else:
                # Fallback for non-downsampled case
                for i, indices in enumerate(self.object_groups):
                    if indices:
                        color = self.group_colors[i % len(self.group_colors)]
                        self.ax_xy.scatter(xy_points[indices, 0], 
                                         xy_points[indices, 1],
                                         c=color, s=6, alpha=0.9, label=f'Obj {i+1}')
                        self.ax_yz.scatter(yz_points[indices, 0], 
                                         yz_points[indices, 1],
                                         c=color, s=6, alpha=0.9)
                        self.ax_xz.scatter(xz_points[indices, 0], 
                                         xz_points[indices, 1],
                                         c=color, s=6, alpha=0.9)
        else:
            # Preview mode - just show cleaned vertices
            self.ax_xy.scatter(xy_points[:, 0], xy_points[:, 1], 
                             c=base_color, s=2, alpha=base_alpha)
            self.ax_yz.scatter(yz_points[:, 0], yz_points[:, 1], 
                             c=base_color, s=2, alpha=base_alpha)
            self.ax_xz.scatter(xz_points[:, 0], xz_points[:, 1], 
                             c=base_color, s=2, alpha=base_alpha)
        
        # Set titles and labels - DOUBLED FONT SIZE
        self.ax_xy.set_title(f'XY Projection{plot_title_suffix}', fontsize=20)
        self.ax_yz.set_title(f'YZ Projection{plot_title_suffix}', fontsize=20)
        self.ax_xz.set_title(f'XZ Projection{plot_title_suffix}', fontsize=20)
        
        # Set equal aspect ratio for all projections
        for ax in self.axes:
            ax.set_aspect('equal', adjustable='box')
        
        if not preview_mode:
            # Update the lasso selectors for the new axes
            self.lasso_xy.disconnect_events()
            self.lasso_yz.disconnect_events()
            self.lasso_xz.disconnect_events()
            
            self.lasso_xy = LassoSelector(
                self.ax_xy, self.select_callback_xy, 
                button=1, useblit=True
            )
            self.lasso_yz = LassoSelector(
                self.ax_yz, self.select_callback_yz, 
                button=1, useblit=True
            )
            self.lasso_xz = LassoSelector(
                self.ax_xz, self.select_callback_xz, 
                button=1, useblit=True
            )
        
        # Update selection info
        info = f"Current selection: {len(self.current_selection)} points | "
        info += f"Saved objects: {len(self.object_groups)} | "
        if preview_mode:
            info += "PREVIEW MODE"
        else:
            info += "Draw lasso to select unwanted objects"
        self.info_text.set_text(info)
        
        # Redraw
        self.fig.canvas.draw_idle()
    
    def run(self):
        """Run the mesh cleaning interface."""
        print("Mesh Cleaning Interface")
        print("=" * 50)
        print("Instructions:")
        print("1. Draw lasso around unwanted objects in any view")
        print("2. Click 'Add Object' to save the selection")
        print("3. Repeat for multiple objects")
        print("4. Use 'Preview Clean' to see result")
        print("5. Click 'Done' when finished")
        print("=" * 50)
        
        plt.show()
        return self.mask_definitions


# Utility functions for batch processing
def apply_cleaning_masks_sequential(vertices, mask_definitions):
    """
    Apply saved cleaning masks to new mesh data using SEQUENTIAL removal.
    Each mask is applied to the FULL original mesh, not to remaining vertices.
    
    Args:
        vertices: numpy array of shape (N, 3) - new mesh vertices
        mask_definitions: dict - saved mask definitions from MeshCleaner
        
    Returns:
        keep_indices: array of indices of vertices to keep
        remaining_vertices: vertices after sequential cleaning
    """
    if 'masks' in mask_definitions:
        # Handle saved file format
        masks = mask_definitions['masks']
    else:
        # Handle direct mask format
        masks = mask_definitions
    
    # Start with a boolean mask for the ENTIRE mesh
    keep_mask = np.ones(len(vertices), dtype=bool)
    
    print(f"Starting sequential cleaning with {len(vertices)} vertices...")
    
    # Apply each mask sequentially to the FULL original mesh
    for obj_name, bbox in masks.items():
        print(f"  Applying {obj_name} mask to full mesh...")
        print(f"    Bounding box: X[{bbox['x_min']:.3f}, {bbox['x_max']:.3f}], "
              f"Y[{bbox['y_min']:.3f}, {bbox['y_max']:.3f}], "
              f"Z[{bbox['z_min']:.3f}, {bbox['z_max']:.3f}]")
        
        # Find vertices to remove in the FULL mesh
        x_condition = (vertices[:, 0] >= bbox['x_min']) & (vertices[:, 0] <= bbox['x_max'])
        y_condition = (vertices[:, 1] >= bbox['y_min']) & (vertices[:, 1] <= bbox['y_max'])
        z_condition = (vertices[:, 2] >= bbox['z_min']) & (vertices[:, 2] <= bbox['z_max'])
        
        # Combine with AND - all must be true
        inside_box = x_condition & y_condition & z_condition
        
        # DEBUG: Show how many vertices satisfy each condition
        print(f"    Vertices satisfying X condition: {np.sum(x_condition)}")
        print(f"    Vertices satisfying Y condition: {np.sum(y_condition)}")
        print(f"    Vertices satisfying Z condition: {np.sum(z_condition)}")
        print(f"    Vertices satisfying ALL conditions: {np.sum(inside_box)}")
        
        # Update the keep_mask: remove vertices that are inside this box
        keep_mask &= ~inside_box
        
        removed_count = np.sum(inside_box)
        remaining_count = np.sum(keep_mask)
        print(f"    → Would remove {removed_count} vertices, {remaining_count} would remain")
    
    # Get indices of vertices to keep
    keep_indices = np.where(keep_mask)[0]
    remaining_vertices = vertices[keep_mask]
    
    print(f"Sequential cleaning complete: {len(vertices)} → {len(remaining_vertices)} vertices")
    return keep_indices, remaining_vertices

def apply_cleaning_masks(vertices, mask_definitions):
    """
    Apply saved cleaning masks to new mesh data using SEQUENTIAL removal.
    
    Args:
        vertices: numpy array of shape (N, 3) - new mesh vertices
        mask_definitions: dict - saved mask definitions from MeshCleaner
        
    Returns:
        keep_mask: boolean array indicating which vertices to keep
    """
    keep_indices, _ = apply_cleaning_masks_sequential(vertices, mask_definitions)
    
    # Convert indices back to boolean mask
    keep_mask = np.zeros(len(vertices), dtype=bool)
    keep_mask[keep_indices] = True
    
    return keep_mask

def load_cleaning_masks(filename):
    """Load saved cleaning masks from JSON file."""
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading masks: {e}")
        return None

def clean_mesh_with_masks(vertices, faces, mask_definitions):
    """
    Clean a mesh by removing vertices and faces based on saved masks using SEQUENTIAL removal.
    
    Args:
        vertices: numpy array of shape (N, 3)
        faces: numpy array of shape (M, 3) - triangle faces
        mask_definitions: dict - saved mask definitions
        
    Returns:
        cleaned_vertices: numpy array - vertices after cleaning
        cleaned_faces: numpy array - faces after cleaning
        vertex_mapping: dict - mapping from old to new vertex indices
    """
    keep_indices, cleaned_vertices = apply_cleaning_masks_sequential(vertices, mask_definitions)
    
    # Create vertex mapping
    old_to_new = {}
    for new_idx, old_idx in enumerate(keep_indices):
        old_to_new[old_idx] = new_idx
    
    # Update faces
    cleaned_faces = []
    for face in faces:
        # Check if all vertices of this face are kept
        if all(v in old_to_new for v in face):
            new_face = [old_to_new[v] for v in face]
            cleaned_faces.append(new_face)
    
    cleaned_faces = np.array(cleaned_faces)
    
    return cleaned_vertices, cleaned_faces, old_to_new



import open3d as o3d

def load_object_for_cleaning(config):
    """
    Load a mesh file, align it with SMPL mesh, and create a transformed mesh
    with mass preservation scaling.
    
    Args:
        config: Configuration object
        smpl_vertices: Vertices of the SMPL mesh for alignment
        
    Returns:
        aligned_input_vertices: Aligned input vertices (point-to-point with SMPL)
        original_vertices: Original untransformed vertices
        transformed_mesh: Open3D mesh object with all transformations applied
        transformation_params: Combined transformation parameters
    """
    
    
    print(f"Loading mesh file: {config.obj_file}")
    


    # Get file extension to determine file type
    extension = config.obj_file.split('.')[-1].lower()  # Convert to lowercase for consistency
    
    
    # Load the mesh based on file extension
    if extension in ['obj', 'ply', 'stl', 'off', 'gltf', 'glb']:
        # Open3D supports these formats natively

         
        original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
        input_vertices = np.asarray(original_mesh.vertices)
        original_vertices = input_vertices.copy()  # Save original vertices
        print(f"Loaded {len(input_vertices)} vertices from {config.obj_file}")
    else:
        print(f"Unsupported file format: {extension}")

     
    
     
        
    return  original_vertices 
 

# # Example usage
# if __name__ == "__main__":
#     # Example: Create some sample 3D data
#     np.random.seed(42)
    
#     # Main object (sphere-like)
#     main_object = np.random.randn(50000, 3) * 0.5
    
#     # Unwanted objects
#     unwanted1 = np.random.randn(5000, 3) * 0.2 + [2, 0, 0]  # Object to the right
#     unwanted2 = np.random.randn(3000, 3) * 0.15 + [-1.5, 1, 0.5]  # Object to the left
    
#     # Combine all
#     sample_vertices = np.vstack([main_object, unwanted1, unwanted2])
    
#     print(f"Created sample data with {len(sample_vertices)} vertices")
#     print("This includes a main object and 2 unwanted objects")
    
#     # Run the cleaner (NO DOWNSAMPLING)
#     cleaner = MeshCleaner(sample_vertices)
#     masks = cleaner.run()
    
#     # Example of applying masks to new data
#     if masks:
#         print("\nApplying masks to sample data...")
#         keep_indices, cleaned_vertices = apply_cleaning_masks_sequential(sample_vertices, masks)
#         print(f"Sequential Cleaned: {len(sample_vertices)} → {len(cleaned_vertices)} vertices")



## code for batch processing
import numpy as np
import json
import time

def clean_vertices_with_masks(vertices, mask_definitions, verbose=False):
    """
    Clean vertices by applying saved cleaning masks using SEQUENTIAL removal.
    
    Args:
        vertices: numpy array of shape (N, 3) - mesh vertices to clean
        mask_definitions: dict - saved mask definitions from MeshCleaner
                         Can be either direct masks dict or loaded JSON with 'masks' key
        verbose: bool - whether to print detailed progress information
        
    Returns:
        cleaned_vertices: numpy array - vertices after cleaning
        keep_indices: numpy array - indices of original vertices that were kept
        removal_stats: dict - statistics about the cleaning process
    """
    
    start_time = time.time()
    
    # Handle different mask definition formats
    if 'masks' in mask_definitions:
        # Handle saved JSON file format
        masks = mask_definitions['masks']
        if verbose:
            print(f"Loaded masks from JSON format with {len(masks)} objects")
    else:
        # Handle direct mask format
        masks = mask_definitions
        if verbose:
            print(f"Using direct mask format with {len(masks)} objects")
    
    if not masks:
        if verbose:
            print("No masks provided - returning original vertices")
        return vertices, np.arange(len(vertices)), {'removed_count': 0, 'removal_percentage': 0.0}
    
    # Start with a boolean mask for the ENTIRE mesh
    keep_mask = np.ones(len(vertices), dtype=bool)
    original_count = len(vertices)
    
    if verbose:
        print(f"Starting sequential cleaning with {original_count} vertices...")
    
    # Apply each mask sequentially to the FULL original mesh
    for i, (obj_name, bbox) in enumerate(masks.items()):
        if verbose:
            print(f"  [{i+1}/{len(masks)}] Applying {obj_name} mask...")
        
        # Find vertices to remove in the FULL mesh
        # ALL THREE CONDITIONS must be true (using &, not |)
        x_condition = (vertices[:, 0] >= bbox['x_min']) & (vertices[:, 0] <= bbox['x_max'])
        y_condition = (vertices[:, 1] >= bbox['y_min']) & (vertices[:, 1] <= bbox['y_max'])
        z_condition = (vertices[:, 2] >= bbox['z_min']) & (vertices[:, 2] <= bbox['z_max'])
        
        # Combine with AND - all must be true
        inside_box = x_condition & y_condition & z_condition
        
        # Update the keep_mask: remove vertices that are inside this box
        vertices_before = np.sum(keep_mask)
        keep_mask &= ~inside_box
        vertices_after = np.sum(keep_mask)
        
        removed_this_step = vertices_before - vertices_after
        
        if verbose:
            print(f"    → Removed {removed_this_step} vertices, {vertices_after} remaining")
    
    # Get indices of vertices to keep and the cleaned vertices
    keep_indices = np.where(keep_mask)[0]
    cleaned_vertices = vertices[keep_mask]
    
    # Calculate statistics
    removed_count = original_count - len(cleaned_vertices)
    removal_percentage = (removed_count / original_count) * 100
    
    removal_stats = {
        'original_count': original_count,
        'cleaned_count': len(cleaned_vertices),
        'removed_count': removed_count,
        'removal_percentage': removal_percentage,
        'masks_applied': len(masks),
        'processing_time': time.time() - start_time
    }
    
    if verbose:
        print(f"Sequential cleaning complete: {original_count} → {len(cleaned_vertices)} vertices")
        print(f"Removed {removed_count} vertices ({removal_percentage:.1f}%)")
        print(f"Processing time: {removal_stats['processing_time']:.3f} seconds")
    
    return cleaned_vertices, keep_indices, removal_stats


def batch_clean_meshes(vertex_list, mask_definitions, verbose=False):
    """
    Clean multiple meshes using the same mask definitions.
    
    Args:
        vertex_list: list of numpy arrays - each array is vertices for one mesh
        mask_definitions: dict - saved mask definitions from MeshCleaner
        verbose: bool - whether to print progress information
        
    Returns:
        cleaned_meshes: list of numpy arrays - cleaned vertices for each mesh
        batch_stats: dict - overall statistics for the batch processing
    """
    
    if verbose:
        print(f"Starting batch cleaning of {len(vertex_list)} meshes...")
        print("=" * 60)
    
    cleaned_meshes = []
    all_stats = []
    
    for i, vertices in enumerate(vertex_list):
        if verbose:
            print(f"\nProcessing mesh {i+1}/{len(vertex_list)} ({len(vertices)} vertices)...")
        
        # Clean this mesh
        cleaned_vertices, keep_indices, stats = clean_vertices_with_masks(
            vertices, mask_definitions, verbose=verbose
        )
        
        cleaned_meshes.append(cleaned_vertices)
        all_stats.append(stats)
    
    # Calculate batch statistics
    total_original = sum(stats['original_count'] for stats in all_stats)
    total_cleaned = sum(stats['cleaned_count'] for stats in all_stats)
    total_removed = sum(stats['removed_count'] for stats in all_stats)
    total_time = sum(stats['processing_time'] for stats in all_stats)
    
    batch_stats = {
        'meshes_processed': len(vertex_list),
        'total_original_vertices': total_original,
        'total_cleaned_vertices': total_cleaned,
        'total_removed_vertices': total_removed,
        'overall_removal_percentage': (total_removed / total_original) * 100 if total_original > 0 else 0,
        'total_processing_time': total_time,
        'average_time_per_mesh': total_time / len(vertex_list) if vertex_list else 0,
        'individual_stats': all_stats
    }
    
    if verbose:
        print("\n" + "=" * 60)
        print("BATCH PROCESSING COMPLETE")
        print("=" * 60)
        print(f"Meshes processed: {batch_stats['meshes_processed']}")
        print(f"Total vertices: {total_original} → {total_cleaned}")
        print(f"Total removed: {total_removed} ({batch_stats['overall_removal_percentage']:.1f}%)")
        print(f"Total time: {total_time:.3f} seconds")
        print(f"Average time per mesh: {batch_stats['average_time_per_mesh']:.3f} seconds")
    
    return cleaned_meshes, batch_stats


def load_masks_from_file(filename):
    """
    Load saved cleaning masks from JSON file.
    
    Args:
        filename: str - path to the JSON file with saved masks
        
    Returns:
        mask_definitions: dict - loaded mask definitions
    """
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading masks from {filename}: {e}")
        return None


def save_cleaned_vertices(cleaned_vertices, output_path, format='npy'):
    """
    Save cleaned vertices to file.
    
    Args:
        cleaned_vertices: numpy array - vertices to save
        output_path: str - path where to save (without extension)
        format: str - 'npy' or 'txt' format
    """
    if format == 'npy':
        np.save(f"{output_path}.npy", cleaned_vertices)
        print(f"Saved {len(cleaned_vertices)} vertices to {output_path}.npy")
    elif format == 'txt':
        np.savetxt(f"{output_path}.txt", cleaned_vertices)
        print(f"Saved {len(cleaned_vertices)} vertices to {output_path}.txt")
    else:
        raise ValueError("Format must be 'npy' or 'txt'")
 