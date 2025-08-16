import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import LassoSelector, Button
from matplotlib.path import Path
import matplotlib.colors as mcolors

class CorrespondenceSelector:
    def __init__(self, points1, points2):
        """
        A tool for selecting corresponding points between two point clouds.
        
        Args:
            points1: numpy array of shape (N, 3) representing first point cloud
            points2: numpy array of shape (M, 3) representing second point cloud
        """
        self.points1 = points1
        self.points2 = points2
        self.current_selection1 = []
        self.current_selection2 = []
        self.correspondence_pairs = []  # List of (indices1, indices2) pairs
        
        # Create main figure with 2x3 layout - maximizing figure size
        self.fig, self.axes = plt.subplots(2, 3, figsize=(16, 10))
        
        # First row for points1, second row for points2
        self.ax1_xz, self.ax1_yz, self.ax1_xy = self.axes[0]
        self.ax2_xz, self.ax2_yz, self.ax2_xy = self.axes[1]
        
        # Remove tick labels
        for ax in self.axes.flatten():
            ax.set_xticks([])
            ax.set_yticks([])
        
        # Set up lasso selectors for each projection
        # Cloud 1 selectors
        self.lasso1_xz = LassoSelector(
            self.ax1_xz, self.select_callback_1_xz, 
            button=1, useblit=True
        )
        
        self.lasso1_yz = LassoSelector(
            self.ax1_yz, self.select_callback_1_yz, 
            button=1, useblit=True
        )
        
        self.lasso1_xy = LassoSelector(
            self.ax1_xy, self.select_callback_1_xy, 
            button=1, useblit=True
        )
        
        # Cloud 2 selectors
        self.lasso2_xz = LassoSelector(
            self.ax2_xz, self.select_callback_2_xz, 
            button=1, useblit=True
        )
        
        self.lasso2_yz = LassoSelector(
            self.ax2_yz, self.select_callback_2_yz, 
            button=1, useblit=True
        )
        
        self.lasso2_xy = LassoSelector(
            self.ax2_xy, self.select_callback_2_xy, 
            button=1, useblit=True
        )
        
        # Set up buttons
        self.setup_buttons()
        
        # Define colors for correspondence groups
        self.group_colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow', 'red', 'brown', 'pink']
        
        # Selection info text
        self.info_text = self.fig.text(0.5, 0.01, '', ha='center')
        
        # Optimize layout to use more space
        plt.subplots_adjust(left=0.02, right=0.98, bottom=0.07, top=0.98, hspace=0.2, wspace=0.02)
        
        self.current_legend = None
        # Update plot
        self.update_plot()
    
    def setup_buttons(self):
        """Set up interaction buttons."""
        # Create button axes with more space and better positioning
        ax_append = plt.axes([0.6, 0.01, 0.15, 0.05])
        ax_clear = plt.axes([0.75, 0.01, 0.13, 0.05])
        ax_done = plt.axes([0.88, 0.01, 0.10, 0.05])
        
        # Create styled buttons with better colors
        self.btn_append = Button(ax_append, 'Append Correspondence', 
                                color='lightgreen', hovercolor='palegreen')
        self.btn_clear = Button(ax_clear, 'Clear Selection', 
                               color='lightblue', hovercolor='skyblue')
        self.btn_done = Button(ax_done, 'Done', 
                              color='coral', hovercolor='lightcoral')
        
        # Add font styling
        for btn in [self.btn_append, self.btn_clear, self.btn_done]:
            btn.label.set_fontweight('bold')
            btn.label.set_fontsize(11)
        
        self.btn_append.on_clicked(self.append_correspondence)
        self.btn_clear.on_clicked(self.clear_selection)
        self.btn_done.on_clicked(self.done_selection)
    
    # Selection callbacks for cloud 1
    def select_callback_1_xy(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points1[:, 0], self.points1[:, 1]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection1 = selected.tolist()
        self.update_plot()
    
    def select_callback_1_yz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points1[:, 1], self.points1[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection1 = selected.tolist()
        self.update_plot()
    
    def select_callback_1_xz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points1[:, 0], self.points1[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection1 = selected.tolist()
        self.update_plot()
    
    # Selection callbacks for cloud 2
    def select_callback_2_xy(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points2[:, 0], self.points2[:, 1]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection2 = selected.tolist()
        self.update_plot()
    
    def select_callback_2_yz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points2[:, 1], self.points2[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection2 = selected.tolist()
        self.update_plot()
    
    def select_callback_2_xz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points2[:, 0], self.points2[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection2 = selected.tolist()
        self.update_plot()
    
    def append_correspondence(self, event):
        """Append current selections as a correspondence pair."""
        if self.current_selection1 and self.current_selection2:
            self.correspondence_pairs.append((
                self.current_selection1.copy(),
                self.current_selection2.copy()
            ))
            print(f"Saved correspondence pair {len(self.correspondence_pairs)}:")
            print(f"  - Cloud 1: {len(self.current_selection1)} points")
            print(f"  - Cloud 2: {len(self.current_selection2)} points")
            
            self.current_selection1 = []
            self.current_selection2 = []
            self.update_plot()
    
    def clear_selection(self, event):
        """Clear current selections."""
        self.current_selection1 = []
        self.current_selection2 = []
        self.update_plot()
    
    def done_selection(self, event):
        """Finish selection and return correspondence pairs."""
        print("\nFinal correspondence pairs:")
        for i, (indices1, indices2) in enumerate(self.correspondence_pairs):
            print(f"Pair {i+1}:")
            print(f"  - Cloud 1: {len(indices1)} points")
            print(f"  - Cloud 2: {len(indices2)} points")
        plt.close(self.fig)
    
    def update_plot(self):
        """Update all projection plots with current selections and correspondences."""
        # Clear previous plots
        for ax in self.axes.flatten():
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        
        # Create 2D projections for both clouds
        xy1_points = np.column_stack((self.points1[:, 0], self.points1[:, 1]))
        yz1_points = np.column_stack((self.points1[:, 1], self.points1[:, 2]))
        xz1_points = np.column_stack((self.points1[:, 0], self.points1[:, 2]))
        
        xy2_points = np.column_stack((self.points2[:, 0], self.points2[:, 1]))
        yz2_points = np.column_stack((self.points2[:, 1], self.points2[:, 2]))
        xz2_points = np.column_stack((self.points2[:, 0], self.points2[:, 2]))
        
        # Prepare masks for cloud 1
        mask1 = np.ones(len(self.points1), dtype=bool)
        if self.current_selection1:
            mask1[self.current_selection1] = False
        
        # Prepare masks for cloud 2
        mask2 = np.ones(len(self.points2), dtype=bool)
        if self.current_selection2:
            mask2[self.current_selection2] = False
        
        # Remove points in previous correspondence pairs from masks
        for i, (indices1, indices2) in enumerate(self.correspondence_pairs):
            mask1[indices1] = False
            mask2[indices2] = False
        
        # Plot unselected points in cloud 1
        if np.any(mask1):
            self.ax1_xy.scatter(xy1_points[mask1, 0], xy1_points[mask1, 1], c='gray', s=5, alpha=0.6)
            self.ax1_yz.scatter(yz1_points[mask1, 0], yz1_points[mask1, 1], c='gray', s=5, alpha=0.6)
            self.ax1_xz.scatter(xz1_points[mask1, 0], xz1_points[mask1, 1], c='gray', s=5, alpha=0.6)
        
        # Plot unselected points in cloud 2
        if np.any(mask2):
            self.ax2_xy.scatter(xy2_points[mask2, 0], xy2_points[mask2, 1], c='gray', s=5, alpha=0.6)
            self.ax2_yz.scatter(yz2_points[mask2, 0], yz2_points[mask2, 1], c='gray', s=5, alpha=0.6)
            self.ax2_xz.scatter(xz2_points[mask2, 0], xz2_points[mask2, 1], c='gray', s=5, alpha=0.6)
        
        # Plot current selection in cloud 1 (red)
        if self.current_selection1:
            self.ax1_xy.scatter(
                xy1_points[self.current_selection1, 0], 
                xy1_points[self.current_selection1, 1],
                c='red', s=10
            )
            self.ax1_yz.scatter(
                yz1_points[self.current_selection1, 0], 
                yz1_points[self.current_selection1, 1],
                c='red', s=10
            )
            self.ax1_xz.scatter(
                xz1_points[self.current_selection1, 0], 
                xz1_points[self.current_selection1, 1],
                c='red', s=10
            )
        
        # Plot current selection in cloud 2 (red)
        if self.current_selection2:
            self.ax2_xy.scatter(
                xy2_points[self.current_selection2, 0], 
                xy2_points[self.current_selection2, 1],
                c='red', s=10
            )
            self.ax2_yz.scatter(
                yz2_points[self.current_selection2, 0], 
                yz2_points[self.current_selection2, 1],
                c='red', s=10
            )
            self.ax2_xz.scatter(
                xz2_points[self.current_selection2, 0], 
                xz2_points[self.current_selection2, 1],
                c='red', s=10
            )
        
        # Plot each correspondence pair with matching colors
        for i, (indices1, indices2) in enumerate(self.correspondence_pairs):
            color = self.group_colors[i % len(self.group_colors)]
            
            # Plot cloud 1 correspondence points
            self.ax1_xy.scatter(xy1_points[indices1, 0], xy1_points[indices1, 1], c=color, s=10)
            self.ax1_yz.scatter(yz1_points[indices1, 0], yz1_points[indices1, 1], c=color, s=10)
            self.ax1_xz.scatter(xz1_points[indices1, 0], xz1_points[indices1, 1], c=color, s=10)
            
            # Plot cloud 2 correspondence points
            self.ax2_xy.scatter(xy2_points[indices2, 0], xy2_points[indices2, 1], c=color, s=10)
            self.ax2_yz.scatter(yz2_points[indices2, 0], yz2_points[indices2, 1], c=color, s=10)
            self.ax2_xz.scatter(xz2_points[indices2, 0], xz2_points[indices2, 1], c=color, s=10)
            
            # Add correspondence labels to each view
            # Cloud 1
            self.ax1_xy.text(
                np.mean(xy1_points[indices1, 0]), 
                np.mean(xy1_points[indices1, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            self.ax1_yz.text(
                np.mean(yz1_points[indices1, 0]), 
                np.mean(yz1_points[indices1, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            self.ax1_xz.text(
                np.mean(xz1_points[indices1, 0]), 
                np.mean(xz1_points[indices1, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            
            # Cloud 2
            self.ax2_xy.text(
                np.mean(xy2_points[indices2, 0]), 
                np.mean(xy2_points[indices2, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            self.ax2_yz.text(
                np.mean(yz2_points[indices2, 0]), 
                np.mean(yz2_points[indices2, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            self.ax2_xz.text(
                np.mean(xz2_points[indices2, 0]), 
                np.mean(xz2_points[indices2, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
        
        # Update the lasso selectors for the new axes
        # Cloud 1
        self.lasso1_xy.disconnect_events()
        self.lasso1_yz.disconnect_events()
        self.lasso1_xz.disconnect_events()
        
        self.lasso1_xy = LassoSelector(
            self.ax1_xy, self.select_callback_1_xy, 
            button=1, useblit=True
        )
        self.lasso1_yz = LassoSelector(
            self.ax1_yz, self.select_callback_1_yz, 
            button=1, useblit=True
        )
        self.lasso1_xz = LassoSelector(
            self.ax1_xz, self.select_callback_1_xz, 
            button=1, useblit=True
        )
        
        # Cloud 2
        self.lasso2_xy.disconnect_events()
        self.lasso2_yz.disconnect_events()
        self.lasso2_xz.disconnect_events()
        
        self.lasso2_xy = LassoSelector(
            self.ax2_xy, self.select_callback_2_xy, 
            button=1, useblit=True
        )
        self.lasso2_yz = LassoSelector(
            self.ax2_yz, self.select_callback_2_yz, 
            button=1, useblit=True
        )
        self.lasso2_xz = LassoSelector(
            self.ax2_xz, self.select_callback_2_xz, 
            button=1, useblit=True
        )
        
        # Set equal aspect ratio for all projections
        for ax in self.axes.flatten():
            ax.set_aspect('equal', adjustable='box')
        
        # Add boxes around each row to distinguish between clouds
        self._add_row_boxes()
        
        # Update selection info
        info = f"Cloud 1: {len(self.current_selection1)} points | "
        info += f"Cloud 2: {len(self.current_selection2)} points | "
        info += f"Saved correspondences: {len(self.correspondence_pairs)}"
        self.info_text.set_text(info)
        
        # Redraw
        self.fig.canvas.draw_idle()
    
    def _add_row_boxes(self):
        """Add boxes around each row to distinguish between clouds."""
        # Add box around first row
        bbox1 = plt.Rectangle(
            xy=(0.01, 0.53), 
            width=0.98, 
            height=0.45,
            transform=self.fig.transFigure,
            fill=False,
            edgecolor='darkblue',
            linestyle='--',
            linewidth=2,
            alpha=0.7
        )
        
        # Add box around second row
        bbox2 = plt.Rectangle(
            xy=(0.01, 0.07), 
            width=0.98, 
            height=0.45,
            transform=self.fig.transFigure,
            fill=False,
            edgecolor='darkred',
            linestyle='--',
            linewidth=2,
            alpha=0.7
        )
        
        # Add boxes to figure
        self.fig.patches = []  # Clear any existing patches
        self.fig.patches.extend([bbox1, bbox2])
        
        # Add row labels
        self.fig.text(0.02, 0.75, "input", fontsize=14, fontweight='bold', color='darkblue')
        self.fig.text(0.02, 0.3, "SMPL", fontsize=14, fontweight='bold', color='darkred')
    
    def run(self):
        """Run the application."""
        plt.show()
        return self.correspondence_pairs
 



 #### correspondence selector done ### 
 

 ## below is a simplified code for vertex selection. Upload a point cloud and select the vertices, then save the indices of the selected vertices to a file. 
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import LassoSelector, Button
from matplotlib.path import Path
from mpl_toolkits.mplot3d import Axes3D

class VertexSelector:
    def __init__(self, vertices):
        """
        A tool for selecting vertices from a single mesh using lasso selection.
        
        Args:
            vertices: numpy array of shape (N, 3) representing the mesh vertices
        """
        self.vertices = vertices.copy()  # Keep original
        self.display_vertices = vertices.copy()  # For display (can be flipped)
        self.selected_groups = []  # List of groups of selected indices
        self.current_selection = []  # Current lasso selection
        
        # Flip states for each projection
        self.flip_x = False
        self.flip_y = False
        self.flip_z_xz = False  # Z flip for XZ view
        self.flip_z_yz = False  # Z flip for YZ view
        
        # Create main figure with 1x3 layout
        self.fig = plt.figure(figsize=(20, 8))
        
        # Create three subplots: XZ, YZ, and 3D with more space for buttons
        self.ax_xz = plt.subplot(131)
        self.ax_yz = plt.subplot(132)
        self.ax_3d = plt.subplot(133, projection='3d')
        
        # Remove tick labels for 2D views
        self.ax_xz.set_xticks([])
        self.ax_xz.set_yticks([])
        self.ax_yz.set_xticks([])
        self.ax_yz.set_yticks([])
        
        # Set up lasso selectors for 2D projections
        self.lasso_xz = LassoSelector(
            self.ax_xz, self.select_callback_xz, 
            button=1, useblit=True
        )
        
        self.lasso_yz = LassoSelector(
            self.ax_yz, self.select_callback_yz, 
            button=1, useblit=True
        )
        
        # Set up buttons
        self.setup_buttons()
        
        # Selection info text
        self.info_text = self.fig.text(0.5, 0.02, '', ha='center', fontsize=12)
        
        # Adjust layout to make room for flip buttons
        plt.subplots_adjust(left=0.02, right=0.98, bottom=0.15, top=0.85, wspace=0.15)
        #plt.subplots_adjust(left=0.02, right=0.98, bottom=0.22, top=0.92, wspace=0.15)

        # Update plot
        self.update_plot()
    
    def setup_buttons(self):
        """Set up interaction buttons."""
        # Main control buttons (bottom)
        ax_append = plt.axes([0.2, 0.02, 0.15, 0.06])
        ax_undo = plt.axes([0.36, 0.02, 0.15, 0.06])
        ax_reset = plt.axes([0.52, 0.02, 0.15, 0.06])
        ax_done = plt.axes([0.68, 0.02, 0.15, 0.06])

        self.btn_append = Button(ax_append, 'Append Selection', 
                                color='lightgreen', hovercolor='palegreen')
        self.btn_undo = Button(ax_undo, 'Undo Last Group', 
                              color='lightyellow', hovercolor='yellow')
        self.btn_reset = Button(ax_reset, 'Reset All', 
                               color='lightcoral', hovercolor='coral')
        self.btn_done = Button(ax_done, 'Done', 
                              color='lightblue', hovercolor='skyblue')

        # Flip buttons for XZ projection (centered at bottom of XZ plot)
        # Calculate center position for XZ plot (roughly spans 0.02 to 0.32)
        xz_center = 0.17  # Center of XZ plot area
        button_width = 0.03
        button_spacing = 0.06

        ax_flip_x = plt.axes([xz_center - button_width - button_spacing/2, 0.10, button_width, 0.03])
        ax_flip_z_xz = plt.axes([xz_center + button_spacing/2, 0.10, button_width, 0.03])

        self.btn_flip_x = Button(ax_flip_x, 'Flip X', 
                                color='lightsteelblue', hovercolor='steelblue')
        self.btn_flip_z_xz = Button(ax_flip_z_xz, 'Flip Z', 
                                   color='lightsteelblue', hovercolor='steelblue')

        # Flip buttons for YZ projection (centered at bottom of YZ plot)
        # Calculate center position for YZ plot (roughly spans 0.35 to 0.65)
        yz_center = 0.50  # Center of YZ plot area

        ax_flip_y = plt.axes([yz_center - button_width - button_spacing/2, 0.10, button_width, 0.03])
        ax_flip_z_yz = plt.axes([yz_center + button_spacing/2, 0.10, button_width, 0.03])

        self.btn_flip_y = Button(ax_flip_y, 'Flip Y', 
                                color='lightsteelblue', hovercolor='steelblue')
        self.btn_flip_z_yz = Button(ax_flip_z_yz, 'Flip Z', 
                                   color='lightsteelblue', hovercolor='steelblue')

        # Style all buttons
        main_buttons = [self.btn_append, self.btn_undo, self.btn_reset, self.btn_done]
        flip_buttons = [self.btn_flip_x, self.btn_flip_z_xz, self.btn_flip_y, self.btn_flip_z_yz]

        # Style main buttons
        for btn in main_buttons:
            btn.label.set_fontweight('bold')
            btn.label.set_fontsize(10)

        # Style flip buttons (smaller font)
        for btn in flip_buttons:
            btn.label.set_fontweight('bold')
            btn.label.set_fontsize(8)

        # Connect button callbacks
        self.btn_append.on_clicked(self.append_selection)
        self.btn_undo.on_clicked(self.undo_last_group)
        self.btn_reset.on_clicked(self.reset_all)
        self.btn_done.on_clicked(self.done_selection)

        # Connect flip button callbacks
        self.btn_flip_x.on_clicked(self.flip_x_axis)
        self.btn_flip_z_xz.on_clicked(self.flip_z_axis_xz)
        self.btn_flip_y.on_clicked(self.flip_y_axis)
        self.btn_flip_z_yz.on_clicked(self.flip_z_axis_yz)

    def flip_x_axis(self, event):
        """Flip X axis for XZ projection."""
        self.flip_x = not self.flip_x
        self.update_display_vertices()
        print(f"X axis flipped: {self.flip_x}")
        self.update_plot()
    
    def flip_y_axis(self, event):
        """Flip Y axis for YZ projection."""
        self.flip_y = not self.flip_y
        self.update_display_vertices()
        print(f"Y axis flipped: {self.flip_y}")
        self.update_plot()
    
    def flip_z_axis_xz(self, event):
        """Flip Z axis for XZ projection."""
        self.flip_z_xz = not self.flip_z_xz
        self.update_display_vertices()
        print(f"Z axis (XZ view) flipped: {self.flip_z_xz}")
        self.update_plot()
    
    def flip_z_axis_yz(self, event):
        """Flip Z axis for YZ projection."""
        self.flip_z_yz = not self.flip_z_yz
        self.update_display_vertices()
        print(f"Z axis (YZ view) flipped: {self.flip_z_yz}")
        self.update_plot()
    
    def update_display_vertices(self):
        """Update display vertices based on flip states."""
        self.display_vertices = self.vertices.copy()
        
        if self.flip_x:
            self.display_vertices[:, 0] = -self.display_vertices[:, 0]
        if self.flip_y:
            self.display_vertices[:, 1] = -self.display_vertices[:, 1]
        # Note: Z flipping is handled per-view in the plotting
    
    def select_callback_xz(self, verts):
        """Callback for XZ projection lasso selection."""
        path = Path(verts)
        # Use display vertices with appropriate Z flipping for XZ view
        z_coords = -self.display_vertices[:, 2] if self.flip_z_xz else self.display_vertices[:, 2]
        points_2d = np.column_stack((self.display_vertices[:, 0], z_coords))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection = selected.tolist()
        self.update_plot()
    
    def select_callback_yz(self, verts):
        """Callback for YZ projection lasso selection."""
        path = Path(verts)
        # Use display vertices with appropriate Z flipping for YZ view
        z_coords = -self.display_vertices[:, 2] if self.flip_z_yz else self.display_vertices[:, 2]
        points_2d = np.column_stack((self.display_vertices[:, 1], z_coords))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection = selected.tolist()
        self.update_plot()
    
    def append_selection(self, event):
        """Append current selection as a new group."""
        if self.current_selection:
            # Get all currently selected indices
            all_selected = self.get_all_selected_indices()
            
            # Add new selections, avoiding duplicates
            new_indices = [idx for idx in self.current_selection if idx not in all_selected]
            
            if new_indices:
                self.selected_groups.append(new_indices)
                print(f"Added group {len(self.selected_groups)} with {len(new_indices)} new vertices. Total selected: {len(self.get_all_selected_indices())}")
            
            self.current_selection = []
            self.update_plot()
    
    def undo_last_group(self, event):
        """Remove the last appended group."""
        if self.selected_groups:
            removed_group = self.selected_groups.pop()
            print(f"Removed last group with {len(removed_group)} vertices. Total selected: {len(self.get_all_selected_indices())}")
            self.update_plot()
        else:
            print("No groups to undo")
    
    def reset_all(self, event):
        """Reset all selections."""
        self.selected_groups = []
        self.current_selection = []
        print("Reset all selections")
        self.update_plot()
    
    def get_all_selected_indices(self):
        """Get all selected indices from all groups."""
        all_indices = []
        for group in self.selected_groups:
            all_indices.extend(group)
        return all_indices
    
    def done_selection(self, event):
        """Finish selection and close the tool."""
        total_selected = len(self.get_all_selected_indices())
        print(f"Selection complete: {total_selected} vertices selected in {len(self.selected_groups)} groups")
        plt.close(self.fig)
    
    def update_plot(self):
        """Update all plots with current selections."""
        # Clear all axes
        self.ax_xz.clear()
        self.ax_yz.clear()
        self.ax_3d.clear()
        
        # Remove tick labels for 2D views
        self.ax_xz.set_xticks([])
        self.ax_xz.set_yticks([])
        self.ax_yz.set_xticks([])
        self.ax_yz.set_yticks([])
        
        # Create 2D projections with flipping
        z_coords_xz = -self.display_vertices[:, 2] if self.flip_z_xz else self.display_vertices[:, 2]
        z_coords_yz = -self.display_vertices[:, 2] if self.flip_z_yz else self.display_vertices[:, 2]
        
        xz_points = np.column_stack((self.display_vertices[:, 0], z_coords_xz))
        yz_points = np.column_stack((self.display_vertices[:, 1], z_coords_yz))
        
        # Get all selected indices
        all_selected = self.get_all_selected_indices()
        
        # Create masks for different point categories
        mask_unselected = np.ones(len(self.vertices), dtype=bool)
        mask_selected = np.zeros(len(self.vertices), dtype=bool)
        mask_current = np.zeros(len(self.vertices), dtype=bool)
        
        if all_selected:
            mask_selected[all_selected] = True
            mask_unselected[all_selected] = False
        
        if self.current_selection:
            mask_current[self.current_selection] = True
            mask_unselected[self.current_selection] = False
        
        # Plot XZ projection
        if np.any(mask_unselected):
            self.ax_xz.scatter(xz_points[mask_unselected, 0], xz_points[mask_unselected, 1], 
                              c='gray', s=2, alpha=0.6, label='Unselected')
        if np.any(mask_selected):
            self.ax_xz.scatter(xz_points[mask_selected, 0], xz_points[mask_selected, 1], 
                              c='blue', s=4, alpha=0.8, label='Selected')
        if np.any(mask_current):
            self.ax_xz.scatter(xz_points[mask_current, 0], xz_points[mask_current, 1], 
                              c='red', s=6, alpha=1.0, label='Current')
        
        # Plot YZ projection
        if np.any(mask_unselected):
            self.ax_yz.scatter(yz_points[mask_unselected, 0], yz_points[mask_unselected, 1], 
                              c='gray', s=2, alpha=0.6)
        if np.any(mask_selected):
            self.ax_yz.scatter(yz_points[mask_selected, 0], yz_points[mask_selected, 1], 
                              c='blue', s=4, alpha=0.8)
        if np.any(mask_current):
            self.ax_yz.scatter(yz_points[mask_current, 0], yz_points[mask_current, 1], 
                              c='red', s=6, alpha=1.0)
        
        # Plot 3D view (always use original orientation)
        if np.any(mask_unselected):
            self.ax_3d.scatter(self.vertices[mask_unselected, 0], 
                              self.vertices[mask_unselected, 1], 
                              self.vertices[mask_unselected, 2], 
                              c='gray', s=1, alpha=0.4)
        if np.any(mask_selected):
            self.ax_3d.scatter(self.vertices[mask_selected, 0], 
                              self.vertices[mask_selected, 1], 
                              self.vertices[mask_selected, 2], 
                              c='blue', s=3, alpha=0.8)
        if np.any(mask_current):
            self.ax_3d.scatter(self.vertices[mask_current, 0], 
                              self.vertices[mask_current, 1], 
                              self.vertices[mask_current, 2], 
                              c='red', s=5, alpha=1.0)
        
        # Set tight, dynamic limits for 3D view with 1:1:1 aspect ratio
        x_min, x_max = self.vertices[:,0].min(), self.vertices[:,0].max()
        y_min, y_max = self.vertices[:,1].min(), self.vertices[:,1].max()
        z_min, z_max = self.vertices[:,2].min(), self.vertices[:,2].max()

        # Calculate ranges
        x_range = x_max - x_min
        y_range = y_max - y_min
        z_range = z_max - z_min

        # Find the maximum range to ensure 1:1:1 aspect ratio
        max_range = max(x_range, y_range, z_range)

        # Calculate centers
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        z_center = (z_min + z_max) / 2

        # Add small padding (10% of max range)
        padding = max_range * 0.1
        half_range = (max_range + padding) / 2

        # Set equal limits around centers
        self.ax_3d.set_xlim(x_center - half_range, x_center + half_range)
        self.ax_3d.set_ylim(y_center - half_range, y_center + half_range)
        self.ax_3d.set_zlim(z_center - half_range, z_center + half_range)
        
        # Set labels and titles
        self.ax_xz.set_title('XZ Projection', fontweight='bold')
        self.ax_xz.set_xlabel('X')
        self.ax_xz.set_ylabel('Z')
        
        self.ax_yz.set_title('YZ Projection', fontweight='bold')
        self.ax_yz.set_xlabel('Y')
        self.ax_yz.set_ylabel('Z')
        
        self.ax_3d.set_title('3D View', fontweight='bold')
        self.ax_3d.set_xlabel('X')
        self.ax_3d.set_ylabel('Y')
        self.ax_3d.set_zlabel('Z')
        
        # Set equal aspect ratio for 2D views
        self.ax_xz.set_aspect('equal', adjustable='box')
        self.ax_yz.set_aspect('equal', adjustable='box')
        
        # Add legend to first plot
         # Clear any existing legends first
        if hasattr(self, 'current_legend') and self.current_legend:
            self.current_legend.remove()
        
        # Create legend between XZ and YZ projections
        if all_selected or self.current_selection:
            # Create legend handles manually
            legend_elements = []
            
            if np.any(mask_unselected):
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                                markerfacecolor='gray', markersize=6, 
                                                alpha=0.6, label='Unselected'))
            if np.any(mask_selected):
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                                markerfacecolor='blue', markersize=6, 
                                                alpha=0.8, label='Selected'))
            if np.any(mask_current):
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                                markerfacecolor='red', markersize=6, 
                                                alpha=1.0, label='Current'))
            
            # Position legend between XZ and YZ plots
            legend_x = 0.29  # Between XZ (ends ~0.24) and YZ (starts ~0.39)
            legend_y = 0.70  # Upper portion of the plots
            
            # Create new legend and store reference
            self.current_legend = self.fig.legend(handles=legend_elements, 
                                                 loc='center',
                                                 bbox_to_anchor=(legend_x, legend_y),
                                                 fontsize=9,
                                                 frameon=True,
                                                 fancybox=True,
                                                 shadow=True,
                                                 title='Vertices',
                                                 title_fontsize=10)
        else:
            # No legend needed
            self.current_legend = None
        
        # Recreate lasso selectors (they get destroyed when axes are cleared)
        self.lasso_xz.disconnect_events()
        self.lasso_yz.disconnect_events()
        
        self.lasso_xz = LassoSelector(
            self.ax_xz, self.select_callback_xz, 
            button=1, useblit=True
        )
        self.lasso_yz = LassoSelector(
            self.ax_yz, self.select_callback_yz, 
            button=1, useblit=True
        )
        
        # Set labels and titles (moved to bottom to avoid button overlap)
        

        # Update info text
        info = f"Current selection: {len(self.current_selection)} vertices | "
        info += f"Total selected: {len(self.get_all_selected_indices())} vertices | "
        info += f"Groups: {len(self.selected_groups)}"
        self.info_text.set_text(info)
        
        # Redraw
        self.fig.canvas.draw_idle()
    
    def run(self):
        """Run the vertex selector tool."""
        plt.show()
        return np.array(self.get_all_selected_indices())