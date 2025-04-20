import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D
import copy

class VertexAlignerGUI:
    def __init__(self, source_vertices, target_vertices):
        """
        Initialize the aligner with two sets of vertices.
        
        Parameters:
        source_vertices: numpy array of shape (N, 3)
        target_vertices: numpy array of shape (M, 3)
        """
        # Store the original vertices
        self.source_vertices = source_vertices
        self.target_vertices = target_vertices
        
        # Make a copy of the source vertices to manipulate
        self.working_vertices = np.copy(source_vertices)
        
        # Current transformation parameters
        self.translation = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]  # In radians
        self.scale = 1.0
        
        # Store for undo
        self.last_operation = {
            'translation': self.translation.copy(),
            'rotation': self.rotation.copy(),
            'scale': self.scale,
            'vertices': np.copy(self.working_vertices),
            'coordinate_system': 'global'
        }
        
        # Coordinate system mode
        self.coordinate_system = "global"
        
        # Calculate bounding box for consistent axes limits
        all_verts = np.vstack([self.source_vertices, self.target_vertices])
        self.bbox_min = np.min(all_verts, axis=0)
        self.bbox_max = np.max(all_verts, axis=0)
        self.bbox_center = (self.bbox_min + self.bbox_max) / 2
        self.bbox_size = self.bbox_max - self.bbox_min
        self.max_range = np.max(self.bbox_size) / 2.0
        
        # Get centroid and axes for local coordinate system
        self.update_local_coordinate_system()
        
        # Create figure and setup GUI
        self.setup_figure()
        
    def update_local_coordinate_system(self):
        """Calculate local coordinate system using PCA"""
        # Calculate centroid
        self.centroid = np.mean(self.working_vertices, axis=0)
        
        # Center the vertices
        centered_vertices = self.working_vertices - self.centroid
        
        # Compute the covariance matrix
        cov_matrix = np.cov(centered_vertices, rowvar=False)
        
        # Compute eigenvalues and eigenvectors of the covariance matrix
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # Sort eigenvectors by eigenvalues in descending order
        idx = np.argsort(eigenvalues)[::-1]
        self.principal_axes = eigenvectors[:, idx]
        
        # Make sure we have a right-handed coordinate system
        if np.linalg.det(self.principal_axes) < 0:
            self.principal_axes[:, 2] = -self.principal_axes[:, 2]
    
    def setup_figure(self):
        """Create the figure and its components"""
        # Create figure with a specific size
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.canvas.manager.set_window_title('Vertex Aligner')
        
        # Create a grid with 1 row and 2 columns (80%/20% split)
        gs = gridspec.GridSpec(1, 10)
        
        # 3D view in the left side (80% of width)
        self.ax_3d = self.fig.add_subplot(gs[0, :8], projection='3d')
        
        # Remove ticks and background
        self.ax_3d.set_xticklabels([])
        self.ax_3d.set_yticklabels([])
        self.ax_3d.set_zticklabels([])
        self.ax_3d.set_xticks([])
        self.ax_3d.set_yticks([])
        self.ax_3d.set_zticks([])
        self.ax_3d.set_xlabel('X', labelpad=-15)
        self.ax_3d.set_ylabel('Y', labelpad=-15)
        self.ax_3d.set_zlabel('Z', labelpad=-15)
        
        # Remove background panes
        self.ax_3d.xaxis.pane.fill = False
        self.ax_3d.yaxis.pane.fill = False
        self.ax_3d.zaxis.pane.fill = False
        self.ax_3d.xaxis.pane.set_edgecolor('none')
        self.ax_3d.yaxis.pane.set_edgecolor('none')
        self.ax_3d.zaxis.pane.set_edgecolor('none')
        self.ax_3d.grid(False)
        
        # Set fixed axis limits for consistency
        mid_x, mid_y, mid_z = self.bbox_center
        max_range = self.max_range * 1.1  # Add 10% margin
        
        self.ax_3d.set_xlim(mid_x - max_range, mid_x + max_range)
        self.ax_3d.set_ylim(mid_y - max_range, mid_y + max_range)
        self.ax_3d.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Create a control panel layout
        controls_width = 0.18  # Width of controls area (reduced)
        controls_height = 0.9  # Height of controls area
        controls_x = 0.81      # X position of controls (moved right)
        controls_y = 0.05      # Y position of controls
        
        # Set up controls directly in the figure coordinates
        self.setup_controls(controls_x, controls_y, controls_width, controls_height)
        
        # Plot initial data
        self.plot_data()
    
    def setup_controls(self, x_start, y_start, width, height):
        """Set up control elements directly in figure coordinates"""
        # Calculate spacing
        section_gap = 0.04
        button_height = 0.03
        slider_height = 0.025
        label_height = 0.025
        
        y_pos = y_start + height
        
        # Add SYSTEM section
        y_pos -= label_height
        label_ax = plt.figtext(x_start, y_pos, "SYSTEM", fontweight='bold', fontsize=10)
        
        # Global/Local buttons
        y_pos -= button_height * 1.1
        button_width = width / 2.5
        
        self.global_button_ax = plt.axes([x_start, y_pos, button_width, button_height])
        self.global_button = Button(self.global_button_ax, 'Global')
        self.global_button.on_clicked(self.set_global_coords)
        
        self.local_button_ax = plt.axes([x_start + button_width * 1.2, y_pos, button_width, button_height])
        self.local_button = Button(self.local_button_ax, 'Local')
        self.local_button.on_clicked(self.set_local_coords)
        
        # Highlight active button
        if self.coordinate_system == "global":
            self.global_button_ax.set_facecolor('#6495ED')
            self.global_button.label.set_weight('bold')
        else:
            self.local_button_ax.set_facecolor('#6495ED')
            self.local_button.label.set_weight('bold')
        
        # VIEW section
        y_pos -= section_gap
        y_pos -= label_height
        label_ax = plt.figtext(x_start, y_pos, "VIEW", fontweight='bold', fontsize=10)
        
        # View buttons in a grid
        grid_width = button_width * 0.5  # Smaller buttons
        grid_height = button_height * 0.7  # Smaller buttons
        grid_gap = 0.008
        
        y_pos -= grid_height * 1.2
        
        # Front view (+X)
        self.front_btn_ax = plt.axes([x_start, y_pos, grid_width, grid_height])
        self.front_btn = Button(self.front_btn_ax, '+X')
        self.front_btn.on_clicked(lambda event: self.set_view('+X'))
        self.front_btn_ax.set_facecolor('#ffcccc')  # Light red
        
        # Back view (-X)
        self.back_btn_ax = plt.axes([x_start + grid_width + grid_gap, y_pos, grid_width, grid_height])
        self.back_btn = Button(self.back_btn_ax, '-X')
        self.back_btn.on_clicked(lambda event: self.set_view('-X'))
        self.back_btn_ax.set_facecolor('#ffcccc')  # Light red
        
        # Right view (+Y)
        self.right_btn_ax = plt.axes([x_start + 2 * (grid_width + grid_gap), y_pos, grid_width, grid_height])
        self.right_btn = Button(self.right_btn_ax, '+Y')
        self.right_btn.on_clicked(lambda event: self.set_view('+Y'))
        self.right_btn_ax.set_facecolor('#ccffcc')  # Light green
        
        y_pos -= grid_height + grid_gap
        
        # Left view (-Y)
        self.left_btn_ax = plt.axes([x_start, y_pos, grid_width, grid_height])
        self.left_btn = Button(self.left_btn_ax, '-Y')
        self.left_btn.on_clicked(lambda event: self.set_view('-Y'))
        self.left_btn_ax.set_facecolor('#ccffcc')  # Light green
        
        # Top view (+Z)
        self.top_btn_ax = plt.axes([x_start + grid_width + grid_gap, y_pos, grid_width, grid_height])
        self.top_btn = Button(self.top_btn_ax, '+Z')
        self.top_btn.on_clicked(lambda event: self.set_view('+Z'))
        self.top_btn_ax.set_facecolor('#ccccff')  # Light blue
        
        # Bottom view (-Z)
        self.bottom_btn_ax = plt.axes([x_start + 2 * (grid_width + grid_gap), y_pos, grid_width, grid_height])
        self.bottom_btn = Button(self.bottom_btn_ax, '-Z')
        self.bottom_btn.on_clicked(lambda event: self.set_view('-Z'))
        self.bottom_btn_ax.set_facecolor('#ccccff')  # Light blue
        
        # TRANSLATION section
        y_pos -= section_gap
        y_pos -= label_height
        label_ax = plt.figtext(x_start, y_pos, "TRANSLATION", fontweight='bold', fontsize=10)
        
        # X translation - reduced range to 1/5th
        y_pos -= slider_height * 1.3
        self.tx_slider_ax = plt.axes([x_start, y_pos, width, slider_height])
        self.tx_slider = Slider(self.tx_slider_ax, 'X', -0.2, 0.2, valinit=0.0)  # Range reduced to 1/5th
        self.tx_slider.on_changed(self.update_tx)
        self.tx_slider_ax.set_facecolor('#FFEEEE')
        
        # Y translation - reduced range to 1/5th
        y_pos -= slider_height * 1.3
        self.ty_slider_ax = plt.axes([x_start, y_pos, width, slider_height])
        self.ty_slider = Slider(self.ty_slider_ax, 'Y', -0.2, 0.2, valinit=0.0)  # Range reduced to 1/5th
        self.ty_slider.on_changed(self.update_ty)
        self.ty_slider_ax.set_facecolor('#EEFFEE')
        
        # Z translation - reduced range to 1/5th
        y_pos -= slider_height * 1.3
        self.tz_slider_ax = plt.axes([x_start, y_pos, width, slider_height])
        self.tz_slider = Slider(self.tz_slider_ax, 'Z', -0.2, 0.2, valinit=0.0)  # Range reduced to 1/5th
        self.tz_slider.on_changed(self.update_tz)
        self.tz_slider_ax.set_facecolor('#EEEEFF')
        
        # ROTATION section
        y_pos -= section_gap
        y_pos -= label_height
        label_ax = plt.figtext(x_start, y_pos, "ROTATION (°)", fontweight='bold', fontsize=10)
        
        # X rotation - reduced range to 1/5th
        y_pos -= slider_height * 1.3
        self.rx_slider_ax = plt.axes([x_start, y_pos, width, slider_height])
        self.rx_slider = Slider(self.rx_slider_ax, 'X', -36.0, 36.0, valinit=0.0)  # Range reduced to 1/5th
        self.rx_slider.on_changed(self.update_rx)
        self.rx_slider_ax.set_facecolor('#FFEEEE')
        
        # Y rotation - reduced range to 1/5th
        y_pos -= slider_height * 1.3
        self.ry_slider_ax = plt.axes([x_start, y_pos, width, slider_height])
        self.ry_slider = Slider(self.ry_slider_ax, 'Y', -36.0, 36.0, valinit=0.0)  # Range reduced to 1/5th
        self.ry_slider.on_changed(self.update_ry)
        self.ry_slider_ax.set_facecolor('#EEFFEE')
        
        # Z rotation - reduced range to 1/5th
        y_pos -= slider_height * 1.3
        self.rz_slider_ax = plt.axes([x_start, y_pos, width, slider_height])
        self.rz_slider = Slider(self.rz_slider_ax, 'Z', -36.0, 36.0, valinit=0.0)  # Range reduced to 1/5th
        self.rz_slider.on_changed(self.update_rz)
        self.rz_slider_ax.set_facecolor('#EEEEFF')
        
        # SCALE section
        y_pos -= section_gap
        y_pos -= label_height
        label_ax = plt.figtext(x_start, y_pos, "SCALE", fontweight='bold', fontsize=10)
        
        # Scale slider - reduced range to 1/5th
        y_pos -= slider_height * 1.3
        self.scale_slider_ax = plt.axes([x_start, y_pos, width, slider_height])
        self.scale_slider = Slider(self.scale_slider_ax, 'Uniform', 0.9, 1.1, valinit=1.0)  # Range reduced to 1/5th
        self.scale_slider.on_changed(self.update_scale)
        
        # ACTIONS section
        y_pos -= section_gap
        y_pos -= label_height
        label_ax = plt.figtext(x_start, y_pos, "ACTIONS", fontweight='bold', fontsize=10)
        
        # Reset button
        y_pos -= button_height * 1.2
        self.reset_button_ax = plt.axes([x_start, y_pos, width, button_height])
        self.reset_button = Button(self.reset_button_ax, 'Reset')
        self.reset_button.on_clicked(self.reset_transformation)
        
        # Done button
        y_pos -= button_height * 1.2
        self.done_button_ax = plt.axes([x_start, y_pos, width, button_height])
        self.done_button = Button(self.done_button_ax, 'Done')
        self.done_button.on_clicked(self.done)
        
        # Legend at the bottom
        y_pos -= section_gap
        plt.figtext(x_start, y_pos, "SMPL: Red | Input: Blue\nX axis: Red | Y axis: Green | Z axis: Blue", 
                   fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.7))
        
        # Status text
        self.status_text = plt.figtext(0.5, 0.01, 'Ready', fontsize=10, ha='center', va='bottom') 
    
    def set_view(self, direction):
        """Set the 3D view to a specific direction"""
        # Reset the view angles
        if direction == '+X':  # Front view
            self.ax_3d.view_init(elev=0, azim=-90)
            self.update_status("View: Front (+X)")
        elif direction == '-X':  # Back view
            self.ax_3d.view_init(elev=0, azim=90)
            self.update_status("View: Back (-X)")
        elif direction == '+Y':  # Right view
            self.ax_3d.view_init(elev=0, azim=0)
            self.update_status("View: Right (+Y)")
        elif direction == '-Y':  # Left view
            self.ax_3d.view_init(elev=0, azim=180)
            self.update_status("View: Left (-Y)")
        elif direction == '+Z':  # Top view
            self.ax_3d.view_init(elev=90, azim=0)
            self.update_status("View: Top (+Z)")
        elif direction == '-Z':  # Bottom view
            self.ax_3d.view_init(elev=-90, azim=0)
            self.update_status("View: Bottom (-Z)")
        
        self.fig.canvas.draw()
    
    def plot_data(self):
        """Plot the data in the 3D view"""
        self.ax_3d.clear()
        
        # Set labels with minimal style
        self.ax_3d.set_xlabel('X', labelpad=-15)
        self.ax_3d.set_ylabel('Y', labelpad=-15)
        self.ax_3d.set_zlabel('Z', labelpad=-15)
        
        # Remove ticks and background
        self.ax_3d.set_xticklabels([])
        self.ax_3d.set_yticklabels([])
        self.ax_3d.set_zticklabels([])
        self.ax_3d.set_xticks([])
        self.ax_3d.set_yticks([])
        self.ax_3d.set_zticks([])
        
        # Remove background panes
        self.ax_3d.xaxis.pane.fill = False
        self.ax_3d.yaxis.pane.fill = False
        self.ax_3d.zaxis.pane.fill = False
        self.ax_3d.xaxis.pane.set_edgecolor('none')
        self.ax_3d.yaxis.pane.set_edgecolor('none')
        self.ax_3d.zaxis.pane.set_edgecolor('none')
        self.ax_3d.grid(False)
        
        # Plot target vertices in red (SMPL)
        self.ax_3d.scatter(
            self.target_vertices[:, 0], 
            self.target_vertices[:, 1], 
            self.target_vertices[:, 2], 
            c='red', s=1, alpha=0.5, label='SMPL'
        )
        
        # Plot working vertices in blue (Input)
        self.ax_3d.scatter(
            self.working_vertices[:, 0], 
            self.working_vertices[:, 1], 
            self.working_vertices[:, 2], 
            c='blue', s=1, alpha=0.5, label='Input'
        )
        
        # Draw coordinate axes
        # Global axes at origin
        origin = np.zeros(3)
        scale = self.max_range * 0.2  # Scale for the coordinate axes
        
        # Global coordinate system (always shown as thin arrows)
        self.ax_3d.quiver(origin[0], origin[1], origin[2], scale, 0, 0, color='r', alpha=0.3, lw=1)
        self.ax_3d.quiver(origin[0], origin[1], origin[2], 0, scale, 0, color='g', alpha=0.3, lw=1)
        self.ax_3d.quiver(origin[0], origin[1], origin[2], 0, 0, scale, color='b', alpha=0.3, lw=1)
        self.ax_3d.text(scale*1.1, 0, 0, "X", color='r', alpha=0.3)
        self.ax_3d.text(0, scale*1.1, 0, "Y", color='g', alpha=0.3)
        self.ax_3d.text(0, 0, scale*1.1, "Z", color='b', alpha=0.3)
        
        # Draw local coordinate system centered at the centroid
        # Always recalculate the centroid based on current working vertices
        self.centroid = np.mean(self.working_vertices, axis=0)
        
        # Draw thick arrows for the local coordinate system
        if self.coordinate_system == "local":
            # Make local coordinate system more prominent
            alpha = 0.9
            lw = 2
        else:
            # Make it less prominent when not active
            alpha = 0.4
            lw = 1
        
        # Draw the local coordinate system
        self.ax_3d.quiver(
            self.centroid[0], self.centroid[1], self.centroid[2],
            self.principal_axes[0, 0] * scale, self.principal_axes[1, 0] * scale, self.principal_axes[2, 0] * scale,
            color='r', alpha=alpha, lw=lw
        )
        self.ax_3d.quiver(
            self.centroid[0], self.centroid[1], self.centroid[2],
            self.principal_axes[0, 1] * scale, self.principal_axes[1, 1] * scale, self.principal_axes[2, 1] * scale,
            color='g', alpha=alpha, lw=lw
        )
        self.ax_3d.quiver(
            self.centroid[0], self.centroid[1], self.centroid[2],
            self.principal_axes[0, 2] * scale, self.principal_axes[1, 2] * scale, self.principal_axes[2, 2] * scale,
            color='b', alpha=alpha, lw=lw
        )
        
        # Add text labels for local axes
        x_end = self.centroid + self.principal_axes[:, 0] * scale * 1.1
        y_end = self.centroid + self.principal_axes[:, 1] * scale * 1.1
        z_end = self.centroid + self.principal_axes[:, 2] * scale * 1.1
        
        self.ax_3d.text(x_end[0], x_end[1], x_end[2], "X", color='r', alpha=alpha)
        self.ax_3d.text(y_end[0], y_end[1], y_end[2], "Y", color='g', alpha=alpha)
        self.ax_3d.text(z_end[0], z_end[1], z_end[2], "Z", color='b', alpha=alpha)
        
        # Add a small sphere at the centroid
        u = np.linspace(0, 2 * np.pi, 10)
        v = np.linspace(0, np.pi, 10)
        rad = self.max_range * 0.02
        sx = self.centroid[0] + rad * np.outer(np.cos(u), np.sin(v))
        sy = self.centroid[1] + rad * np.outer(np.sin(u), np.sin(v))
        sz = self.centroid[2] + rad * np.outer(np.ones(np.size(u)), np.cos(v))
        self.ax_3d.plot_surface(sx, sy, sz, color='yellow', alpha=alpha)
        
        # Set fixed axis limits for consistent view
        mid_x, mid_y, mid_z = self.bbox_center
        max_range = self.max_range * 1.1  # Add 10% margin
        
        self.ax_3d.set_xlim(mid_x - max_range, mid_x + max_range)
        self.ax_3d.set_ylim(mid_y - max_range, mid_y + max_range)
        self.ax_3d.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Add legend with small markers in top right corner
        self.ax_3d.legend(loc='upper right', markerscale=4, fontsize=8, framealpha=0.5)
        
        # Refresh canvas
        self.fig.canvas.draw_idle()
    
    def set_global_coords(self, event):
        """Switch to global coordinate system without resetting transformations"""
        # Skip if already in global mode
        if self.coordinate_system == "global":
            return
        
        self.save_last_state()
        
        # Switch to global coordinate system but KEEP current vertex positions
        self.coordinate_system = "global"
        
        # Reset the transformation parameters but NOT the vertices
        # This maintains the current shape but allows new transformations in global space
        self.translation = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]
        self.scale = 1.0
        
        # Reset sliders for new transformations
        self.tx_slider.set_val(0.0)
        self.ty_slider.set_val(0.0)
        self.tz_slider.set_val(0.0)
        self.rx_slider.set_val(0.0)
        self.ry_slider.set_val(0.0)
        self.rz_slider.set_val(0.0)
        self.scale_slider.set_val(1.0)
        
        # Update button colors - make the difference more pronounced
        self.global_button_ax.set_facecolor('#6495ED')  # Cornflower blue (more visible)
        self.local_button_ax.set_facecolor('#F0F0F0')   # Light gray (default)
        
        # Make the text bold for active button, normal for inactive
        self.global_button.label.set_weight('bold')
        self.local_button.label.set_weight('normal')
        
        # Update status
        self.update_status("Switched to global coordinates")
        
        # Update the plot WITHOUT changing the vertex positions
        self.plot_data()
    
    def set_local_coords(self, event):
        """Switch to local coordinate system without resetting transformations"""
        # Skip if already in local mode
        if self.coordinate_system == "local":
            return
        
        self.save_last_state()
        
        # Switch to local coordinate system but KEEP current vertex positions
        self.coordinate_system = "local"
        
        # Reset the transformation parameters but NOT the vertices
        # This maintains the current shape but allows new transformations in local space
        self.translation = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]
        self.scale = 1.0
        
        # Reset sliders for new transformations
        self.tx_slider.set_val(0.0)
        self.ty_slider.set_val(0.0)
        self.tz_slider.set_val(0.0)
        self.rx_slider.set_val(0.0)
        self.ry_slider.set_val(0.0)
        self.rz_slider.set_val(0.0)
        self.scale_slider.set_val(1.0)
        
        # Update local coordinate axes for the current mesh
        self.update_local_coordinate_system()
        
        # Update button colors - make the difference more pronounced
        self.global_button_ax.set_facecolor('#F0F0F0')  # Light gray (default)
        self.local_button_ax.set_facecolor('#6495ED')   # Cornflower blue (more visible)
        
        # Make the text bold for active button, normal for inactive
        self.global_button.label.set_weight('normal')
        self.local_button.label.set_weight('bold')
        
        # Update status
        self.update_status("Switched to local coordinates")
        
        # Update the plot WITHOUT changing the vertex positions
        self.plot_data()
    
    def update_status(self, message):
        """Update the status text"""
        self.status_text.set_text(message)
        self.fig.canvas.draw_idle()
    
    def save_last_state(self):
        """Save the current state for undo"""
        self.last_operation = {
            'translation': self.translation.copy(),
            'rotation': self.rotation.copy(),
            'scale': self.scale,
            'vertices': np.copy(self.working_vertices),
            'coordinate_system': self.coordinate_system
        }
    
    def update_tx(self, value):
        """Update X translation"""
        self.save_last_state()
        self.translation[0] = value
        self.update_transformation()
    
    def update_ty(self, value):
        """Update Y translation"""
        self.save_last_state()
        self.translation[1] = value
        self.update_transformation()
    
    def update_tz(self, value):
        """Update Z translation"""
        self.save_last_state()
        self.translation[2] = value
        self.update_transformation()
    
    def update_rx(self, value):
        """Update X rotation (in degrees)"""
        self.save_last_state()
        self.rotation[0] = np.radians(value)
        self.update_transformation()
    
    def update_ry(self, value):
        """Update Y rotation (in degrees)"""
        self.save_last_state()
        self.rotation[1] = np.radians(value)
        self.update_transformation()
    
    def update_rz(self, value):
        """Update Z rotation (in degrees)"""
        self.save_last_state()
        self.rotation[2] = np.radians(value)
        self.update_transformation()
    
    def update_scale(self, value):
        """Update scale"""
        self.save_last_state()
        self.scale = value
        self.update_transformation()
    
    def get_rotation_matrix(self):
        """Create a rotation matrix from the current Euler angles"""
        """Create a rotation matrix from the current Euler angles"""
        # Create rotation matrices for X, Y, and Z axes
        rx = np.array([
            [1, 0, 0],
            [0, np.cos(self.rotation[0]), -np.sin(self.rotation[0])],
            [0, np.sin(self.rotation[0]), np.cos(self.rotation[0])]
        ])
        
        ry = np.array([
            [np.cos(self.rotation[1]), 0, np.sin(self.rotation[1])],
            [0, 1, 0],
            [-np.sin(self.rotation[1]), 0, np.cos(self.rotation[1])]
        ])
        
        rz = np.array([
            [np.cos(self.rotation[2]), -np.sin(self.rotation[2]), 0],
            [np.sin(self.rotation[2]), np.cos(self.rotation[2]), 0],
            [0, 0, 1]
        ])
        
        # Combine the rotations (order: XYZ)
        return rz @ ry @ rx
    
    def update_transformation(self):
        """Apply the current transformation parameters to the working vertices"""
        # Store current vertices as the starting point for new transformations
        current_vertices = np.copy(self.working_vertices)
        
        # Calculate centroid for transformations
        self.centroid = np.mean(current_vertices, axis=0)
        
        # Apply scale (always around centroid)
        transformed_vertices = (current_vertices - self.centroid) * self.scale + self.centroid
        
        # Create rotation matrix
        R = self.get_rotation_matrix()
        
        # Apply transformation based on coordinate system
        if self.coordinate_system == "global":
            # Global: Rotate around global origin, then translate in global coordinates
            transformed_vertices = transformed_vertices @ R.T + np.array(self.translation)
        else:
            # Local: Use principal component axes
            
            # Recalculate principal axes for the current vertices
            # Center the vertices
            centered_vertices = current_vertices - self.centroid
            
            # Compute the covariance matrix
            cov_matrix = np.cov(centered_vertices, rowvar=False)
            
            # Compute eigenvalues and eigenvectors of the covariance matrix
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            
            # Sort eigenvectors by eigenvalues in descending order
            idx = np.argsort(eigenvalues)[::-1]
            self.principal_axes = eigenvectors[:, idx]
            
            # Make sure we have a right-handed coordinate system
            if np.linalg.det(self.principal_axes) < 0:
                self.principal_axes[:, 2] = -self.principal_axes[:, 2]
            
            # Rotate around the centroid using the local coordinate system
            centered_vertices = transformed_vertices - self.centroid
            
            # Transform vertices to local coordinate system
            local_vertices = centered_vertices @ self.principal_axes
            
            # Apply rotation in local coordinates
            local_vertices = local_vertices @ R.T
            
            # Transform back to global coordinates
            rotated_vertices = local_vertices @ self.principal_axes.T
            
            # Apply translation in local coordinate system (transform direction vectors)
            local_translation = np.array(self.translation) @ self.principal_axes
            
            # Apply the rotated vertices and translation back to global space
            transformed_vertices = rotated_vertices + self.centroid + local_translation
        
        # Update the working vertices with the result
        self.working_vertices = transformed_vertices
        
        # Update local coordinate system for next operation
        self.update_local_coordinate_system()
        
        # Update visualization
        self.plot_data()
        
        # Update status
        self.update_status(f"Applied {self.coordinate_system} transformation")
    
    def undo_transformation(self, event):
        """Undo the last transformation"""
        if 'vertices' in self.last_operation:
            # Restore previous transformation parameters
            self.translation = self.last_operation['translation'].copy()
            self.rotation = self.last_operation['rotation'].copy()
            self.scale = self.last_operation['scale']
            self.working_vertices = np.copy(self.last_operation['vertices'])
            
            # Restore coordinate system if stored
            if 'coordinate_system' in self.last_operation:
                self.coordinate_system = self.last_operation['coordinate_system']
                
                # Update button colors
                if self.coordinate_system == "global":
                    self.global_button_ax.set_facecolor('#6495ED')
                    self.local_button_ax.set_facecolor('#F0F0F0')
                    self.global_button.label.set_weight('bold')
                    self.local_button.label.set_weight('normal')
                else:
                    self.global_button_ax.set_facecolor('#F0F0F0')
                    self.local_button_ax.set_facecolor('#6495ED')
                    self.global_button.label.set_weight('normal')
                    self.local_button.label.set_weight('bold')
            
            # Update sliders without triggering callbacks
            self.tx_slider.set_val(self.translation[0])
            self.ty_slider.set_val(self.translation[1])
            self.tz_slider.set_val(self.translation[2])
            self.rx_slider.set_val(np.degrees(self.rotation[0]))
            self.ry_slider.set_val(np.degrees(self.rotation[1]))
            self.rz_slider.set_val(np.degrees(self.rotation[2]))
            self.scale_slider.set_val(self.scale)
            
            # Update local coordinate system if needed
            if self.coordinate_system == "local":
                self.update_local_coordinate_system()
            
            # Update visualization
            self.plot_data()
            
            # Update status
            self.update_status("Undo successful")
        else:
            self.update_status("Nothing to undo")
    
    def reset_transformation(self, event):
        """Reset all transformation parameters"""
        self.save_last_state()
        
        # Reset parameters
        self.translation = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]
        self.scale = 1.0
        
        # Reset vertices to initial state
        self.working_vertices = np.copy(self.source_vertices)
        
        # Update coordinate system if needed
        self.coordinate_system = "global"
        
        # Update button colors
        self.global_button_ax.set_facecolor('#6495ED')
        self.local_button_ax.set_facecolor('#F0F0F0')
        self.global_button.label.set_weight('bold')
        self.local_button.label.set_weight('normal')
        
        # Reset sliders
        self.tx_slider.set_val(0.0)
        self.ty_slider.set_val(0.0)
        self.tz_slider.set_val(0.0)
        self.rx_slider.set_val(0.0)
        self.ry_slider.set_val(0.0)
        self.rz_slider.set_val(0.0)
        self.scale_slider.set_val(1.0)
        
        # Update local coordinate system
        self.update_local_coordinate_system()
        
        # Update visualization
        self.plot_data()
        
        # Update status
        self.update_status("Reset to original state")
    
    def done(self, event):
        """Finish the alignment and close the window"""
        plt.close(self.fig)
    
    def run(self):
        """Run the GUI and return the results"""
        plt.show()
        
        # Return the final transformed vertices and parameters
        transformation = {
            'translation': self.translation,
            'rotation': self.rotation,
            'scale': self.scale,
            'coordinate_system': self.coordinate_system
        }
        return self.working_vertices, transformation

# Example usage:
# aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices)
# aligned_input_vertices, transformation_UI = aligner.run()