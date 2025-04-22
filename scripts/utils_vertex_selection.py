import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d import proj3d
import json
import copy

class PointCloudCorrespondenceSelector:
    def __init__(self, cloud1_vertices, cloud2_vertices, figsize=(16, 10)):
        """
        Interactive tool for selecting corresponding vertices between two point clouds.
        
        Args:
            cloud1_vertices: Point cloud 1 vertices as numpy array (N x 3)
            cloud2_vertices: Point cloud 2 vertices as numpy array (M x 3)
            figsize: Figure size as tuple (width, height)
        """
        # Store the point cloud data
        self.cloud1_vertices = cloud1_vertices
        self.cloud2_vertices = cloud2_vertices
        self.figsize = figsize
        
        # Store original positions for reset
        self.original_cloud1 = copy.deepcopy(cloud1_vertices)
        self.original_cloud2 = copy.deepcopy(cloud2_vertices)
        
        # Transformation parameters for each cloud
        self.cloud1_translation = [0.0, 0.0, 0.0]
        self.cloud1_rotation = [0.0, 0.0, 0.0]  # In radians
        
        self.cloud2_translation = [0.0, 0.0, 0.0]
        self.cloud2_rotation = [0.0, 0.0, 0.0]  # In radians
        
        # Selected vertices (indices)
        self.selected_points = []  # Will store pairs of [cloud1_indices, cloud2_indices]
        
        # Current selection state
        self.selection_mode = False
        self.active_cloud = None  # 1 or 2
        self.cloud1_selection = []  # Selected indices in cloud 1
        self.cloud2_selection = []  # Selected indices in cloud 2
        
        # Colors for visualization
        self.cloud1_color = 'blue'
        self.cloud2_color = 'red'
        self.selected_point_color = 'yellow'
        
        # Box selection variables
        self.box_selecting = False
        self.box_start = None
        self.box_current = None
        self.box_cloud = None
        
        # Create figure and setup GUI
        self.setup_figure()
        
    def setup_figure(self):
        """Create the figure and its components"""
        self.fig = plt.figure(figsize=self.figsize)
        
        # Create a grid with 2 rows: plots on top, controls below
        gs = gridspec.GridSpec(2, 2, height_ratios=[4, 1])
        
        # Top row: Two 3D views (one for each cloud)
        self.ax_cloud1 = self.fig.add_subplot(gs[0, 0], projection='3d')
        self.ax_cloud1.set_title('Point Cloud 1')
        
        self.ax_cloud2 = self.fig.add_subplot(gs[0, 1], projection='3d')
        self.ax_cloud2.set_title('Point Cloud 2')
        
        # Bottom row: Controls
        self.controls_ax = self.fig.add_subplot(gs[1, :])
        self.controls_ax.axis('off')
        
        # Create buttons
        self.setup_controls()
        
        # Set up the interactive elements
        self.plot_data()
        self.setup_interactions()
        
        # Overall figure title
        self.fig.suptitle('Point Cloud Correspondence Selector', fontsize=14)
        
        # Adjust figure spacing
        self.fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.95])
        
    def setup_controls(self):
        """Set up control buttons and sliders"""
        # Create buttons with smaller size
        button_width = 0.05
        button_height = 0.05
        button_y = 0.3  # Lower position to avoid interfering with plots
        button_gap = 0.01
        button_start_x = 0.05
        
        # Cloud 1 Controls
        self.fig.text(button_start_x, button_y + 0.2, "Cloud 1 Controls:", fontsize=10)
        
        # Cloud 1 translation buttons
        self.cloud1_x_plus_btn_ax = plt.axes([button_start_x, button_y, button_width, button_height])
        self.cloud1_x_plus_btn = Button(self.cloud1_x_plus_btn_ax, 'X+')
        self.cloud1_x_plus_btn.on_clicked(lambda e: self.translate_cloud(1, 'x', 0.1))
        
        self.cloud1_x_minus_btn_ax = plt.axes([button_start_x + button_width + button_gap, button_y, button_width, button_height])
        self.cloud1_x_minus_btn = Button(self.cloud1_x_minus_btn_ax, 'X-')
        self.cloud1_x_minus_btn.on_clicked(lambda e: self.translate_cloud(1, 'x', -0.1))
        
        self.cloud1_y_plus_btn_ax = plt.axes([button_start_x + 2*(button_width + button_gap), button_y, button_width, button_height])
        self.cloud1_y_plus_btn = Button(self.cloud1_y_plus_btn_ax, 'Y+')
        self.cloud1_y_plus_btn.on_clicked(lambda e: self.translate_cloud(1, 'y', 0.1))
        
        self.cloud1_y_minus_btn_ax = plt.axes([button_start_x + 3*(button_width + button_gap), button_y, button_width, button_height])
        self.cloud1_y_minus_btn = Button(self.cloud1_y_minus_btn_ax, 'Y-')
        self.cloud1_y_minus_btn.on_clicked(lambda e: self.translate_cloud(1, 'y', -0.1))
        
        self.cloud1_z_plus_btn_ax = plt.axes([button_start_x + 4*(button_width + button_gap), button_y, button_width, button_height])
        self.cloud1_z_plus_btn = Button(self.cloud1_z_plus_btn_ax, 'Z+')
        self.cloud1_z_plus_btn.on_clicked(lambda e: self.translate_cloud(1, 'z', 0.1))
        
        self.cloud1_z_minus_btn_ax = plt.axes([button_start_x + 5*(button_width + button_gap), button_y, button_width, button_height])
        self.cloud1_z_minus_btn = Button(self.cloud1_z_minus_btn_ax, 'Z-')
        self.cloud1_z_minus_btn.on_clicked(lambda e: self.translate_cloud(1, 'z', -0.1))
        
        # Cloud 1 rotation buttons
        self.cloud1_rx_plus_btn_ax = plt.axes([button_start_x, button_y - button_height - button_gap, button_width, button_height])
        self.cloud1_rx_plus_btn = Button(self.cloud1_rx_plus_btn_ax, 'RX+')
        self.cloud1_rx_plus_btn.on_clicked(lambda e: self.rotate_cloud(1, 'x', 10))
        
        self.cloud1_rx_minus_btn_ax = plt.axes([button_start_x + button_width + button_gap, button_y - button_height - button_gap, button_width, button_height])
        self.cloud1_rx_minus_btn = Button(self.cloud1_rx_minus_btn_ax, 'RX-')
        self.cloud1_rx_minus_btn.on_clicked(lambda e: self.rotate_cloud(1, 'x', -10))
        
        self.cloud1_ry_plus_btn_ax = plt.axes([button_start_x + 2*(button_width + button_gap), button_y - button_height - button_gap, button_width, button_height])
        self.cloud1_ry_plus_btn = Button(self.cloud1_ry_plus_btn_ax, 'RY+')
        self.cloud1_ry_plus_btn.on_clicked(lambda e: self.rotate_cloud(1, 'y', 10))
        
        self.cloud1_ry_minus_btn_ax = plt.axes([button_start_x + 3*(button_width + button_gap), button_y - button_height - button_gap, button_width, button_height])
        self.cloud1_ry_minus_btn = Button(self.cloud1_ry_minus_btn_ax, 'RY-')
        self.cloud1_ry_minus_btn.on_clicked(lambda e: self.rotate_cloud(1, 'y', -10))
        
        self.cloud1_rz_plus_btn_ax = plt.axes([button_start_x + 4*(button_width + button_gap), button_y - button_height - button_gap, button_width, button_height])
        self.cloud1_rz_plus_btn = Button(self.cloud1_rz_plus_btn_ax, 'RZ+')
        self.cloud1_rz_plus_btn.on_clicked(lambda e: self.rotate_cloud(1, 'z', 10))
        
        self.cloud1_rz_minus_btn_ax = plt.axes([button_start_x + 5*(button_width + button_gap), button_y - button_height - button_gap, button_width, button_height])
        self.cloud1_rz_minus_btn = Button(self.cloud1_rz_minus_btn_ax, 'RZ-')
        self.cloud1_rz_minus_btn.on_clicked(lambda e: self.rotate_cloud(1, 'z', -10))
        
        # Cloud 2 Controls
        button_start_x = 0.5
        self.fig.text(button_start_x, button_y + 0.2, "Cloud 2 Controls:", fontsize=10)
        
        # Cloud 2 translation buttons
        self.cloud2_x_plus_btn_ax = plt.axes([button_start_x, button_y, button_width, button_height])
        self.cloud2_x_plus_btn = Button(self.cloud2_x_plus_btn_ax, 'X+')
        self.cloud2_x_plus_btn.on_clicked(lambda e: self.translate_cloud(2, 'x', 0.1))
        
        self.cloud2_x_minus_btn_ax = plt.axes([button_start_x + button_width + button_gap, button_y, button_width, button_height])
        self.cloud2_x_minus_btn = Button(self.cloud2_x_minus_btn_ax, 'X-')
        self.cloud2_x_minus_btn.on_clicked(lambda e: self.translate_cloud(2, 'x', -0.1))
        
        self.cloud2_y_plus_btn_ax = plt.axes([button_start_x + 2*(button_width + button_gap), button_y, button_width, button_height])
        self.cloud2_y_plus_btn = Button(self.cloud2_y_plus_btn_ax, 'Y+')
        self.cloud2_y_plus_btn.on_clicked(lambda e: self.translate_cloud(2, 'y', 0.1))
        
        self.cloud2_y_minus_btn_ax = plt.axes([button_start_x + 3*(button_width + button_gap), button_y, button_width, button_height])
        self.cloud2_y_minus_btn = Button(self.cloud2_y_minus_btn_ax, 'Y-')
        self.cloud2_y_minus_btn.on_clicked(lambda e: self.translate_cloud(2, 'y', -0.1))
        
        self.cloud2_z_plus_btn_ax = plt.axes([button_start_x + 4*(button_width + button_gap), button_y, button_width, button_height])
        self.cloud2_z_plus_btn = Button(self.cloud2_z_plus_btn_ax, 'Z+')
        self.cloud2_z_plus_btn.on_clicked(lambda e: self.translate_cloud(2, 'z', 0.1))
        
        self.cloud2_z_minus_btn_ax = plt.axes([button_start_x + 5*(button_width + button_gap), button_y, button_width, button_height])
        self.cloud2_z_minus_btn = Button(self.cloud2_z_minus_btn_ax, 'Z-')
        self.cloud2_z_minus_btn.on_clicked(lambda e: self.translate_cloud(2, 'z', -0.1))
        
        # Cloud 2 rotation buttons
        self.cloud2_rx_plus_btn_ax = plt.axes([button_start_x, button_y - button_height - button_gap, button_width, button_height])
        self.cloud2_rx_plus_btn = Button(self.cloud2_rx_plus_btn_ax, 'RX+')
        self.cloud2_rx_plus_btn.on_clicked(lambda e: self.rotate_cloud(2, 'x', 10))
        
        self.cloud2_rx_minus_btn_ax = plt.axes([button_start_x + button_width + button_gap, button_y - button_height - button_gap, button_width, button_height])
        self.cloud2_rx_minus_btn = Button(self.cloud2_rx_minus_btn_ax, 'RX-')
        self.cloud2_rx_minus_btn.on_clicked(lambda e: self.rotate_cloud(2, 'x', -10))
        
        self.cloud2_ry_plus_btn_ax = plt.axes([button_start_x + 2*(button_width + button_gap), button_y - button_height - button_gap, button_width, button_height])
        self.cloud2_ry_plus_btn = Button(self.cloud2_ry_plus_btn_ax, 'RY+')
        self.cloud2_ry_plus_btn.on_clicked(lambda e: self.rotate_cloud(2, 'y', 10))
        
        self.cloud2_ry_minus_btn_ax = plt.axes([button_start_x + 3*(button_width + button_gap), button_y - button_height - button_gap, button_width, button_height])
        self.cloud2_ry_minus_btn = Button(self.cloud2_ry_minus_btn_ax, 'RY-')
        self.cloud2_ry_minus_btn.on_clicked(lambda e: self.rotate_cloud(2, 'y', -10))
        
        self.cloud2_rz_plus_btn_ax = plt.axes([button_start_x + 4*(button_width + button_gap), button_y - button_height - button_gap, button_width, button_height])
        self.cloud2_rz_plus_btn = Button(self.cloud2_rz_plus_btn_ax, 'RZ+')
        self.cloud2_rz_plus_btn.on_clicked(lambda e: self.rotate_cloud(2, 'z', 10))
        
        self.cloud2_rz_minus_btn_ax = plt.axes([button_start_x + 5*(button_width + button_gap), button_y - button_height - button_gap, button_width, button_height])
        self.cloud2_rz_minus_btn = Button(self.cloud2_rz_minus_btn_ax, 'RZ-')
        self.cloud2_rz_minus_btn.on_clicked(lambda e: self.rotate_cloud(2, 'z', -10))
        
        # Global controls
        button_start_x = 0.85
        
        # Reset Button
        self.reset_btn_ax = plt.axes([button_start_x, button_y, button_width, button_height])
        self.reset_btn = Button(self.reset_btn_ax, 'Reset')
        self.reset_btn.on_clicked(self.reset_clouds)
        
        # Select Vertices Button
        self.select_btn_ax = plt.axes([button_start_x, button_y - button_height - button_gap, button_width, button_height])
        self.select_btn = Button(self.select_btn_ax, 'Select')
        self.select_btn.on_clicked(self.start_selection)
        
        # Append Button (for adding the current selection to the list)
        self.append_btn_ax = plt.axes([button_start_x, button_y - 2*(button_width + button_gap), button_width, button_height])
        self.append_btn = Button(self.append_btn_ax, 'Append')
        self.append_btn.on_clicked(self.append_selection)
        
        # Done Button
        self.done_btn_ax = plt.axes([button_start_x, button_y - 3*(button_width + button_gap), button_width, button_height])
        self.done_btn = Button(self.done_btn_ax, 'Done')
        self.done_btn.on_clicked(self.done)
        
        # Status message
        self.status_text = self.fig.text(0.5, 0.02, "Ready", ha='center', fontsize=10)
        
        # Store rotation and translation buttons for disabling
        self.rotation_buttons = [
            self.cloud1_rx_plus_btn, self.cloud1_rx_minus_btn,
            self.cloud1_ry_plus_btn, self.cloud1_ry_minus_btn,
            self.cloud1_rz_plus_btn, self.cloud1_rz_minus_btn,
            self.cloud2_rx_plus_btn, self.cloud2_rx_minus_btn,
            self.cloud2_ry_plus_btn, self.cloud2_ry_minus_btn,
            self.cloud2_rz_plus_btn, self.cloud2_rz_minus_btn
        ]
        
        self.translation_buttons = [
            self.cloud1_x_plus_btn, self.cloud1_x_minus_btn,
            self.cloud1_y_plus_btn, self.cloud1_y_minus_btn,
            self.cloud1_z_plus_btn, self.cloud1_z_minus_btn,
            self.cloud2_x_plus_btn, self.cloud2_x_minus_btn,
            self.cloud2_y_plus_btn, self.cloud2_y_minus_btn,
            self.cloud2_z_plus_btn, self.cloud2_z_minus_btn
        ]
    
    def translate_cloud(self, cloud_id, axis, amount):
        """Translate a point cloud along an axis"""
        # Skip if in selection mode
        if self.selection_mode:
            return
            
        if cloud_id == 1:
            # Update translation parameters
            if axis == 'x':
                self.cloud1_translation[0] += amount
            elif axis == 'y':
                self.cloud1_translation[1] += amount
            elif axis == 'z':
                self.cloud1_translation[2] += amount
            
            # Apply transformation
            self.apply_transformation_cloud1()
        
        elif cloud_id == 2:
            # Update translation parameters
            if axis == 'x':
                self.cloud2_translation[0] += amount
            elif axis == 'y':
                self.cloud2_translation[1] += amount
            elif axis == 'z':
                self.cloud2_translation[2] += amount
            
            # Apply transformation
            self.apply_transformation_cloud2()
        
        # Update plot
        self.plot_data()
    
    def rotate_cloud(self, cloud_id, axis, degrees):
        """Rotate a point cloud around an axis (degrees)"""
        # Skip if in selection mode
        if self.selection_mode:
            return
            
        # Convert degrees to radians
        angle_rad = np.radians(degrees)
        
        if cloud_id == 1:
            # Update rotation parameters
            if axis == 'x':
                self.cloud1_rotation[0] += angle_rad
            elif axis == 'y':
                self.cloud1_rotation[1] += angle_rad
            elif axis == 'z':
                self.cloud1_rotation[2] += angle_rad
            
            # Apply transformation
            self.apply_transformation_cloud1()
        
        elif cloud_id == 2:
            # Update rotation parameters
            if axis == 'x':
                self.cloud2_rotation[0] += angle_rad
            elif axis == 'y':
                self.cloud2_rotation[1] += angle_rad
            elif axis == 'z':
                self.cloud2_rotation[2] += angle_rad
            
            # Apply transformation
            self.apply_transformation_cloud2()
        
        # Update plot
        self.plot_data()
    
    def apply_transformation_cloud1(self):
        """Apply the current transformation to cloud 1"""
        # Start with original cloud
        self.cloud1_vertices = copy.deepcopy(self.original_cloud1)
        
        # Get centroid for rotation
        centroid = np.mean(self.cloud1_vertices, axis=0)
        
        # Apply rotation
        R = self.get_rotation_matrix(self.cloud1_rotation)
        
        # Apply rotation around centroid
        self.cloud1_vertices = (self.cloud1_vertices - centroid) @ R.T + centroid
        
        # Apply translation
        self.cloud1_vertices += np.array(self.cloud1_translation)
    
    def apply_transformation_cloud2(self):
        """Apply the current transformation to cloud 2"""
        # Start with original cloud
        self.cloud2_vertices = copy.deepcopy(self.original_cloud2)
        
        # Get centroid for rotation
        centroid = np.mean(self.cloud2_vertices, axis=0)
        
        # Apply rotation
        R = self.get_rotation_matrix(self.cloud2_rotation)
        
        # Apply rotation around centroid
        self.cloud2_vertices = (self.cloud2_vertices - centroid) @ R.T + centroid
        
        # Apply translation
        self.cloud2_vertices += np.array(self.cloud2_translation)
    
    def get_rotation_matrix(self, rotation):
        """Create a rotation matrix from XYZ Euler angles (in radians)"""
        # Create rotation matrices for X, Y, and Z axes
        rx, ry, rz = rotation
        
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(rx), -np.sin(rx)],
            [0, np.sin(rx), np.cos(rx)]
        ])
        
        Ry = np.array([
            [np.cos(ry), 0, np.sin(ry)],
            [0, 1, 0],
            [-np.sin(ry), 0, np.cos(ry)]
        ])
        
        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0],
            [np.sin(rz), np.cos(rz), 0],
            [0, 0, 1]
        ])
        
        # Combine rotations (XYZ order)
        return Rz @ Ry @ Rx
    
    def start_selection(self, event):
        """Start the point selection process"""
        self.selection_mode = True
        self.active_cloud = 1
        
        # Clear any previous selections
        self.cloud1_selection = []
        self.cloud2_selection = []
        
        # Disable rotation and translation buttons during selection
        self.disable_buttons()
        
        # Disable 3D rotation/pan for both plots
        self.disable_3d_navigation()
        
        # Update button states
        self.select_btn.label.set_text('Cancel')
        self.select_btn.on_clicked(self.cancel_selection)
        
        self.update_status("Select point(s) from Cloud 1 (drag for box selection)")
        self.fig.canvas.draw_idle()
    
    def cancel_selection(self, event):
        """Cancel the current selection process"""
        self.selection_mode = False
        self.active_cloud = None
        self.cloud1_selection = []
        self.cloud2_selection = []
        
        # Re-enable rotation and translation buttons
        self.enable_buttons()
        
        # Re-enable 3D rotation/pan for both plots
        self.enable_3d_navigation()
        
        # Update button states
        self.select_btn.label.set_text('Select')
        self.select_btn.on_clicked(self.start_selection)
        
        self.update_status("Selection cancelled")
        self.fig.canvas.draw_idle()
    
    def disable_buttons(self):
        """Disable all transformation buttons"""
        for button in self.rotation_buttons + self.translation_buttons:
            button.color = '0.75'
            button.hovercolor = '0.75'
        self.fig.canvas.draw_idle()
    
    def enable_buttons(self):
        """Enable all transformation buttons"""
        for button in self.rotation_buttons + self.translation_buttons:
            button.color = '0.85'
            button.hovercolor = '0.95'
        self.fig.canvas.draw_idle()
    
    def disable_3d_navigation(self):
        """Disable 3D rotation and panning"""
        # Store the original event handlers
        self.original_handlers = {
            'ax1_button_press': self.ax_cloud1._button_press,
            'ax1_button_release': self.ax_cloud1._button_release,
            'ax1_motion_notify': self.ax_cloud1._on_move,
            'ax2_button_press': self.ax_cloud2._button_press,
            'ax2_button_release': self.ax_cloud2._button_release,
            'ax2_motion_notify': self.ax_cloud2._on_move
        }
        
        # Replace with dummy handlers
        def dummy_handler(event): 
            pass
            
        self.ax_cloud1._button_press = dummy_handler
        self.ax_cloud1._button_release = dummy_handler
        self.ax_cloud1._on_move = dummy_handler
        self.ax_cloud2._button_press = dummy_handler
        self.ax_cloud2._button_release = dummy_handler
        self.ax_cloud2._on_move = dummy_handler
    
    def enable_3d_navigation(self):
        """Re-enable 3D rotation and panning"""
        if hasattr(self, 'original_handlers'):
            self.ax_cloud1._button_press = self.original_handlers['ax1_button_press']
            self.ax_cloud1._button_release = self.original_handlers['ax1_button_release']
            self.ax_cloud1._on_move = self.original_handlers['ax1_motion_notify']
            self.ax_cloud2._button_press = self.original_handlers['ax2_button_press']
            self.ax_cloud2._button_release = self.original_handlers['ax2_button_release']
            self.ax_cloud2._on_move = self.original_handlers['ax2_motion_notify']
    
    def append_selection(self, event):
        """Append the current selection to the list of correspondences"""
        if not self.cloud1_selection or not self.cloud2_selection:
            return
        
        # Add the correspondence pair
        self.selected_points.append([
            self.cloud1_selection.copy(), 
            self.cloud2_selection.copy()
        ])
        
        # Reset selection mode
        self.selection_mode = False
        self.active_cloud = None
        
        # Clear current selections
        self.cloud1_selection = []
        self.cloud2_selection = []
        
        # Re-enable rotation and translation buttons
        self.enable_buttons()
        
        # Re-enable 3D navigation
        self.enable_3d_navigation()
        
        # Update button states
        self.select_btn.label.set_text('Select')
        self.select_btn.on_clicked(self.start_selection)
        
        # Update the display
        count1 = len(self.selected_points[-1][0])
        count2 = len(self.selected_points[-1][1])
        self.update_status(f"Added correspondence group #{len(self.selected_points)} with {count1} and {count2} points")
        self.plot_data()
    
    def reset_clouds(self, event):
        """Reset clouds to original positions"""
        # Reset transformation parameters
        self.cloud1_translation = [0.0, 0.0, 0.0]
        self.cloud1_rotation = [0.0, 0.0, 0.0]
        
        self.cloud2_translation = [0.0, 0.0, 0.0]
        self.cloud2_rotation = [0.0, 0.0, 0.0]
        
        # Reset vertices
        self.cloud1_vertices = copy.deepcopy(self.original_cloud1)
        self.cloud2_vertices = copy.deepcopy(self.original_cloud2)
        
        # Cancel any active selection
        if self.selection_mode:
            self.cancel_selection(None)
        
        # Update plot
        self.plot_data()
        self.update_status("Clouds reset to original positions")
    
    def done(self, event):
        """Finish and close the tool"""
        plt.close(self.fig)
    
    def update_status(self, message):
        """Update status text"""
        self.status_text.set_text(message)
        self.fig.canvas.draw_idle()
    
    def setup_interactions(self):
        """Set up interactive elements"""
        # Connect picker event for point selection
        self.fig.canvas.mpl_connect('pick_event', self.on_pick)
        
        # Connect key events for shortcuts
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        
        # Connect mouse events for box selection
        self.fig.canvas.mpl_connect('button_press_event', self.on_button_press)
        self.fig.canvas.mpl_connect('button_release_event', self.on_button_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion_notify)
    
    def on_key_press(self, event):
        """Handle keyboard shortcuts"""
        if event.key == 'escape':
            # Cancel selection mode
            if self.selection_mode:
                self.cancel_selection(None)
        elif event.key == 'r':
            # Reset clouds
            self.reset_clouds(None)
    
    def on_button_press(self, event):
        """Handle mouse button press for box selection"""
        if not self.selection_mode or event.button != 1:  # Only handle left-click
            return
            
        # Check if click is in one of our axes
        if event.inaxes == self.ax_cloud1 and self.active_cloud == 1:
            self.box_selecting = True
            self.box_cloud = 1
            self.box_start = (event.xdata, event.ydata)
            self.update_status("Drag to select multiple points")
        elif event.inaxes == self.ax_cloud2 and self.active_cloud == 2:
            self.box_selecting = True
            self.box_cloud = 2
            self.box_start = (event.xdata, event.ydata)
            self.update_status("Drag to select multiple points")
            
    def on_motion_notify(self, event):
        """Handle mouse movement for box selection"""
        if not self.box_selecting or event.inaxes is None:
            return
            
        # Update current box corner
        if (self.box_cloud == 1 and event.inaxes == self.ax_cloud1) or \
           (self.box_cloud == 2 and event.inaxes == self.ax_cloud2):
            self.box_current = (event.xdata, event.ydata)
            self.draw_selection_box()
            
    def on_button_release(self, event):
        """Handle mouse button release for finalizing box selection"""
        if not self.box_selecting or event.button != 1:
            return
            
        # Finalize box selection
        if self.box_start and self.box_current:
            # Get the appropriate point cloud data
            if self.box_cloud == 1:
                points = self.cloud1_vertices
                ax = self.ax_cloud1
            else:
                points = self.cloud2_vertices
                ax = self.ax_cloud2
                
            # Determine the 2D bounding box from the camera's perspective
            box_min_x = min(self.box_start[0], self.box_current[0])
            box_max_x = max(self.box_start[0], self.box_current[0])
            box_min_y = min(self.box_start[1], self.box_current[1])
            box_max_y = max(self.box_start[1], self.box_current[1])
            
            # Find points that fall within the bounding box in the current view
            selected_indices = []
            for i in range(len(points)):
                # Project 3D point to 2D screen coordinates
                x, y, z = points[i]
                x2d, y2d = self.project_point_to_2d(ax, x, y, z)
                
                # Check if point is inside the selection box
                if (box_min_x <= x2d <= box_max_x) and (box_min_y <= y2d <= box_max_y):
                    selected_indices.append(i)
            
            # Store all selected points
            if selected_indices:
                if self.box_cloud == 1:
                    # Store all selected points from cloud 1
                    self.cloud1_selection = selected_indices
                    self.active_cloud = 2
                    
                    self.update_status(f"Selected {len(selected_indices)} points from Cloud 1. Now select from Cloud 2.")
                    
                elif self.box_cloud == 2:
                    # Store all selected points from cloud 2
                    self.cloud2_selection = selected_indices
                    
                    self.update_status(f"Selected {len(selected_indices)} points from Cloud 2. Click 'Append' to add this correspondence.")
            else:
                self.update_status("No points in selection box. Try again.")
        
        # Reset box selection state
        self.box_selecting = False
        self.box_start = None
        self.box_current = None
        
        # Update the visualization
        self.plot_data()
        self.fig.canvas.draw_idle()
        
    def draw_selection_box(self):
        """Draw the selection box rectangle"""
        if not self.box_start or not self.box_current:
            return
            
        # Determine which axes to draw on
        ax = self.ax_cloud1 if self.box_cloud == 1 else self.ax_cloud2
        
        # Clear and redraw everything
        self.plot_data()
        
        # Draw box as line segments
        x1, y1 = self.box_start
        x2, y2 = self.box_current
        
        # Create a 3D selection box using lines
        # Horizontal lines - at "ground" level (z=0)
        ax.plot([x1, x2], [y1, y1], [0, 0], 'y--', alpha=0.8, linewidth=1.5)
        ax.plot([x1, x2], [y2, y2], [0, 0], 'y--', alpha=0.8, linewidth=1.5)
        
        # Vertical lines - at "ground" level (z=0)
        ax.plot([x1, x1], [y1, y2], [0, 0], 'y--', alpha=0.8, linewidth=1.5)
        ax.plot([x2, x2], [y1, y2], [0, 0], 'y--', alpha=0.8, linewidth=1.5)
        
        self.fig.canvas.draw_idle()
        
    def project_point_to_2d(self, ax, x, y, z):
        """Project a 3D point onto the 2D view plane of the given axes"""
        # Get the projection matrix from the axes
        proj = ax.get_proj()
        
        # Project the 3D point to normalized coordinates
        x2d, y2d, _ = proj3d.proj_transform(x, y, z, proj)
        
        return x2d, y2d
        
    def on_pick(self, event):
        """Handle picking a point"""
        if not self.selection_mode:
            return
        
        # Determine which axes and thus which cloud was clicked
        if event.artist.axes == self.ax_cloud1 and self.active_cloud == 1:
            cloud_id = 1
            point_idx = event.ind[0]  # Get the first index if multiple points were picked
            
            # Store selection and switch to cloud 2
            self.cloud1_selection = [point_idx]  # Store as list for consistency
            self.active_cloud = 2
            self.update_status(f"Selected point {point_idx} from Cloud 1. Now select from Cloud 2.")
            
            # Highlight the selected point
            self.plot_data()
            
        elif event.artist.axes == self.ax_cloud2 and self.active_cloud == 2:
            cloud_id = 2
            point_idx = event.ind[0]  # Get the first index if multiple points were picked
            
            # Store the cloud 2 selection
            self.cloud2_selection = [point_idx]  # Store as list for consistency
            
            self.update_status(f"Selected point {point_idx} from Cloud 2. Click 'Append' to add this correspondence.")
            
            # Highlight both selected points
            self.plot_data()
        
        self.fig.canvas.draw_idle()
        
    def plot_data(self):
        """Plot all data on the figure"""
        # Clear axes
        self.ax_cloud1.clear()
        self.ax_cloud2.clear()
        
        # Set titles and labels
        self.ax_cloud1.set_title('Point Cloud 1')
        self.ax_cloud1.set_xlabel('X')
        self.ax_cloud1.set_ylabel('Y')
        self.ax_cloud1.set_zlabel('Z')
        
        self.ax_cloud2.set_title('Point Cloud 2')
        self.ax_cloud2.set_xlabel('X')
        self.ax_cloud2.set_ylabel('Y')
        self.ax_cloud2.set_zlabel('Z')
        
        # Clean up the plots (remove background, grids, etc.)
        for ax in [self.ax_cloud1, self.ax_cloud2]:
            ax.set_facecolor('white')  # Set background to white instead of transparent
            ax.grid(False)  # Remove grid
            ax.xaxis.pane.fill = False  # Remove x-pane fill
            ax.yaxis.pane.fill = False  # Remove y-pane fill 
            ax.zaxis.pane.fill = False  # Remove z-pane fill
            ax.xaxis.pane.set_edgecolor('white')  # White edges for panes
            ax.yaxis.pane.set_edgecolor('white')
            ax.zaxis.pane.set_edgecolor('white')
        
        # Plot Cloud 1
        cloud1_scatter = self.ax_cloud1.scatter(
            self.cloud1_vertices[:, 0],
            self.cloud1_vertices[:, 1],
            self.cloud1_vertices[:, 2],
            c=self.cloud1_color,
            s=1,
            alpha=0.7,
            picker=True,
            pickradius=5
        )
        
        # Plot Cloud 2
        cloud2_scatter = self.ax_cloud2.scatter(
            self.cloud2_vertices[:, 0],
            self.cloud2_vertices[:, 1],
            self.cloud2_vertices[:, 2],
            c=self.cloud2_color,
            s=1,
            alpha=0.7,
            picker=True,
            pickradius=5
        )
        
        # Highlight the currently selected points in cloud 1 (if any)
        if self.selection_mode and self.cloud1_selection:
            # Get indices of selected points
            indices = self.cloud1_selection
            
            # Extract coordinates for selected points
            points = self.cloud1_vertices[indices]
            
            # Plot selected points
            self.ax_cloud1.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                c=self.selected_point_color,
                s=30,
                edgecolors='black',
                linewidths=1
            )
        
        # Highlight the currently selected points in cloud 2 (if any)
        if self.selection_mode and self.cloud2_selection:
            # Get indices of selected points
            indices = self.cloud2_selection
            
            # Extract coordinates for selected points
            points = self.cloud2_vertices[indices]
            
            # Plot selected points
            self.ax_cloud2.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                c=self.selected_point_color,
                s=30,
                edgecolors='black',
                linewidths=1
            )
        
        # Highlight all previously selected points
        for i, pair in enumerate(self.selected_points):
            cloud1_indices, cloud2_indices = pair
            
            # Highlight points in Cloud 1
            if cloud1_indices:
                points1 = self.cloud1_vertices[cloud1_indices]
                self.ax_cloud1.scatter(
                    points1[:, 0],
                    points1[:, 1],
                    points1[:, 2],
                    c=self.selected_point_color,
                    s=30,
                    edgecolors='black',
                    linewidths=1
                )
                
                # Add group label for this correspondence
                if len(points1) > 0:
                    centroid1 = np.mean(points1, axis=0)
                    self.ax_cloud1.text(
                        centroid1[0],
                        centroid1[1],
                        centroid1[2],
                        f'Group {i+1}',
                        color='black',
                        fontsize=9,
                        fontweight='bold'
                    )
            
            # Highlight points in Cloud 2
            if cloud2_indices:
                points2 = self.cloud2_vertices[cloud2_indices]
                self.ax_cloud2.scatter(
                    points2[:, 0],
                    points2[:, 1],
                    points2[:, 2],
                    c=self.selected_point_color,
                    s=30,
                    edgecolors='black',
                    linewidths=1
                )
                
                # Add group label for this correspondence
                if len(points2) > 0:
                    centroid2 = np.mean(points2, axis=0)
                    self.ax_cloud2.text(
                        centroid2[0],
                        centroid2[1],
                        centroid2[2],
                        f'Group {i+1}',
                        color='black',
                        fontsize=9,
                        fontweight='bold'
                    )
        
        # Draw simple axis indicators
        self.draw_axes_indicators(self.ax_cloud1)
        self.draw_axes_indicators(self.ax_cloud2)
        
        # Set 3D aspects and view
        for ax in [self.ax_cloud1, self.ax_cloud2]:
            ax.view_init(elev=30, azim=45)
    
    def draw_axes_indicators(self, ax, size=0.1):
        """Draw simple XYZ axes indicators"""
        # Draw simple lines for X, Y, Z axes
        ax.plot([0, size], [0, 0], [0, 0], 'r-', linewidth=2)  # X axis - red
        ax.plot([0, 0], [0, size], [0, 0], 'g-', linewidth=2)  # Y axis - green
        ax.plot([0, 0], [0, 0], [0, size], 'b-', linewidth=2)  # Z axis - blue
    
    def get_selected_correspondences(self):
        """Return the selected point correspondences"""
        return self.selected_points
    
    def run(self):
        """Run the interactive tool"""
        plt.show()
        return {
            "correspondences": self.selected_points,
            "cloud1_transform": {
                "translation": self.cloud1_translation,
                "rotation_degrees": [np.degrees(r) for r in self.cloud1_rotation]
            },
            "cloud2_transform": {
                "translation": self.cloud2_translation,
                "rotation_degrees": [np.degrees(r) for r in self.cloud2_rotation]
            }
        }


def select_point_correspondences(cloud1_vertices, cloud2_vertices, figsize=(16, 10)):
    """
    Launch the point cloud correspondence selector and return the results.
    
    Args:
        cloud1_vertices: Point cloud 1 vertices as numpy array (N x 3)
        cloud2_vertices: Point cloud 2 vertices as numpy array (M x 3)
        figsize: Figure size as tuple (width, height)
    
    Returns:
        Dictionary with correspondence data and transformations
    """
    selector = PointCloudCorrespondenceSelector(
        cloud1_vertices=cloud1_vertices,
        cloud2_vertices=cloud2_vertices,
        figsize=figsize
    )
    
    return selector.run()