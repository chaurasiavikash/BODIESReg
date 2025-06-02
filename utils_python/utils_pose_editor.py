import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D
import json
import copy
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
import os
import threading

class InteractiveJointEditor:
    def __init__(self, point_cloud_vertices=None, smpl_landmarks=None, 
                 xz_image_path=None, yz_image_path=None,
                 confidence_threshold=0.1, figsize=(16, 10)):
        """
        Interactive editor for SMPL joint landmarks with optional background images.
        
        Args:
            point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
            smpl_landmarks: Dictionary of SMPL landmarks
            xz_image_path: Optional path to background image for XZ projection
            yz_image_path: Optional path to background image for YZ projection
            confidence_threshold: Minimum confidence to display a landmark
            figsize: Figure size as tuple (width, height)
        """
        self.point_cloud_vertices = point_cloud_vertices
        self.original_landmarks = copy.deepcopy(smpl_landmarks)
        self.smpl_landmarks = copy.deepcopy(smpl_landmarks)
        self.confidence_threshold = confidence_threshold
        self.figsize = figsize
        self.xz_image_path = xz_image_path
        self.yz_image_path = yz_image_path
        
        # Image properties
        self.xz_image = None
        self.yz_image = None
        self.xz_img_box = None
        self.yz_img_box = None
        self.xz_img_scale = 1.0
        self.yz_img_scale = 1.0
        self.xz_img_offset = [0, 0]  # [x, z]
        self.yz_img_offset = [0, 0]  # [y, z]
        
        # Timer for auto-hiding controls
        self.control_hide_timer = None
        self.image_control_visible = False
        
        # Define SMPL-H kinematic tree (parent-child relationships)
        self.kinematic_tree = [
            -1,    # 0: pelvis (root, no parent)
            0,     # 1: left_hip
            0,     # 2: right_hip
            0,     # 3: spine1
            1,     # 4: left_knee
            2,     # 5: right_knee
            3,     # 6: spine2
            4,     # 7: left_ankle
            5,     # 8: right_ankle
            6,     # 9: spine3
            7,     # 10: left_foot
            8,     # 11: right_foot
            9,     # 12: neck
            12,    # 13: left_collar
            12,    # 14: right_collar
            12,    # 15: head
            13,    # 16: left_shoulder
            14,    # 17: right_shoulder
            16,    # 18: left_elbow
            17,    # 19: right_elbow
            18,    # 20: left_wrist
            19     # 21: right_wrist
        ]
        
        # SMPL keypoint names
        self.smpl_keypoint_names = {
            0: 'pelvis',
            1: 'left_hip',
            2: 'right_hip',
            3: 'spine1',
            4: 'left_knee',
            5: 'right_knee',
            6: 'spine2',
            7: 'left_ankle',
            8: 'right_ankle',
            9: 'spine3',
            10: 'left_foot',
            11: 'right_foot',
            12: 'neck',
            13: 'left_collar',
            14: 'right_collar',
            15: 'head',
            16: 'left_shoulder',
            17: 'right_shoulder',
            18: 'left_elbow',
            19: 'right_elbow',
            20: 'left_wrist',
            21: 'right_wrist'
        }
        
        # Color for different parts
        self.body_colors = {
            'torso': 'blue',       # Pelvis, spine, neck
            'left_leg': 'green',   # Left hip, knee, ankle, foot
            'right_leg': 'cyan',   # Right hip, knee, ankle, foot
            'left_arm': 'red',     # Left shoulder, elbow, wrist
            'right_arm': 'magenta',# Right shoulder, elbow, wrist
            'head': 'yellow'       # Head
        }
        
        # Map keypoint indices to body parts
        self.body_part_map = {
            0: 'torso',    # pelvis
            1: 'left_leg', # left_hip
            2: 'right_leg',# right_hip
            3: 'torso',    # spine1
            4: 'left_leg', # left_knee
            5: 'right_leg',# right_knee
            6: 'torso',    # spine2
            7: 'left_leg', # left_ankle
            8: 'right_leg',# right_ankle
            9: 'torso',    # spine3
            10: 'left_leg',# left_foot
            11: 'right_leg',# right_foot
            12: 'torso',   # neck
            13: 'left_arm',# left_collar
            14: 'right_arm',# right_collar
            15: 'head',    # head
            16: 'left_arm',# left_shoulder
            17: 'right_arm',# right_shoulder
            18: 'left_arm',# left_elbow
            19: 'right_arm',# right_elbow
            20: 'left_arm',# left_wrist
            21: 'right_arm' # right_wrist
        }
        
        # Setup initial state
        self.active_joint = None
        self.active_view = None  # 'xz', 'yz', or '3d'
        self.dragging_image = None  # 'xz' or 'yz' or None
        self.joint_points = {}
        self.joint_connections = {}
        self.joint_labels = {}
        self.joint_scatter_plots = {'xz': {}, 'yz': {}, '3d': {}}
        
        # Extract initial points
        self.extract_points()
        
        # Load background images if provided
        self.load_background_images()
        
        # Create figure
        self.setup_figure()
        
    def extract_points(self):
        """Extract points and confidences from landmarks"""
        self.all_points = []
        self.all_confidences = []
        self.detected_indices = []
        
        for idx in range(22):  # SMPL has 22 keypoints (0-21)
            if idx in self.smpl_landmarks['points']:
                point = self.smpl_landmarks['points'][idx]
                confidence = self.smpl_landmarks['confidences'].get(idx, 0.0)
                
                if confidence >= self.confidence_threshold:
                    self.all_points.append(point)
                    self.all_confidences.append(confidence)
                    self.detected_indices.append(idx)
        
        # Convert to numpy arrays
        self.points_array = np.array(self.all_points)
        self.confidences_array = np.array(self.all_confidences)
    
    def load_background_images(self):
        """Load background images if paths are provided"""
        if self.xz_image_path and os.path.exists(self.xz_image_path):
            try:
                self.xz_image = plt.imread(self.xz_image_path)
                print(f"Loaded XZ background image: {self.xz_image_path}")
            except Exception as e:
                print(f"Error loading XZ image: {e}")
                self.xz_image = None
        
        if self.yz_image_path and os.path.exists(self.yz_image_path):
            try:
                self.yz_image = plt.imread(self.yz_image_path)
                print(f"Loaded YZ background image: {self.yz_image_path}")
            except Exception as e:
                print(f"Error loading YZ image: {e}")
                self.yz_image = None
    
    def setup_figure(self):
        """Create the figure and its components"""
        self.fig = plt.figure(figsize=self.figsize)

        # Create a grid with 3 plots side by side (XZ, YZ, and 3D view) and space for buttons
        gs = gridspec.GridSpec(2, 3, height_ratios=[7, 1], width_ratios=[1,1,1])

        # XZ projection (first column)
        self.ax_xz = self.fig.add_subplot(gs[0, 0])
        self.ax_xz.set_title('Projection 1')
        self.ax_xz.set_xlabel('X')
        self.ax_xz.set_ylabel('Z')
        self.ax_xz.grid(True, linestyle='--', alpha=0.7)

        # YZ projection (middle column)
        self.ax_yz = self.fig.add_subplot(gs[0, 1])
        self.ax_yz.set_title('Projection 2')
        self.ax_yz.set_xlabel('Y')
        self.ax_yz.set_ylabel('Z')
        self.ax_yz.grid(True, linestyle='--', alpha=0.7)

        # 3D view (right column, slightly wider)
        self.ax_3d = self.fig.add_subplot(gs[0, 2], projection='3d')
        self.ax_3d.set_title('3D View')
        self.ax_3d.set_xlabel('X')
        self.ax_3d.set_ylabel('Y')
        self.ax_3d.set_zlabel('Z')
        self.ax_3d.set_box_aspect([1, 1, 1])  # 1:1:1 aspect ratio

        # Create a toolbar area for buttons
        self.toolbar_ax = self.fig.add_subplot(gs[1, :])
        self.toolbar_ax.axis('off')

        # Create buttons with smaller size
        button_width = 0.055
        button_height = 0.05
        button_y = 0.05  # Position buttons higher
        button_gap = 0.008
        button_start = 0.05

        # Reset button
        self.reset_btn_ax = plt.axes([button_start, button_y, button_width, button_height])
        self.reset_btn = Button(self.reset_btn_ax, 'Reset')
        self.reset_btn.on_clicked(self.reset_joints)

        # Save button
        # self.save_btn_ax = plt.axes([button_start + (button_width + button_gap), button_y, button_width, button_height])
        # self.save_btn = Button(self.save_btn_ax, 'Save JSON')
        # self.save_btn.on_clicked(self.save_to_json)

        # Load XZ Image button
        self.load_xz_img_btn_ax = plt.axes([button_start + 2*(button_width + button_gap), button_y, button_width, button_height])
        self.load_xz_img_btn = Button(self.load_xz_img_btn_ax, 'Load XZ')
        self.load_xz_img_btn.on_clicked(self.load_xz_background_image_dialog)

        # Load YZ Image button
        self.load_yz_img_btn_ax = plt.axes([button_start + 3*(button_width + button_gap), button_y, button_width, button_height])
        self.load_yz_img_btn = Button(self.load_yz_img_btn_ax, 'Load YZ')
        self.load_yz_img_btn.on_clicked(self.load_yz_background_image_dialog)

        # Image controls button (shows/hides image controls)
        self.img_ctrl_btn_ax = plt.axes([button_start + 4*(button_width + button_gap), button_y, button_width, button_height])
        self.img_ctrl_btn = Button(self.img_ctrl_btn_ax, 'Img Ctrl')
        self.img_ctrl_btn.on_clicked(self.toggle_image_controls)

        # Rotation buttons
        self.rot_x_plus_btn_ax = plt.axes([button_start + 5*(button_width + button_gap), button_y, button_width, button_height])
        self.rot_x_plus_btn = Button(self.rot_x_plus_btn_ax, 'Rot x+')
        self.rot_x_plus_btn.on_clicked(lambda event: self.rotate_joints(axis='x', angle=10))

        self.rot_x_minus_btn_ax = plt.axes([button_start + 6*(button_width + button_gap), button_y, button_width, button_height])
        self.rot_x_minus_btn = Button(self.rot_x_minus_btn_ax, 'Rot x-')
        self.rot_x_minus_btn.on_clicked(lambda event: self.rotate_joints(axis='x', angle=-10))

        self.rot_y_plus_btn_ax = plt.axes([button_start + 7*(button_width + button_gap), button_y, button_width, button_height])
        self.rot_y_plus_btn = Button(self.rot_y_plus_btn_ax, 'Rot y+')
        self.rot_y_plus_btn.on_clicked(lambda event: self.rotate_joints(axis='y', angle=10))

        self.rot_y_minus_btn_ax = plt.axes([button_start + 8*(button_width + button_gap), button_y, button_width, button_height])
        self.rot_y_minus_btn = Button(self.rot_y_minus_btn_ax, 'Rot y-')
        self.rot_y_minus_btn.on_clicked(lambda event: self.rotate_joints(axis='y', angle=-10))

        self.rot_z_plus_btn_ax = plt.axes([button_start + 9*(button_width + button_gap), button_y, button_width, button_height])
        self.rot_z_plus_btn = Button(self.rot_z_plus_btn_ax, 'Rot z+')
        self.rot_z_plus_btn.on_clicked(lambda event: self.rotate_joints(axis='z', angle=10))

        self.rot_z_minus_btn_ax = plt.axes([button_start + 10*(button_width + button_gap), button_y, button_width, button_height])
        self.rot_z_minus_btn = Button(self.rot_z_minus_btn_ax, 'Rot z-')
        self.rot_z_minus_btn.on_clicked(lambda event: self.rotate_joints(axis='z', angle=-10))

        # Done button
        self.done_btn_ax = plt.axes([button_start + 11*(button_width + button_gap), button_y, button_width, button_height])
        self.done_btn = Button(self.done_btn_ax, 'Done')
        self.done_btn.on_clicked(self.done)

        # Help button
        self.help_btn_ax = plt.axes([button_start + 12*(button_width + button_gap), button_y, button_width, button_height])
        self.help_btn = Button(self.help_btn_ax, 'Help')
        self.help_btn.on_clicked(self.show_help)

        # Create image control sliders (initially hidden)
        self.image_controls_visible = False
        self.image_control_axes = []

        # Overall figure title
        self.fig.suptitle('Interactive Joint Editor', fontsize=12)

        # Adjust figure spacing
        self.fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.95])
        self.fig.subplots_adjust(wspace=0, hspace=0)
        # Set up the interactive elements
        self.plot_data()
        self.setup_interactions()
    
    def setup_image_controls(self):
        """Create or update image control sliders"""
        # Clear existing controls if any
        for ax in self.image_control_axes:
            self.fig.delaxes(ax)
        self.image_control_axes = []

        # Clear slider references when hiding
        if not self.image_controls_visible:
            # Explicitly remove slider callbacks
            if hasattr(self, 'xz_scale_slider'):
                self.xz_scale_slider.on_changed(None)
                self.xz_x_offset_slider.on_changed(None)
                self.xz_z_offset_slider.on_changed(None)
                self.yz_scale_slider.on_changed(None)
                self.yz_y_offset_slider.on_changed(None)
                self.yz_z_offset_slider.on_changed(None)

                # Delete slider references
                del self.xz_scale_slider
                del self.xz_x_offset_slider
                del self.xz_z_offset_slider
                del self.yz_scale_slider
                del self.yz_y_offset_slider
                del self.yz_z_offset_slider

            # When hiding controls, make sure they're completely removed
            self.fig.canvas.draw_idle()
            return

        # Define slider sizes and positions (SMALLER SIZE)
        slider_width = 0.18  # Reduced from 0.25
        slider_height = 0.02  # Reduced from 0.03
        slider_gap = 0.03  # Reduced from 0.05
        x_start = 0.1
        y_start = 0.18  # Moved up to get them out of the way

        # XZ image scale slider
        self.xz_scale_ax = plt.axes([x_start, y_start, slider_width, slider_height])
        self.xz_scale_slider = Slider(
            self.xz_scale_ax, 'scale', 0.1, 3.0, valinit=self.xz_img_scale, valstep=0.05
        )
        self.xz_scale_slider.on_changed(self.update_xz_image_scale)
        self.image_control_axes.append(self.xz_scale_ax)

        # XZ image X offset slider
        self.xz_x_offset_ax = plt.axes([x_start, y_start - slider_gap, slider_width, slider_height])
        self.xz_x_offset_slider = Slider(
            self.xz_x_offset_ax, 'x offset', -2.0, 2.0, valinit=self.xz_img_offset[0], valstep=0.05
        )
        self.xz_x_offset_slider.on_changed(self.update_xz_image_x_offset)
        self.image_control_axes.append(self.xz_x_offset_ax)

        # XZ image Z offset slider
        self.xz_z_offset_ax = plt.axes([x_start, y_start - 2*slider_gap, slider_width, slider_height])
        self.xz_z_offset_slider = Slider(
            self.xz_z_offset_ax, 'z Offset', -2.0, 2.0, valinit=self.xz_img_offset[1], valstep=0.05
        )
        self.xz_z_offset_slider.on_changed(self.update_xz_image_z_offset)
        self.image_control_axes.append(self.xz_z_offset_ax)

        # YZ image scale slider
        self.yz_scale_ax = plt.axes([x_start + slider_width + 0.15, y_start, slider_width, slider_height])
        self.yz_scale_slider = Slider(
            self.yz_scale_ax, 'scale', 0.1, 3.0, valinit=self.yz_img_scale, valstep=0.05
        )
        self.yz_scale_slider.on_changed(self.update_yz_image_scale)
        self.image_control_axes.append(self.yz_scale_ax)

        # YZ image Y offset slider
        self.yz_y_offset_ax = plt.axes([x_start + slider_width + 0.15, y_start - slider_gap, slider_width, slider_height])
        self.yz_y_offset_slider = Slider(
            self.yz_y_offset_ax, 'y offset', -2.0, 2.0, valinit=self.yz_img_offset[0], valstep=0.05
        )
        self.yz_y_offset_slider.on_changed(self.update_yz_image_y_offset)
        self.image_control_axes.append(self.yz_y_offset_ax)

        # YZ image Z offset slider
        self.yz_z_offset_ax = plt.axes([x_start + slider_width + 0.15, y_start - 2*slider_gap, slider_width, slider_height])
        self.yz_z_offset_slider = Slider(
            self.yz_z_offset_ax, 'z offset', -2.0, 2.0, valinit=self.yz_img_offset[1], valstep=0.05
        )
        self.yz_z_offset_slider.on_changed(self.update_yz_image_z_offset)
        self.image_control_axes.append(self.yz_z_offset_ax)

        # Start a timer to hide the controls after 5 seconds
        self.schedule_control_hide()

        self.fig.canvas.draw_idle()
    
    def schedule_control_hide(self):
        """Schedule hiding the image controls after a delay"""
        # Cancel any existing timer
        if self.control_hide_timer is not None:
            self.control_hide_timer.cancel()
        
        # Set new timer to hide controls after 5 seconds
        self.control_hide_timer = threading.Timer(5.0, self.hide_image_controls)
        self.control_hide_timer.daemon = True  # Make thread daemon so it doesn't block program exit
        self.control_hide_timer.start()
    
    def hide_image_controls(self):
        """Hide the image controls"""
        self.image_controls_visible = False
        if self.image_controls_visible:
            self.image_controls_visible = False

            # Clear existing controls and disconnect all callbacks
            for ax in self.image_control_axes:
                self.fig.delaxes(ax)
            self.image_control_axes = []

            # Remove slider references and callbacks
            if hasattr(self, 'xz_scale_slider'):
                self.xz_scale_slider.on_changed(None)
                self.xz_x_offset_slider.on_changed(None)
                self.xz_z_offset_slider.on_changed(None)
                self.yz_scale_slider.on_changed(None)
                self.yz_y_offset_slider.on_changed(None)
                self.yz_z_offset_slider.on_changed(None)

            # Force garbage collection
            import gc
            gc.collect()

            # Redraw to ensure controls are gone
            self.fig.canvas.draw_idle()

    def update_xz_image_scale(self, val):
        """Update the XZ image scale"""
        self.xz_img_scale = val
        self.update_background_images()
        self.schedule_control_hide()  # Reset timer on interaction
    
    def update_xz_image_x_offset(self, val):
        """Update the XZ image X offset"""
        self.xz_img_offset[0] = val
        self.update_background_images()
        self.schedule_control_hide()  # Reset timer on interaction
    
    def update_xz_image_z_offset(self, val):
        """Update the XZ image Z offset"""
        self.xz_img_offset[1] = val
        self.update_background_images()
        self.schedule_control_hide()  # Reset timer on interaction
    
    def update_yz_image_scale(self, val):
        """Update the YZ image scale"""
        self.yz_img_scale = val
        self.update_background_images()
        self.schedule_control_hide()  # Reset timer on interaction
    
    def update_yz_image_y_offset(self, val):
        """Update the YZ image Y offset"""
        self.yz_img_offset[0] = val
        self.update_background_images()
        self.schedule_control_hide()  # Reset timer on interaction
    
    def update_yz_image_z_offset(self, val):
        """Update the YZ image Z offset"""
        self.yz_img_offset[1] = val
        self.update_background_images()
        self.schedule_control_hide()  # Reset timer on interaction
    
    def toggle_image_controls(self, event):
        """Show or hide image control sliders"""
        self.image_controls_visible = not self.image_controls_visible
        self.setup_image_controls()
    
    def load_xz_background_image_dialog(self, event):
        """Open file dialog to load XZ background image"""
        from tkinter import filedialog, Tk
        root = Tk()
        root.withdraw()  # Hide the root window
        
        # XZ image
        xz_path = filedialog.askopenfilename(
            title="Select XZ (Side View) Background Image",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg;*.jpeg"), 
                  ("BMP files", "*.bmp"), ("TIFF files", "*.tif;*.tiff"), 
                  ("All image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), 
                  ("All files", "*.*")]
        )
        
        if xz_path:
            self.xz_image_path = xz_path
            try:
                self.xz_image = plt.imread(xz_path)
                print(f"Loaded XZ background image: {xz_path}")
                # Update the visualization with the new image
                self.update_background_images()
            except Exception as e:
                print(f"Error loading XZ image: {e}")
                self.xz_image = None
        
        root.destroy()
    
    def load_yz_background_image_dialog(self, event):
        """Open file dialog to load YZ background image"""
        from tkinter import filedialog, Tk
        root = Tk()
        root.withdraw()  # Hide the root window
        
        # YZ image
        yz_path = filedialog.askopenfilename(
            title="Select YZ (Front View) Background Image",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg;*.jpeg"), 
                  ("BMP files", "*.bmp"), ("TIFF files", "*.tif;*.tiff"), 
                  ("All image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), 
                  ("All files", "*.*")]
        )
        
        if yz_path:
            self.yz_image_path = yz_path
            try:
                self.yz_image = plt.imread(yz_path)
                print(f"Loaded YZ background image: {yz_path}")
                # Update the visualization with the new image
                self.update_background_images()
            except Exception as e:
                print(f"Error loading YZ image: {e}")
                self.yz_image = None
        
        root.destroy()
    
    def update_background_images(self):
        """Update background images with current scale and offset"""
        # Remove existing image annotations if present
        if self.xz_img_box is not None:
            self.xz_img_box.remove()
            self.xz_img_box = None
        
        if self.yz_img_box is not None:
            self.yz_img_box.remove()
            self.yz_img_box = None
        
        # Add XZ image if available
        if self.xz_image is not None:
            # Get axis limits
            xlim = self.ax_xz.get_xlim()
            zlim = self.ax_xz.get_ylim()
            
            # Calculate center position based on axis limits and offset
            x_center = np.mean(xlim) + self.xz_img_offset[0]
            z_center = np.mean(zlim) + self.xz_img_offset[1]
            
            # Create image annotation
            img = OffsetImage(self.xz_image, zoom=self.xz_img_scale)
            img.image.axes = self.ax_xz
            
            self.xz_img_box = AnnotationBbox(
                img, (x_center, z_center),
                frameon=False,
                pad=0,
                zorder=0  # Put image in background
            )
            self.ax_xz.add_artist(self.xz_img_box)
        
        # Add YZ image if available
        if self.yz_image is not None:
            # Get axis limits
            ylim = self.ax_yz.get_xlim()
            zlim = self.ax_yz.get_ylim()
            
            # Calculate center position based on axis limits and offset
            y_center = np.mean(ylim) + self.yz_img_offset[0]
            z_center = np.mean(zlim) + self.yz_img_offset[1]
            
            # Create image annotation
            img = OffsetImage(self.yz_image, zoom=self.yz_img_scale)
            img.image.axes = self.ax_yz
            
            self.yz_img_box = AnnotationBbox(
                img, (y_center, z_center),
                frameon=False,
                pad=0,
                zorder=0  # Put image in background
            )
            self.ax_yz.add_artist(self.yz_img_box)
        
        self.fig.canvas.draw_idle()
    
    def rotate_joints(self, axis='x', angle=10):
        """Rotate all joints around the specified axis by the given angle in degrees"""
        # Convert angle to radians
        angle_rad = np.radians(angle)
        
        # Calculate centroid (center of rotation)
        centroid = np.zeros(3)
        count = 0
        for idx, point in self.smpl_landmarks['points'].items():
            centroid += np.array(point)
            count += 1
        
        if count > 0:
            centroid /= count
        
        # Create rotation matrix
        if axis == 'x':
            rot_matrix = np.array([
                [1, 0, 0],
                [0, np.cos(angle_rad), -np.sin(angle_rad)],
                [0, np.sin(angle_rad), np.cos(angle_rad)]
            ])
        elif axis == 'y':
            rot_matrix = np.array([
                [np.cos(angle_rad), 0, np.sin(angle_rad)],
                [0, 1, 0],
                [-np.sin(angle_rad), 0, np.cos(angle_rad)]
            ])
        elif axis == 'z':
            rot_matrix = np.array([
                [np.cos(angle_rad), -np.sin(angle_rad), 0],
                [np.sin(angle_rad), np.cos(angle_rad), 0],
                [0, 0, 1]
            ])
        
        # Apply rotation to each joint
        for idx, point in self.smpl_landmarks['points'].items():
            # Translate to origin
            point_centered = np.array(point) - centroid
            
            # Apply rotation
            point_rotated = np.dot(rot_matrix, point_centered)
            
            # Translate back
            new_point = point_rotated + centroid
            
            # Update joint position
            self.smpl_landmarks['points'][idx] = new_point.tolist()
        
        # Update the visualization
        self.extract_points()
        self.plot_data()
    
    ## for plotting boundaries 
     
    def plot_data(self ):
        """Plot all data on the figure"""
        self.clear_axes()
        
        # Plot point cloud
        if self.point_cloud_vertices is not None and len(self.point_cloud_vertices) > 0:
            # 3D view
            self.ax_3d.scatter(
                self.point_cloud_vertices[:, 0],
                self.point_cloud_vertices[:, 1],
                self.point_cloud_vertices[:, 2],
                c='lightgray', alpha=0.7, s=1, label='Point Cloud'
            )
            
            # XZ projection
            self.ax_xz.scatter(
                self.point_cloud_vertices[:, 0],
                self.point_cloud_vertices[:, 2],
                c='lightgray', alpha=0.7, s=1, label='Point Cloud'
            )
            
            # YZ projection
            self.ax_yz.scatter(
                self.point_cloud_vertices[:, 1],
                self.point_cloud_vertices[:, 2],
                c='lightgray', alpha=0.7, s=1, label='Point Cloud'
            )
            # # If boundary plotting is requested
            # plot_boundary = True
            # # If boundary plotting is requested
            # if plot_boundary:
            #     from scipy.spatial import ConvexHull 
            #     # XZ projection boundary using convex hull (more reliable)
            #     try:
            #         xz_points = np.column_stack((self.point_cloud_vertices[:, 0], 
            #                                      self.point_cloud_vertices[:, 2]))
            #         hull = ConvexHull(xz_points)
            #         hull_vertices = np.append(hull.vertices, hull.vertices[0])  # Close the loop
            #         self.ax_xz.plot(xz_points[hull_vertices, 0], xz_points[hull_vertices, 1], 
            #                        'r-', linewidth=1.5, alpha=0.8)
            #     except Exception as e:
            #         print(f"Could not compute XZ boundary: {e}")

            #     # YZ projection boundary using convex hull
            #     try:
            #         yz_points = np.column_stack((self.point_cloud_vertices[:, 1], 
            #                                      self.point_cloud_vertices[:, 2]))
            #         hull = ConvexHull(yz_points)
            #         hull_vertices = np.append(hull.vertices, hull.vertices[0])  # Close the loop
            #         self.ax_yz.plot(yz_points[hull_vertices, 0], yz_points[hull_vertices, 1], 
            #                        'r-', linewidth=1.5, alpha=0.8)
            #     except Exception as e:
            #         print(f"Could not compute YZ boundary: {e}")

        # Draw connections based on the kinematic tree
        for child_idx in range(len(self.kinematic_tree)):
            parent_idx = self.kinematic_tree[child_idx]
            
            # Skip the root joint
            if parent_idx == -1:
                continue
            
            # Check if both parent and child joints are detected
            if parent_idx in self.smpl_landmarks['points'] and child_idx in self.smpl_landmarks['points']:
                parent_conf = self.smpl_landmarks['confidences'].get(parent_idx, 0.0)
                child_conf = self.smpl_landmarks['confidences'].get(child_idx, 0.0)
                
                # Only draw if both confidences are above threshold
                if parent_conf >= self.confidence_threshold and child_conf >= self.confidence_threshold:
                    parent_point = self.smpl_landmarks['points'][parent_idx]
                    child_point = self.smpl_landmarks['points'][child_idx]
                    
                    # Choose line color based on body part
                    line_color = self.body_colors.get(self.body_part_map.get(child_idx, 'torso'))
                    
                    # Draw 3D line
                    line_3d, = self.ax_3d.plot(
                        [parent_point[0], child_point[0]],
                        [parent_point[1], child_point[1]],
                        [parent_point[2], child_point[2]],
                        c=line_color, linewidth=2, alpha=0.8
                    )
                    
                    # Draw XZ projection line
                    xz_line, = self.ax_xz.plot(
                        [parent_point[0], child_point[0]],
                        [parent_point[2], child_point[2]],
                        c=line_color, linewidth=2, alpha=0.8
                    )
                    
                    # Draw YZ projection line
                    yz_line, = self.ax_yz.plot(
                        [parent_point[1], child_point[1]],
                        [parent_point[2], child_point[2]],
                        c=line_color, linewidth=2, alpha=0.8
                    )
                    
                    # Store connection for later updates
                    connection_key = (parent_idx, child_idx)
                    self.joint_connections[connection_key] = {
                        '3d': line_3d,
                        'xz': xz_line,
                        'yz': yz_line
                    }
        
        # Plot each keypoint
        for i, idx in enumerate(self.detected_indices):
            x, y, z = self.smpl_landmarks['points'][idx]
            confidence = self.smpl_landmarks['confidences'].get(idx, 0.0)
            
            # Point color based on body part
            point_color = self.body_colors.get(self.body_part_map.get(idx, 'torso'))
            
            # Plot point with size based on confidence
            point_size = 50 + 20 * confidence  # Larger points for higher confidence
            
            # 3D view
            scatter_3d = self.ax_3d.scatter(
                x, y, z, c=point_color, s=point_size,
                label=self.smpl_keypoint_names[idx] if i == 0 else "",
                picker=True, pickradius=5
            )
            self.joint_scatter_plots['3d'][idx] = scatter_3d
            
            # Add label in 3D view
            self.ax_3d.text(x, y, z, f'{idx}', fontsize=9, color='white', weight='bold')
            
            # XZ projection
            xz_scatter = self.ax_xz.scatter(
                x, z, c=point_color, s=point_size,
                label=self.smpl_keypoint_names[idx] if i == 0 else "",
                picker=True, pickradius=5
            )
            self.joint_scatter_plots['xz'][idx] = xz_scatter
            
            # YZ projection
            yz_scatter = self.ax_yz.scatter(
                y, z, c=point_color, s=point_size,
                picker=True, pickradius=5
            )
            self.joint_scatter_plots['yz'][idx] = yz_scatter
            
            # Add labels to projections
            xz_text = self.ax_xz.annotate(
                f'{idx}', (x, z), fontsize=9,
                xytext=(0, 0), textcoords='offset points',
                ha='center', va='center', color='white', weight='bold'
            )
            
            yz_text = self.ax_yz.annotate(
                f'{idx}', (y, z), fontsize=9,
                xytext=(0, 0), textcoords='offset points',
                ha='center', va='center', color='white', weight='bold'
            )
            
            # Store points and labels for later updates
            self.joint_points[idx] = {'x': x, 'y': y, 'z': z}
            self.joint_labels[idx] = {'xz': xz_text, 'yz': yz_text}
        
        # Add simple legend for body parts in the 3D view
        legend_elements = []
        for part, color in self.body_colors.items():
            legend_elements.append(plt.Line2D(
                [0], [0], marker='o', color='w',
                label=part.replace('_', ' ').capitalize(),
                markerfacecolor=color, markersize=8
            ))
        
        #self.ax_3d.legend(handles=legend_elements, loc='best', fontsize=8)
        
        # Set 3D aspects and view
        self.ax_3d.view_init(elev=20, azim=30)
        
        # Set equal aspect ratio for projections
        self.ax_xz.set_aspect('equal', adjustable='box')
        self.ax_yz.set_aspect('equal', adjustable='box')
        
        # Set the limits for better visualization
        if len(self.points_array) > 0:
            # Calculate the global min and max for better comparison
            x_min, x_max = np.min(self.points_array[:, 0]), np.max(self.points_array[:, 0])
            y_min, y_max = np.min(self.points_array[:, 1]), np.max(self.points_array[:, 1])
            z_min, z_max = np.min(self.points_array[:, 2]), np.max(self.points_array[:, 2])
            
            # # Add margins for better visualization
            margin_x = 0.05
            margin_y = 0.30
            margin_z = 0.1
            
            x_min -= margin_x
            x_max += margin_x
            y_min -= margin_y
            y_max += margin_y
            z_min -= margin_z
            z_max += margin_z
            
             

            xmin_lim = -1.5
            xmax_lim = 0
            ymin_lim = -1.4
            ymax_lim = 0
            zmin_lim = -.05
            zmax_lim = 2

            # xmin_lim = x_min
            # xmax_lim = x_max
            # ymin_lim = y_min
            # ymax_lim = y_max
            # zmin_lim = z_min
            # zmax_lim = z_max


            # Set limits for 3D view
            self.ax_3d.set_xlim(xmin_lim, xmax_lim)
            self.ax_3d.set_ylim(ymin_lim, ymax_lim)
            self.ax_3d.set_zlim(zmin_lim, zmax_lim)
            
            # Set limits for projections
            xFactor = 1    # Relaxing factor
            yFactor = 1

            self.ax_xz.set_xlim(xmin_lim, xmax_lim)
            self.ax_xz.set_ylim(zmin_lim, zmax_lim)
            self.ax_yz.set_xlim(ymin_lim, ymax_lim)
            self.ax_yz.set_ylim(zmin_lim, zmax_lim)
        
        # Add finer grid to projections
        self.ax_xz.grid(True, linestyle='--', alpha=0.5, which='both')
        self.ax_yz.grid(True, linestyle='--', alpha=0.5, which='both')
        self.ax_xz.minorticks_on()
        self.ax_yz.minorticks_on()
        self.ax_xz.grid(which='minor', linestyle=':', alpha=0.2)
        self.ax_yz.grid(which='minor', linestyle=':', alpha=0.2)
        
        # Add background images if available
        self.update_background_images()
        
        #self.fig.tight_layout(rect=[0, 0, 1, 0.95])  # Make room for the overall title
    
    def clear_axes(self):
        """Clear the axes for redrawing"""
        self.ax_3d.clear()
        self.ax_xz.clear()
        self.ax_yz.clear()
        
        self.ax_3d.set_title('3D View')
        # Inside labels for 3D plot to save space
        self.ax_3d.set_xlabel('x', labelpad=-30)
        self.ax_3d.set_ylabel('y', labelpad=-30)
        self.ax_3d.set_zlabel('z', labelpad=-30)
        self.ax_3d._axis3don = True  # Enable the axes
        # After creating your plot and before plt.show()
        self.ax_3d.set_facecolor('none')  # Transparent background
        self.ax_3d.grid(True)  # Remove grid
        self.ax_3d.set_xticks([])  # Remove x-axis ticks
        self.ax_3d.set_yticks([])  # Remove y-axis ticks
        self.ax_3d.set_zticks([])  # Remove z-axis ticks (for 3D plots)
        #self.ax_3d.set_xlabel('')  # Remove x-axis label
        #self.ax_3d.set_ylabel('')  # Remove y-axis label
        #self.ax_3d.set_zlabel('')  # Remove z-axis label (for 3D plots)
        #self.ax_3d.axis('off')  # Turn off axis lines and labelself.ax_3d
        
        self.ax_3d.xaxis.pane.fill = False  # Remove x-pane fill
        self.ax_3d.yaxis.pane.fill = False  # Remove y-pane fill 
        self.ax_3d.zaxis.pane.fill = False  # Remove z-pane fill
        self.ax_3d.xaxis.pane.set_edgecolor('w')  # White edges for panes
        self.ax_3d.yaxis.pane.set_edgecolor('w')
        self.ax_3d.zaxis.pane.set_edgecolor('w')
        
        self.ax_xz.set_title('Projection 1')
        self.ax_xz.set_xlabel('x', labelpad=-13)
        self.ax_xz.set_ylabel('z', labelpad=-13)
        self.ax_xz.grid(True, linestyle='--', alpha=0.7)
        
        self.ax_yz.set_title('Projection 2')
        self.ax_yz.set_xlabel('y', labelpad=-13)
        #self.ax_yz.set_ylabel('z', labelpad=-10)
        self.ax_yz.grid(True, linestyle='--', alpha=0.7)
        

        ## cleaning the projection plots 
        # After creating your plot and before plt.show()
        self.ax_xz.set_facecolor('none')  # Transparent background
        self.ax_xz.grid(True)  # Remove grid
        self.ax_xz.set_xticks([])  # Remove x-axis ticks
        self.ax_xz.set_yticks([])  # Remove y-axis ticks
        #self.ax_xz.set_xlabel('')  # Remove x-axis label
        #self.ax_xz.set_ylabel('')  # Remove y-axis label
        #self.ax_xz.axis('off')  # Turn off axis lines and labelself.ax_3d
 
 
        self.ax_yz.set_facecolor('none')  # Transparent background
        self.ax_yz.grid(True)  # Remove grid
        self.ax_yz.set_xticks([])  # Remove x-axis ticks
        self.ax_yz.set_yticks([])  # Remove y-axis ticks
        #self.ax_yz.set_xlabel('')  # Remove x-axis label
        #self.ax_yz.set_ylabel('')  # Remove y-axis label
        #self.ax_yz.axis('off')  # Turn off axis lines and labelself.ax_3dyz
           # Clear stored elements
        self.joint_points = {}
        self.joint_connections = {}
        self.joint_labels = {}
        self.joint_scatter_plots = {'xz': {}, 'yz': {}, '3d': {}}
        self.xz_img_box = None
        self.yz_img_box = None
    
    def setup_interactions(self):
        """Set up interactive elements"""
        # Connect picker event
        self.fig.canvas.mpl_connect('pick_event', self.on_pick)
        
        # Connect mouse motion for dragging
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        
        # Connect mouse release
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        
        # Connect middle-click for image dragging
        self.fig.canvas.mpl_connect('button_press_event', self.on_button_press)
        
        # Connect double-click for loading images
        self.fig.canvas.mpl_connect('button_press_event', self.on_double_click)

        # In setup_interactions, add keyboard handlers
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)

        
    def on_key_press(self, event):
            if event.key == 'r':  # 'r' for reset
                self.reset_joints(None)
            elif event.key == 's':  # 's' for save
                self.save_to_json(None)
            elif event.key == 'h':  # 'h' for help
                self.show_help(None)
            elif event.key == 'escape':  # escape to deselect
                self.active_joint = None
                self.fig.canvas.draw()
    def on_double_click(self, event):
        """Handle double-click to load background images"""
        if event.dblclick:  # Check if it's a double-click
            if event.inaxes == self.ax_xz:
                self.load_xz_background_image_dialog(event)
            elif event.inaxes == self.ax_yz:
                self.load_yz_background_image_dialog(event)
    
    def on_button_press(self, event):
        """Handle button presses for image dragging and 3D joint movement"""
        if event.button != 2:  # Only handle middle button
            return
        
        # Handle image dragging
        if event.inaxes == self.ax_xz and self.xz_image is not None:
            self.dragging_image = 'xz'
            self.drag_start_pos = [event.xdata, event.ydata]
        elif event.inaxes == self.ax_yz and self.yz_image is not None:
            self.dragging_image = 'yz'
            self.drag_start_pos = [event.xdata, event.ydata]
    
    def on_pick(self, event):
        """Handle picking a joint"""
        # Determine which view the pick came from
        if event.artist in self.joint_scatter_plots['xz'].values():
            view = 'xz'
            ax = self.ax_xz
        elif event.artist in self.joint_scatter_plots['yz'].values():
            view = 'yz'
            ax = self.ax_yz
        elif event.artist in self.joint_scatter_plots['3d'].values():
            view = '3d'
            ax = self.ax_3d
        else:
            return

        # Reset previously selected joint if any
        if self.active_joint is not None:
            for v in ['xz', 'yz', '3d']:
                if self.active_joint in self.joint_scatter_plots[v]:
                    prev_scatter = self.joint_scatter_plots[v][self.active_joint]
                    prev_scatter.set_edgecolor('none')
                    prev_scatter.set_linewidth(0)
                    # Reset to original size based on confidence
                    confidence = self.smpl_landmarks['confidences'].get(self.active_joint, 0.0)
                    prev_scatter.set_sizes([50 + 20 * confidence])

        # Find which joint was picked
        for idx, scatter in self.joint_scatter_plots[view].items():
            if scatter == event.artist:
                # If we're clicking the same joint that's already active, don't do anything
                if self.active_joint == idx and self.active_view == view:
                    return

                self.active_joint = idx
                self.active_view = view

                # Get the base point size from confidence
                confidence = self.smpl_landmarks['confidences'].get(idx, 0.0)
                base_point_size = 50 + 20 * confidence

                # Highlight the active joint in all views
                for v in ['xz', 'yz', '3d']:
                    if idx in self.joint_scatter_plots[v]:
                        scatter = self.joint_scatter_plots[v][idx]
                        scatter.set_edgecolor('yellow')
                        scatter.set_linewidth(2)
                        # Use the original size - do not scale it
                        scatter.set_sizes([base_point_size])

                # Update status in title bar
                joint_name = self.smpl_keypoint_names.get(idx, f"Joint {idx}")
                self.fig.suptitle(f"Editing {joint_name} (ID: {idx}) in {view.upper()} view", fontsize=12)

                self.fig.canvas.draw_idle()
                break
    
    def on_motion(self, event):
        """Handle dragging a joint or image"""
        # Handle joint dragging
        if self.active_joint is not None and event.button == 1:  # Left button
            if event.inaxes not in [self.ax_xz, self.ax_yz, self.ax_3d]:
                return
            
            # Get the current coordinates
            idx = self.active_joint
            x, y, z = self.smpl_landmarks['points'][idx]
            
            # Update the appropriate coordinate based on which view is active
            if event.inaxes == self.ax_xz:
                x = event.xdata
                z = event.ydata
            elif event.inaxes == self.ax_yz:
                y = event.xdata
                z = event.ydata
            elif event.inaxes == self.ax_3d:
                # For 3D view, we need to handle this differently
                # This is a simplified approach - in actual 3D dragging,
                # we would need to project to a plane or use more complex 3D picking
                # Here we're just moving in the viewing plane
                x_old, y_old = self.ax_3d.transData.transform([(x, y)])[0]
                z_old = self.ax_3d.transData.transform([(x, y, z)])[0][2]
                
                x_new, y_new = event.x, event.y
                x_delta = (x_new - x_old) * 0.01  # Scale factor for sensitivity
                y_delta = (y_new - y_old) * 0.01
                
                # Get the current view orientation
                elev, azim = self.ax_3d.elev, self.ax_3d.azim
                azim_rad = np.radians(azim)
                
                # Adjust x, y coordinates based on view angle
                x += x_delta * np.cos(azim_rad) - y_delta * np.sin(azim_rad)
                y += x_delta * np.sin(azim_rad) + y_delta * np.cos(azim_rad)
            
            # Update the joint coordinates
            self.smpl_landmarks['points'][idx] = [x, y, z]
            
            # Update the stored point data
            self.joint_points[idx] = {'x': x, 'y': y, 'z': z}
            
            # Update the visualizations
            self.update_joint_visualization(idx)
        
        # Handle image dragging with middle button
        elif self.dragging_image is not None and event.button == 2:  # Middle button
            if event.inaxes not in [self.ax_xz, self.ax_yz]:
                return
            
            # Calculate the drag displacement
            dx = event.xdata - self.drag_start_pos[0]
            dy = event.ydata - self.drag_start_pos[1]
            
            # Update the appropriate image offset
            if self.dragging_image == 'xz':
                self.xz_img_offset[0] += dx
                self.xz_img_offset[1] += dy
                
                # Update sliders if visible
                if self.image_controls_visible:
                    self.xz_x_offset_slider.set_val(self.xz_img_offset[0])
                    self.xz_z_offset_slider.set_val(self.xz_img_offset[1])
                    self.schedule_control_hide()  # Reset hide timer on interaction
            
            elif self.dragging_image == 'yz':
                self.yz_img_offset[0] += dx
                self.yz_img_offset[1] += dy
                
                # Update sliders if visible
                if self.image_controls_visible:
                    self.yz_y_offset_slider.set_val(self.yz_img_offset[0])
                    self.yz_z_offset_slider.set_val(self.yz_img_offset[1])
                    self.schedule_control_hide()  # Reset hide timer on interaction
            
            # Update the drag start position
            self.drag_start_pos = [event.xdata, event.ydata]
            
            # Update the background images
            self.update_background_images()
    
    def on_release(self, event):
        """Handle releasing the mouse button"""
        if self.active_joint is not None:
            # Remove highlight from the active joint
            for view in ['xz', 'yz', '3d']:
                if self.active_joint in self.joint_scatter_plots[view]:
                    scatter = self.joint_scatter_plots[view][self.active_joint]
                    scatter.set_edgecolor('none')
                    scatter.set_linewidth(0)
            
            self.fig.canvas.draw_idle()
            
            # Reset active joint
            self.active_joint = None
            self.active_view = None
        
        # Reset image dragging state
        self.dragging_image = None
    
    def update_joint_visualization(self, idx):
        """Update the visualization for a specific joint"""
        x, y, z = self.smpl_landmarks['points'][idx]

        # Update the scatter plots
        if idx in self.joint_scatter_plots['3d']:
            self.joint_scatter_plots['3d'][idx]._offsets3d = ([x], [y], [z])

        if idx in self.joint_scatter_plots['xz']:
            self.joint_scatter_plots['xz'][idx].set_offsets(np.array([[x, z]]))

        if idx in self.joint_scatter_plots['yz']:
            self.joint_scatter_plots['yz'][idx].set_offsets(np.array([[y, z]]))

        # Update the text labels - more efficient approach
        if idx in self.joint_labels:
            # Remove and recreate text annotations only when needed
            # Remove existing annotations
            self.joint_labels[idx]['xz'].remove()
            self.joint_labels[idx]['yz'].remove()

            # Create fresh annotations at the correct positions
            new_xz_text = self.ax_xz.annotate(
                f'{idx}', (x, z), fontsize=9,
                xytext=(0, 0), textcoords='offset points',
                ha='center', va='center', color='white', weight='bold'
            )

            new_yz_text = self.ax_yz.annotate(
                f'{idx}', (y, z), fontsize=9,
                xytext=(0, 0), textcoords='offset points',
                ha='center', va='center', color='white', weight='bold'
            )

            # Update the stored references
            self.joint_labels[idx] = {'xz': new_xz_text, 'yz': new_yz_text}

        # Update the connections
        for (parent_idx, child_idx), connection in self.joint_connections.items():
            if parent_idx == idx or child_idx == idx:
                parent_point = self.smpl_landmarks['points'][parent_idx]
                child_point = self.smpl_landmarks['points'][child_idx]

                if '3d' in connection:
                    line_3d = connection['3d']
                    line_3d.set_data_3d(
                        [parent_point[0], child_point[0]],
                        [parent_point[1], child_point[1]],
                        [parent_point[2], child_point[2]]
                    )

                if 'xz' in connection:
                    xz_line = connection['xz']
                    xz_line.set_xdata([parent_point[0], child_point[0]])
                    xz_line.set_ydata([parent_point[2], child_point[2]])

                if 'yz' in connection:
                    yz_line = connection['yz']
                    yz_line.set_xdata([parent_point[1], child_point[1]])
                    yz_line.set_ydata([parent_point[2], child_point[2]])

        # Use blit for more efficient updates - only redraw what changed
        # This is a key optimization for smoother real-time interaction
        self.fig.canvas.draw_idle()

    def reset_joints(self, event):
        """Reset joints to original positions and clear background images"""
        # Reset joints (existing code)
        self.smpl_landmarks = copy.deepcopy(self.original_landmarks)
        self.extract_points()

        # Clear background images (new code)
        self.xz_image = None
        self.yz_image = None
        self.xz_image_path = None
        self.yz_image_path = None
        self.xz_img_box = None
        self.yz_img_box = None

        # Redraw everything
        self.plot_data()
        self.fig.canvas.draw_idle()

        # Optional: Show confirmation message
        print("Joint positions and background images have been reset")
    
    def save_to_json(self, event):
        """Save the current joint positions to a JSON file"""
        from tkinter import filedialog, Tk
        root = Tk()
        root.withdraw()  # Hide the root window
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Save Joint Positions"
        )
        
        if not file_path:
            return  # User cancelled
        
        # Create a simplified dictionary for JSON export
        joint_data = {}
        for idx, point in self.smpl_landmarks['points'].items():
            joint_name = self.smpl_keypoint_names.get(idx, f"joint_{idx}")
            joint_data[joint_name] = point
        
        try:
            with open(file_path, 'w') as f:
                json.dump(joint_data, f, indent=2)
            
            print(f"Saved joint positions to {file_path}")
            
            # Show confirmation in figure title
            original_title = self.fig.texts[0].get_text()
            self.fig.texts[0].set_text(f"Saved to {file_path}")
            self.fig.canvas.draw_idle()
            
            # Reset title after a delay
            import threading
            def reset_title():
                self.fig.texts[0].set_text(original_title)
                self.fig.canvas.draw_idle()
            
            threading.Timer(2.0, reset_title).start()
            
        except Exception as e:
            print(f"Error saving JSON: {e}")
    
    def done(self, event):
        """Finish editing and close the window"""
        # Cancel any active timer to prevent it from running after window closes
        if self.control_hide_timer is not None:
            self.control_hide_timer.cancel()
        
        plt.close(self.fig)
    
    def show_help(self, event):
        """Show help information"""
        help_text = """
        Interactive Joint Editor Help:
        
        Joint Controls:
        - Left-click on a joint to select it (in any view)
        - Drag to move the joint in the current view
        - Release to set the new position
        
        Rotation Controls:
        - Use 'Rot X+/X-', 'Rot Y+/Y-', 'Rot Z+/Z-' buttons to rotate all joints
        
        Background Image Controls:
        - Double-click on XZ or YZ view to load a background image
        - Middle-click and drag to move a background image
        - Use 'Image Controls' button to show/hide scaling and offset sliders
        - Sliders automatically hide after 5 seconds of inactivity
        
        Buttons:
        - Reset: Restore original joint positions
        - Save JSON: Save joint positions to a JSON file
        - Load XZ/YZ Image: Load background images for reference
        - Image Controls: Show/hide image adjustment controls
        - Done: Finish editing and return the modified joints
        - Help: Show this help information
        
        Note: Changes in one view automatically update in all views
        """
        
        from tkinter import messagebox, Tk
        root = Tk()
        root.withdraw()  # Hide the root window
        messagebox.showinfo("Joint Editor Help", help_text)
        root.destroy()
    
    def get_edited_landmarks(self):
        """Return the edited landmarks"""
        return self.smpl_landmarks
    
    def run(self):
        """Run the interactive editor"""
        plt.show(block=True)
        return self.get_edited_landmarks()




def create_smpl_dictionary(body_output):
    """
    Create a dictionary mapping joint names to their corresponding indices.
    """
    # Create a dictionary to store SMPL landmarks
    # # Create a dictionary for smpl_landmarks
    num_joints = 22
    joints = body_output.Jtr[0, :num_joints]
    joints = joints.cpu().detach().numpy()
    smpl_landmarks = {
        'points': {},  # Will contain 3D coordinates for each detected SMPL keypoint
        'indices': [],  # Will contain the indices of detected SMPL keypoints
        'confidences': {},  # Will contain confidence values for each SMPL keypoint
        'detection_status': {}  # Will record which keypoints were detected/derived
    }
    for i in range(len(joints)):
        smpl_landmarks['points'][i] = joints[i]
        smpl_landmarks['indices'].append(i)
        smpl_landmarks['confidences'][i] = 1
        smpl_landmarks['detection_status'][i] = 'direct'
             
    return smpl_landmarks
### main function we call from the outside


import numpy as np
import torch


def farthest_point_downsample(vertices, n_samples, return_indices=True):
    """
    Downsample vertices using farthest point sampling to preserve shape features.
    Works with both NumPy arrays and PyTorch tensors.
    
    Args:
        vertices: array or tensor of shape (N, 3) representing 3D points
        n_samples: number of vertices to sample
        return_indices: whether to return indices of the selected vertices
        
    Returns:
        downsampled_vertices: array or tensor of shape (n_samples, 3)
        indices: (optional) indices of the selected vertices in the original data
    """
    # Check input type and convert if needed
    is_torch = isinstance(vertices, torch.Tensor)
    if not is_torch:
        vertices_np = vertices
        vertices_torch = torch.from_numpy(vertices).float()
    else:
        vertices_torch = vertices
        vertices_np = vertices.detach().cpu().numpy()
    
    # Handle edge cases
    n_points = len(vertices)
    if n_samples >= n_points:
        if return_indices:
            return vertices, np.arange(n_points) if not is_torch else torch.arange(n_points)
        return vertices
    
    # Initialize with a random point
    indices = [np.random.randint(0, n_points)]
    farthest_pts = [vertices_np[indices[0]]]
    
    # Calculate distances using the right type
    if is_torch:
        # Create distance matrix - will be updated each iteration
        distances = torch.cdist(
            vertices_torch[indices].unsqueeze(0), 
            vertices_torch.unsqueeze(0)
        ).squeeze(0)
    else:
        # NumPy version
        distances = np.linalg.norm(vertices_np - vertices_np[indices[0]], axis=1)
    
    # Iteratively add the farthest point
    for _ in range(1, n_samples):
        # Find the farthest point from all selected points
        if is_torch:
            # Get minimum distance to any selected point
            min_distances, _ = torch.min(distances, dim=0)
            # Find the point with maximum minimum distance
            idx = torch.argmax(min_distances).item()
        else:
            idx = np.argmax(distances)
        
        indices.append(idx)
        farthest_pts.append(vertices_np[idx])
        
        # Update distances
        if is_torch:
            new_dists = torch.cdist(
                vertices_torch[idx].unsqueeze(0).unsqueeze(0),
                vertices_torch.unsqueeze(0)
            ).squeeze(0)
            distances = torch.min(distances, new_dists)
        else:
            new_dists = np.linalg.norm(vertices_np - vertices_np[idx], axis=1)
            distances = np.minimum(distances, new_dists)
    
    # Return results in the original format
    if is_torch:
        result_vertices = vertices_torch[indices]
        result_indices = torch.tensor(indices)
    else:
        result_vertices = vertices_np[indices]
        result_indices = np.array(indices)
    
    if return_indices:
        return result_vertices, result_indices
    return result_vertices

def edit_smpl_joints(point_cloud_vertices=None, downsampling=None, smpl_landmarks=None, xz_image_path=None, yz_image_path=None,
                   confidence_threshold=0.1, figsize=(16, 12)):
    """
    Launch the interactive joint editor and return the edited joint positions.
    
    Args:
        point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
        smpl_landmarks: Dictionary of SMPL landmarks
        xz_image_path: Optional path to background image for XZ projection (side view)
        yz_image_path: Optional path to background image for YZ projection (front view)
        confidence_threshold: Minimum confidence to display a landmark
        figsize: Figure size as tuple (width, height)
    
    Returns:
        Dictionary of edited SMPL landmarks
    """

    if point_cloud_vertices is not None:
        if downsampling is not None:
            point_cloud_vertices = farthest_point_downsample(point_cloud_vertices, downsampling)[0]
    
     
    editor = InteractiveJointEditor(
        point_cloud_vertices=point_cloud_vertices,
        smpl_landmarks=smpl_landmarks,
        xz_image_path=xz_image_path,
        yz_image_path=yz_image_path,
        confidence_threshold=confidence_threshold,
        figsize=figsize
    )
    
    edited_landmarks = editor.run()
    return edited_landmarks