# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Interactive Matplotlib joint editor for manual pose correction.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D
import json
import copy
from PIL import Image
import os
import subprocess
import sys
import threading
import gc
from utils_python.utils_window_sizing import get_adaptive_figure_size


def background_image_for_display(image, view):
    """Return the background image as it should appear in a projection view."""
    if view == 'xz':
        return image
    if view == 'yz':
        return image
    raise ValueError(f"Unknown background image view: {view}")


def xz_display_x_from_model_x(x, camera_facing_front=False):
    """Map model x to the displayed Front/XZ x coordinate."""
    return -x if camera_facing_front else x


def xz_model_x_from_display_x(x, camera_facing_front=False):
    """Map displayed Front/XZ x back to the stored model x coordinate."""
    return -x if camera_facing_front else x


def background_view_name(view):
    """Return the user-facing name for a projection background image."""
    if view == 'xz':
        return 'Front'
    if view == 'yz':
        return 'Side'
    raise ValueError(f"Unknown background image view: {view}")


class InteractiveJointEditor:
    """Interactive joint editor used before inverse-kinematics pose fitting."""


    def apply_modern_styling(self):
        """Apply modern styling to the interface with theme support"""

        # Theme-based color schemes
        if self.current_theme == 'dark':
            # Dark theme (current colors)
            self.colors = {
                'bg_primary': '#393939',      # Dark gray background
                'bg_secondary': '#2D2D2D',    # Darker gray for panels
                'accent': '#4285F4',          # Blue accent (Google blue)
                'accent_hover': '#5294FF',    # Lighter blue for hover
                'text_primary': '#FFFFFF',    # White text
                'text_secondary': '#CCCCCC',  # Light gray text
                'border': '#555555',          # Border color
                'success': '#4CAF50',         # Green for positive actions
                'warning': '#FF9800',         # Orange for warnings
                'danger': '#F44336'           # Red for destructive actions
            }
        else:  # light theme
            # Light theme (original matplotlib colors)
            self.colors = {
                'bg_primary': '#FFFFFF',      # White background
                'bg_secondary': '#F5F5F5',    # Light gray for panels
                'accent': '#1976D2',          # Darker blue accent
                'accent_hover': '#1565C0',    # Even darker blue for hover
                'text_primary': '#000000',    # Black text
                'text_secondary': '#666666',  # Dark gray text
                'border': '#CCCCCC',          # Light border color
                'success': '#388E3C',         # Darker green
                'warning': '#F57C00',         # Darker orange
                'danger': '#D32F2F'           # Darker red
            }

        # Set figure background
        self.fig.patch.set_facecolor(self.colors['bg_primary'])

        # Style the main plots
        for ax in [self.ax_xz, self.ax_yz, self.ax_3d]:
            ax.set_facecolor(self.colors['bg_secondary'])
            ax.tick_params(colors=self.colors['text_secondary'], labelsize=8)
            ax.xaxis.label.set_color(self.colors['text_primary'])
            ax.yaxis.label.set_color(self.colors['text_primary'])
            if hasattr(ax, 'zaxis'):
                ax.zaxis.label.set_color(self.colors['text_primary'])

            # Modern grid styling
            if self.current_theme == 'dark':
                ax.grid(True, linestyle='-', alpha=0.1, color=self.colors['text_secondary'])
            else:
                ax.grid(True, linestyle='--', alpha=0.7, color=self.colors['text_secondary'])
            ax.set_axisbelow(True)

            # Remove spines for cleaner look
            for spine in ax.spines.values():
                spine.set_color(self.colors['border'])
                spine.set_linewidth(0.5)

        # Style 3D plot specifically
        if hasattr(self.ax_3d, 'xaxis'):
            if self.current_theme == 'dark':
                self.ax_3d.xaxis.pane.fill = False
                self.ax_3d.yaxis.pane.fill = False 
                self.ax_3d.zaxis.pane.fill = False
                self.ax_3d.xaxis.pane.set_edgecolor(self.colors['border'])
                self.ax_3d.yaxis.pane.set_edgecolor(self.colors['border'])
                self.ax_3d.zaxis.pane.set_edgecolor(self.colors['border'])
                self.ax_3d.xaxis.pane.set_alpha(0.1)
                self.ax_3d.yaxis.pane.set_alpha(0.1)
                self.ax_3d.zaxis.pane.set_alpha(0.1)
            else:
                # Light theme - keep default 3D styling
                pass
    
    def setup_modern_joint_colors(self):
        """Set up modern color scheme for joints based on theme"""
        if self.current_theme == 'dark':
            self.body_colors_modern = {
                'torso': '#4285F4',       # Blue
                'left_leg': '#0F9D58',    # Green  
                'right_leg': '#00BCD4',   # Cyan
                'left_arm': '#EA4335',    # Red
                'right_arm': '#9C27B0',   # Purple
                'head': '#FF9800'         # Orange
            }
        else:  # light theme - use original colors
            self.body_colors_modern = {
                'torso': 'blue',       # Pelvis, spine, neck
                'left_leg': 'green',   # Left hip, knee, ankle, foot
                'right_leg': 'cyan',   # Right hip, knee, ankle, foot
                'left_arm': 'red',     # Left shoulder, elbow, wrist
                'right_arm': 'magenta',# Right shoulder, elbow, wrist
                'head': 'yellow'       # Head
            }
    def toggle_theme(self, event):
        """Toggle between dark and light themes"""
        # Get current theme index and switch to next one
        current_index = self.theme_cycle.index(self.current_theme)
        next_index = (current_index + 1) % len(self.theme_cycle)
        self.current_theme = self.theme_cycle[next_index]

        # Update the button label
        next_theme_index = (next_index + 1) % len(self.theme_cycle)
        next_theme = self.theme_cycle[next_theme_index]
        self.theme_btn.label.set_text(f'{next_theme.title()} Theme')

        # Reapply styling with new theme
        self.apply_modern_styling()
        self.setup_modern_titles()
        self.setup_modern_joint_colors()

        # Update status bar if it exists
        if hasattr(self, 'status_ax'):
            self.status_ax.set_facecolor(self.colors['bg_secondary'])
            if hasattr(self, 'status_text'):
                self.status_text.set_color(self.colors['text_secondary'])

        # Redraw everything with new theme
        self.plot_data()

        print(f"Switched to {self.current_theme} theme")

    def create_styled_button(self, ax_pos, label, callback, button_type='default'):
        """Create a professionally styled button"""

        # Color mapping for different button types
        button_colors = {
            'default': {'color': self.colors['bg_secondary'], 'hovercolor': self.colors['border']},
            'primary': {'color': self.colors['accent'], 'hovercolor': self.colors['accent_hover']},
            'success': {'color': self.colors['success'], 'hovercolor': '#45A049'},
            'warning': {'color': self.colors['warning'], 'hovercolor': '#E68900'},
            'danger': {'color': self.colors['danger'], 'hovercolor': '#D32F2F'}
        }

        ax = plt.axes(ax_pos)
        ax.set_facecolor(self.colors['bg_primary'])

        btn = Button(ax, label, 
                    color=button_colors[button_type]['color'],
                    hovercolor=button_colors[button_type]['hovercolor'])

        # Style button text
        btn.label.set_color(self.colors['text_primary'])
        btn.label.set_fontsize(8)
        btn.label.set_weight('normal')

        # Connect callback
        btn.on_clicked(callback)

        return btn, ax



    def setup_modern_titles(self):
        """Set up modern, clean titles and labels"""

        # Main title with modern styling
        self.fig.suptitle('Interactive Joint Editor', 
                         fontsize=14, fontweight='300', 
                         color=self.colors['text_primary'],
                         y=0.95)

        # Clean subplot titles
        title_style = {'fontsize': 10, 'fontweight': '300', 
                       'color': self.colors['text_primary'], 'pad': 10}

        self.ax_xz.set_title('Side View (XZ)', **title_style)
        self.ax_yz.set_title('Front View (YZ)', **title_style)
        self.ax_3d.set_title('3D View', **title_style)

        # Clean axis labels
        label_style = {'fontsize': 9, 'color': self.colors['text_secondary']}

        self.ax_xz.set_xlabel('X', **label_style)
        self.ax_xz.set_ylabel('Z', **label_style)
        self.ax_yz.set_xlabel('Y', **label_style)
        self.ax_yz.set_ylabel('Z', **label_style)
        self.ax_3d.set_xlabel('X', **label_style)
        self.ax_3d.set_ylabel('Y', **label_style)
        self.ax_3d.set_zlabel('Z', **label_style)

    def plot_professional_joints(self):
        """Plot joints with modern, professional styling"""
        
        # Enhanced color scheme for body parts
        self.body_colors_modern = {
            'torso': '#4285F4',       # Blue
            'left_leg': '#0F9D58',    # Green  
            'right_leg': '#00BCD4',   # Cyan
            'left_arm': '#EA4335',    # Red
            'right_arm': '#9C27B0',   # Purple
            'head': '#FF9800'         # Orange
        }
        
        # Plot with enhanced styling in your plot_data method
        for i, idx in enumerate(self.detected_indices):
            x, y, z = self.smpl_landmarks['points'][idx]
            confidence = self.smpl_landmarks['confidences'].get(idx, 0.0)
            
            # Modern point styling
            point_color = self.body_colors_modern.get(self.body_part_map.get(idx, 'torso'))
            point_size = 60 + 30 * confidence  # Slightly larger
            
            # Add subtle glow effect with double plotting
            glow_size = point_size + 20
            
            # 3D view with glow
            self.ax_3d.scatter(x, y, z, c=point_color, s=glow_size, alpha=0.3, edgecolors='none')
            scatter_3d = self.ax_3d.scatter(x, y, z, c=point_color, s=point_size, 
                                           alpha=0.9, edgecolors='white', linewidths=0.5,
                                           picker=True, pickradius=5)
        
        # Similar for other views...

    ### init and other main functions start below.       
    def __init__(self, point_cloud_vertices=None, smpl_landmarks=None, 
                 xz_image_path=None, yz_image_path=None,
                 confidence_threshold=0.1, figsize=None):
        """
        Interactive editor for SMPL joint landmarks with optional background images.
        
        Args:
            point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
            smpl_landmarks: Dictionary of SMPL landmarks
            xz_image_path: Optional path to front background image for XZ projection
            yz_image_path: Optional path to side background image for YZ projection
            confidence_threshold: Minimum confidence to display a landmark
            figsize: Figure size as tuple (width, height)
        """
        self.point_cloud_vertices = point_cloud_vertices
        self.original_landmarks = copy.deepcopy(smpl_landmarks)
        self.smpl_landmarks = copy.deepcopy(smpl_landmarks)
        self.confidence_threshold = confidence_threshold
        self.figsize = figsize if figsize is not None else get_adaptive_figure_size()
        self.xz_image_path = xz_image_path
        self.yz_image_path = yz_image_path

        # ── Point-cloud lateral colour scheme (change here to update everywhere) ──
        # x < x_centroid  →  PC_COLOR_NEG  (teal-cyan)
        # x ≥ x_centroid  →  PC_COLOR_POS  (warm brown)
        self.PC_COLOR_NEG = '#1AAFBC'
        self.PC_COLOR_POS = '#80634C'
        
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
        

        # Theme settings
        self.current_theme = 'dark'  # Default to dark theme
        self.theme_cycle = ['dark', 'light']  # Available themes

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
                print(f"Loaded Front background image: {self.xz_image_path}")
            except Exception as e:
                print(f"Error loading Front image: {e}")
                self.xz_image = None
        
        if self.yz_image_path and os.path.exists(self.yz_image_path):
            try:
                self.yz_image = plt.imread(self.yz_image_path)
                print(f"Loaded Side background image: {self.yz_image_path}")
            except Exception as e:
                print(f"Error loading Side image: {e}")
                self.yz_image = None
    def create_status_bar(self):
        """Create a professional status bar"""

        # Create status bar at the bottom
        self.status_ax = plt.axes([0.02, 0.005, 0.96, 0.03])
        self.status_ax.set_facecolor(self.colors['bg_secondary'])
        self.status_ax.set_xlim(0, 1)
        self.status_ax.set_ylim(0, 1)
        self.status_ax.axis('off')

        # Status text
        self.status_text = self.status_ax.text(0.02, 0.5, 'Ready', 
                                              fontsize=9, color=self.colors['text_secondary'],
                                          verticalalignment='center')

    def update_status(self, message):
        """Update status bar message"""
        if hasattr(self, 'status_text'):
            self.status_text.set_text(message)
            self.fig.canvas.draw_idle()
    def setup_figure(self):
        """Create the figure and its components"""
        
        self.fig = plt.figure(figsize=self.figsize)

        # Create a grid with 3 plots side by side (XZ, YZ, and 3D view) and space for buttons
         
        gs = gridspec.GridSpec(2, 3, height_ratios=[6, 1.5], width_ratios=[1,1,1])  # Changed from [7, 1] to [6, 1.5]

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
        # box_aspect is set dynamically in _apply_axis_limits() based on data extents
        
        # ADD THIS BLOCK HERE - Apply modern styling
        self.apply_modern_styling()
        self.setup_modern_titles()
        # Create a toolbar area for buttons (make it taller for two rows)
        self.toolbar_ax = self.fig.add_subplot(gs[1, :])
        self.toolbar_ax.axis('off')

        # Create buttons with smaller size
        button_width = 0.055
        button_height = 0.04  # Slightly smaller height to fit two rows
        button_gap = 0.008
        button_start = 0.05
        row_gap = 0.05  # Gap between rows

        # First row Y positions
        row1_y = 0.08
        row2_y = 0.02

        # CREATE STYLED BUTTONS - Replace all the individual button creation
        # Reset button
        self.reset_btn, self.reset_btn_ax = self.create_styled_button(
            [button_start, row1_y, button_width, button_height], 
            'Reset', self.reset_joints, 'warning'
        )
        # Theme toggle button (ADD THIS - positioned below Reset button)
        # Theme toggle button (NEW - add this right after reset button)
        self.theme_btn, self.theme_btn_ax = self.create_styled_button(
            [button_start, row2_y, button_width, button_height], 
            'Light Theme', self.toggle_theme, 'default'
        )

        # Load Front image button
        self.load_xz_img_btn, self.load_xz_img_btn_ax = self.create_styled_button(
            [button_start + (button_width + button_gap), row1_y, button_width, button_height],
            'Load Front', self.load_xz_background_image_dialog, 'default'
        )

        # Load Side image button
        self.load_yz_img_btn, self.load_yz_img_btn_ax = self.create_styled_button(
            [button_start + 2*(button_width + button_gap), row1_y, button_width, button_height],
            'Load Side', self.load_yz_background_image_dialog, 'default'
        )

        # Image controls button
        self.img_ctrl_btn, self.img_ctrl_btn_ax = self.create_styled_button(
            [button_start + 3*(button_width + button_gap), row1_y, button_width, button_height],
            'Img Ctrl', self.toggle_image_controls, 'default'
        )

        # FIRST ROW - ROTATION BUTTONS
        self.rot_x_plus_btn, self.rot_x_plus_btn_ax = self.create_styled_button(
            [button_start + 4*(button_width + button_gap), row1_y, button_width, button_height],
            'Rot x+', lambda event: self.rotate_joints(axis='x', angle=10), 'primary'
        )

        self.rot_x_minus_btn, self.rot_x_minus_btn_ax = self.create_styled_button(
            [button_start + 5*(button_width + button_gap), row1_y, button_width, button_height],
            'Rot x-', lambda event: self.rotate_joints(axis='x', angle=-10), 'primary'
        )

        self.rot_y_plus_btn, self.rot_y_plus_btn_ax = self.create_styled_button(
            [button_start + 6*(button_width + button_gap), row1_y, button_width, button_height],
            'Rot y+', lambda event: self.rotate_joints(axis='y', angle=10), 'primary'
        )

        self.rot_y_minus_btn, self.rot_y_minus_btn_ax = self.create_styled_button(
            [button_start + 7*(button_width + button_gap), row1_y, button_width, button_height],
            'Rot y-', lambda event: self.rotate_joints(axis='y', angle=-10), 'primary'
        )

        self.rot_z_plus_btn, self.rot_z_plus_btn_ax = self.create_styled_button(
            [button_start + 8*(button_width + button_gap), row1_y, button_width, button_height],
            'Rot z+', lambda event: self.rotate_joints(axis='z', angle=10), 'primary'
        )

        self.rot_z_minus_btn, self.rot_z_minus_btn_ax = self.create_styled_button(
            [button_start + 9*(button_width + button_gap), row1_y, button_width, button_height],
            'Rot z-', lambda event: self.rotate_joints(axis='z', angle=-10), 'primary'
        )

        # Done button (top row, right side)
        self.done_btn, self.done_btn_ax = self.create_styled_button(
            [button_start + 10*(button_width + button_gap), row1_y, button_width, button_height],
            'Done', self.done, 'success'
        )

        # Help button (top row, far right)
        self.help_btn, self.help_btn_ax = self.create_styled_button(
            [button_start + 11*(button_width + button_gap), row1_y, button_width, button_height],
            'Help', self.show_help, 'default'
        )

        # SECOND ROW - TRANSLATION BUTTONS
        self.trans_x_plus_btn, self.trans_x_plus_btn_ax = self.create_styled_button(
            [button_start + 4*(button_width + button_gap), row2_y, button_width, button_height],
            'Tran x+', lambda event: self.translate_joints(axis='x', distance=0.02), 'primary'
        )

        self.trans_x_minus_btn, self.trans_x_minus_btn_ax = self.create_styled_button(
            [button_start + 5*(button_width + button_gap), row2_y, button_width, button_height],
            'Tran x-', lambda event: self.translate_joints(axis='x', distance=-0.02), 'primary'
        )

        self.trans_y_plus_btn, self.trans_y_plus_btn_ax = self.create_styled_button(
            [button_start + 6*(button_width + button_gap), row2_y, button_width, button_height],
            'Tran y+', lambda event: self.translate_joints(axis='y', distance=0.02), 'primary'
        )

        self.trans_y_minus_btn, self.trans_y_minus_btn_ax = self.create_styled_button(
            [button_start + 7*(button_width + button_gap), row2_y, button_width, button_height],
            'Tran y-', lambda event: self.translate_joints(axis='y', distance=-0.02), 'primary'
        )

        self.trans_z_plus_btn, self.trans_z_plus_btn_ax = self.create_styled_button(
            [button_start + 8*(button_width + button_gap), row2_y, button_width, button_height],
            'Tran z+', lambda event: self.translate_joints(axis='z', distance=0.02), 'primary'
        )

        self.trans_z_minus_btn, self.trans_z_minus_btn_ax = self.create_styled_button(
            [button_start + 9*(button_width + button_gap), row2_y, button_width, button_height],
            'Tran z-', lambda event: self.translate_joints(axis='z', distance=-0.02), 'primary'
        )
        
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
        self.plot_data()
        self.setup_interactions()

        #  Create status bar
        self.create_status_bar()
    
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

    def _ask_image_path(self, title):
        """Open a foreground image-file dialog and return the selected path."""
        if sys.platform == 'darwin':
            image_path = self._ask_image_path_macos(title)
            if image_path:
                return image_path

        return self._ask_image_path_tk(title)

    def _ask_image_path_macos(self, title):
        """Open the native macOS file dialog."""
        script = (
            f'set imageFile to choose file with prompt "{title}" '
            'of type {"public.image"}\n'
            'POSIX path of imageFile'
        )
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception as e:
            print(f"Error opening macOS image file dialog: {e}")
            return None

        if result.returncode != 0:
            if "User canceled" not in result.stderr:
                print(f"Error opening macOS image file dialog: {result.stderr.strip()}")
            return None

        return result.stdout.strip() or None

    def _ask_image_path_tk(self, title):
        """Open a Tk image-file dialog."""
        try:
            from tkinter import filedialog, Tk, TclError
        except Exception as e:
            print(f"Error opening image file dialog: {e}")
            return None

        root = None
        try:
            root = Tk()
            root.withdraw()
            root.update_idletasks()
            try:
                root.attributes('-topmost', True)
                root.lift()
                root.focus_force()
            except TclError:
                pass

            return filedialog.askopenfilename(
                parent=root,
                title=title,
                filetypes=[
                    ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                    ("PNG files", "*.png"),
                    ("JPEG files", "*.jpg *.jpeg"),
                    ("BMP files", "*.bmp"),
                    ("TIFF files", "*.tif *.tiff"),
                    ("All files", "*.*"),
                ],
            )
        except Exception as e:
            print(f"Error opening image file dialog: {e}")
            return None
        finally:
            if root is not None:
                try:
                    root.destroy()
                except Exception:
                    pass

    def _load_background_image_from_dialog(self, view):
        """Load a background image for the requested projection view."""
        view_name = background_view_name(view)
        title = f"Select {view_name} Background Image"

        self.update_status(f"Opening {view_name} image file dialog...")
        image_path = self._ask_image_path(title)
        if not image_path:
            self.update_status("Image load cancelled")
            return

        try:
            image = plt.imread(image_path)
        except Exception as e:
            print(f"Error loading {view_name} image: {e}")
            self.update_status(f"Error loading {view_name} image")
            if view == 'xz':
                self.xz_image = None
            else:
                self.yz_image = None
            return

        if view == 'xz':
            self.xz_image_path = image_path
            self.xz_image = image
        else:
            self.yz_image_path = image_path
            self.yz_image = image

        print(f"Loaded {view_name} background image: {image_path}")
        self.update_status(f"Loaded {view_name} background image")
        self.plot_data()

    def _has_background_image(self):
        """Return True when any projection has a loaded reference image."""
        return self.xz_image is not None or self.yz_image is not None

    def _camera_facing_front_mode(self):
        """Return True when the Front/XZ view should use camera-facing x display."""
        return self.xz_image is not None

    def _xz_display_x(self, x):
        """Convert stored model x to displayed Front/XZ x."""
        return xz_display_x_from_model_x(x, self._camera_facing_front_mode())

    def _xz_model_x(self, x):
        """Convert displayed Front/XZ x to stored model x."""
        return xz_model_x_from_display_x(x, self._camera_facing_front_mode())

    def _xz_display_xlim(self, xmin, xmax):
        """Return Front/XZ x limits in display coordinates."""
        x0 = self._xz_display_x(xmin)
        x1 = self._xz_display_x(xmax)
        return min(x0, x1), max(x0, x1)

    def _image_extent_for_axis(self, ax, scale, offset):
        """Return an image extent that fills the current projection window."""
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        x_center = np.mean(xlim) + offset[0]
        y_center = np.mean(ylim) + offset[1]
        width = abs(xlim[1] - xlim[0]) * scale
        height = abs(ylim[1] - ylim[0]) * scale
        return [
            x_center - width / 2,
            x_center + width / 2,
            y_center - height / 2,
            y_center + height / 2,
        ]
    
    def load_xz_background_image_dialog(self, event):
        """Open file dialog to load XZ background image"""
        self._load_background_image_from_dialog('xz')
    
    def load_yz_background_image_dialog(self, event):
        """Open file dialog to load YZ background image"""
        self._load_background_image_from_dialog('yz')
    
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
            xlim = self.ax_xz.get_xlim()
            ylim = self.ax_xz.get_ylim()
            extent = self._image_extent_for_axis(
                self.ax_xz, self.xz_img_scale, self.xz_img_offset
            )
            self.xz_img_box = self.ax_xz.imshow(
                background_image_for_display(self.xz_image, 'xz'),
                extent=extent,
                origin='upper',
                zorder=0
            )
            self.ax_xz.set_xlim(xlim)
            self.ax_xz.set_ylim(ylim)
        
        # Add YZ image if available
        if self.yz_image is not None:
            xlim = self.ax_yz.get_xlim()
            ylim = self.ax_yz.get_ylim()
            extent = self._image_extent_for_axis(
                self.ax_yz, self.yz_img_scale, self.yz_img_offset
            )
            self.yz_img_box = self.ax_yz.imshow(
                background_image_for_display(self.yz_image, 'yz'),
                extent=extent,
                origin='upper',
                zorder=0
            )
            self.ax_yz.set_xlim(xlim)
            self.ax_yz.set_ylim(ylim)
        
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

    def translate_joints(self, axis='x', distance=0.1):
        """Translate all joints along the specified axis by the given distance"""

        # Create translation vector
        translation = np.zeros(3)
        if axis == 'x':
            translation[0] = distance
        elif axis == 'y':
            translation[1] = distance
        elif axis == 'z':
            translation[2] = distance

        # Apply translation to each joint
        for idx, point in self.smpl_landmarks['points'].items():
            # Apply translation
            new_point = np.array(point) + translation

            # Update joint position
            self.smpl_landmarks['points'][idx] = new_point.tolist()

        # Update the visualization
        self.extract_points()
        self.plot_data()
        ## for plotting boundaries 

    def _compute_axis_limits(self, margin_x=0.15, margin_y=0.15, margin_z=0.15):
        """
        Compute axis limits that contain both the point cloud and all joint positions.
        Returns (xmin, xmax, ymin, ymax, zmin, zmax) with margin applied.
        """
        all_pts = []

        # Include point cloud
        if self.point_cloud_vertices is not None and len(self.point_cloud_vertices) > 0:
            all_pts.append(self.point_cloud_vertices)

        # Include joint positions
        if len(self.points_array) > 0:
            all_pts.append(self.points_array)

        if not all_pts:
            return -1.5, 0.5, -1.5, 0.5, -0.1, 2.0  # safe fallback

        combined = np.vstack(all_pts)
        xmin, ymin, zmin = combined.min(axis=0) - np.array([margin_x, margin_y, margin_z])
        xmax, ymax, zmax = combined.max(axis=0) + np.array([margin_x, margin_y, margin_z])
        return xmin, xmax, ymin, ymax, zmin, zmax

    def _apply_axis_limits(self):
        """Apply dynamically computed axis limits to all three views.

        For the 3D view we set the box aspect proportional to the actual data
        extents (e.g. a tall human body gets a tall box) so the body fills the
        subplot cell instead of being squished into a tiny cube.
        """
        xmin, xmax, ymin, ymax, zmin, zmax = self._compute_axis_limits()

        x_span = xmax - xmin
        y_span = ymax - ymin
        z_span = zmax - zmin

        # --- 3D limits: use tight data limits ---
        self.ax_3d.set_xlim(xmin, xmax)
        self.ax_3d.set_ylim(ymin, ymax)
        self.ax_3d.set_zlim(zmin, zmax)

        # Shape the 3D box to match the data proportions so the body fills the
        # subplot rather than being a tiny dot inside a large cube.
        # Normalize so the largest span = 1; others scale accordingly.
        max_span = max(x_span, y_span, z_span) or 1.0
        self.ax_3d.set_box_aspect([x_span / max_span,
                                   y_span / max_span,
                                   z_span / max_span])

        # --- 2D projection limits (tight to actual data) ---
        # XZ view: x on horizontal, z on vertical
        xz_xmin, xz_xmax = self._xz_display_xlim(xmin, xmax)
        self.ax_xz.set_xlim(xz_xmin, xz_xmax)
        self.ax_xz.set_ylim(zmin, zmax)

        # YZ view: y on horizontal, z on vertical
        self.ax_yz.set_xlim(ymin, ymax)
        self.ax_yz.set_ylim(zmin, zmax)

    def plot_data(self):
        """Plot all data on the figure"""
        self.clear_axes()
        
        # Plot point cloud — colour by sign of (x - x_centroid) so the split
        # always divides the body into its two lateral halves regardless of where
        # the scan sits in world space.
        #   x < x_centroid  →  #1AAFBC  teal-cyan
        #   x ≥ x_centroid  →  #80634C  warm brown
        if (
            not self._has_background_image()
            and self.point_cloud_vertices is not None
            and len(self.point_cloud_vertices) > 0
        ):
            x_centroid = self.point_cloud_vertices[:, 0].mean()
            neg_mask = self.point_cloud_vertices[:, 0] < x_centroid
            pos_mask = ~neg_mask

            for _mask, _col in [(neg_mask, self.PC_COLOR_NEG), (pos_mask, self.PC_COLOR_POS)]:
                if not _mask.any():
                    continue
                pts = self.point_cloud_vertices[_mask]

                # 3D view
                self.ax_3d.scatter(
                    pts[:, 0], pts[:, 1], pts[:, 2],
                    color=_col, alpha=0.7, s=2
                )
                # XZ projection
                self.ax_xz.scatter(
                    pts[:, 0], pts[:, 2],
                    color=_col, alpha=0.7, s=2
                )
                # YZ projection
                self.ax_yz.scatter(
                    pts[:, 1], pts[:, 2],
                    color=_col, alpha=0.7, s=2
                )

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
                    if hasattr(self, 'body_colors_modern'):
                        line_color = self.body_colors_modern.get(self.body_part_map.get(child_idx, 'torso'))
                    else:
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
                        [self._xz_display_x(parent_point[0]), self._xz_display_x(child_point[0])],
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
        
        for i, idx in enumerate(self.detected_indices):
            x, y, z = self.smpl_landmarks['points'][idx]
            confidence = self.smpl_landmarks['confidences'].get(idx, 0.0)
            
            # Use modern colors if available, fallback to original
            if hasattr(self, 'body_colors_modern'):
                point_color = self.body_colors_modern.get(self.body_part_map.get(idx, 'torso'))
            else:
                point_color = self.body_colors.get(self.body_part_map.get(idx, 'torso'))
            
            # Enhanced point sizing
            point_size = 60 + 30 * confidence  # Slightly larger than before
            glow_size = point_size + 20
            
            # 3D view with subtle glow effect
            # Glow layer (larger, more transparent)
            self.ax_3d.scatter(x, y, z, c=point_color, s=glow_size, alpha=0.3, edgecolors='none')
            # Main point
            scatter_3d = self.ax_3d.scatter(
                x, y, z, c=point_color, s=point_size,
                alpha=0.9, edgecolors='white', linewidths=0.5,
                picker=True, pickradius=5
            )
            self.joint_scatter_plots['3d'][idx] = scatter_3d
            
            # Add label in 3D view
            self.ax_3d.text(x, y, z, f'{idx}', fontsize=9, color="white", weight='bold')

            
            # XZ projection with glow
            x_display = self._xz_display_x(x)
            self.ax_xz.scatter(x_display, z, c=point_color, s=glow_size, alpha=0.3, edgecolors='none')
            xz_scatter = self.ax_xz.scatter(
                x_display, z, c=point_color, s=point_size,
                alpha=0.9, edgecolors='white', linewidths=0.5,
                picker=True, pickradius=5
            )
            self.joint_scatter_plots['xz'][idx] = xz_scatter
            
            # YZ projection with glow
            self.ax_yz.scatter(y, z, c=point_color, s=glow_size, alpha=0.3, edgecolors='none')
            yz_scatter = self.ax_yz.scatter(
                y, z, c=point_color, s=point_size,
                alpha=0.9, edgecolors='white', linewidths=0.5,
                picker=True, pickradius=5
            )
            self.joint_scatter_plots['yz'][idx] = yz_scatter
            
            # Add labels to projections
            # And also update the annotation colors:
            # xz_text = self.ax_xz.annotate(
            #     f'{idx}', (x, z), fontsize=9,
            #     xytext=(0, 0), textcoords='offset points',
            #     ha='center', va='center', color=self.get_text_color_for_theme(), weight='bold'
            # )
            
            # yz_text = self.ax_yz.annotate(
            #     f'{idx}', (y, z), fontsize=9,
            #     xytext=(0, 0), textcoords='offset points',
            #     ha='center', va='center', color=self.get_text_color_for_theme(), weight='bold'
            # )
            xz_text = self.ax_xz.annotate(
                f'{idx}', (x_display, z), fontsize=9,
                xytext=(0, 0), textcoords='offset points',
                ha='center', va='center', color="white", weight='bold'
            )
            
            yz_text = self.ax_yz.annotate(
                f'{idx}', (y, z), fontsize=9,
                xytext=(0, 0), textcoords='offset points',
                ha='center', va='center', color="white", weight='bold'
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
            self._apply_axis_limits()
        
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
        # Translation shortcuts with finer control
        elif event.key == 'x':
            self.translate_joints(axis='x', distance=0.02)
        elif event.key == 'shift+x':
            self.translate_joints(axis='x', distance=-0.02)
        elif event.key == 'y':
            self.translate_joints(axis='y', distance=0.02)
        elif event.key == 'shift+y':
            self.translate_joints(axis='y', distance=-0.02)
        elif event.key == 'z':
            self.translate_joints(axis='z', distance=0.02)
        elif event.key == 'shift+z':
            self.translate_joints(axis='z', distance=-0.02)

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
                x = self._xz_model_x(event.xdata)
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

        # Get confidence and colors for this joint
        confidence = self.smpl_landmarks['confidences'].get(idx, 0.0)
        if hasattr(self, 'body_colors_modern'):
            point_color = self.body_colors_modern.get(self.body_part_map.get(idx, 'torso'))
        else:
            point_color = self.body_colors.get(self.body_part_map.get(idx, 'torso'))

        point_size = 60 + 30 * confidence
        glow_size = point_size + 20

        # IMPORTANT: We need to clear the axis and redraw everything because
        # matplotlib scatter plots with glow effects are difficult to update individually
        # This is the most reliable way to handle the glow effects

        # Store the current joint being dragged
        dragged_joint = idx

        # Clear all axes and redraw everything
        self.clear_axes()

        # Plot point cloud — same centroid-relative x colour scheme as plot_data()
        #   x < x_centroid  →  self.PC_COLOR_NEG  (teal-cyan)
        #   x ≥ x_centroid  →  self.PC_COLOR_POS  (warm brown)
        if (
            not self._has_background_image()
            and self.point_cloud_vertices is not None
            and len(self.point_cloud_vertices) > 0
        ):
            x_centroid = self.point_cloud_vertices[:, 0].mean()
            neg_mask = self.point_cloud_vertices[:, 0] < x_centroid
            pos_mask = ~neg_mask

            for _mask, _col in [(neg_mask, self.PC_COLOR_NEG), (pos_mask, self.PC_COLOR_POS)]:
                if not _mask.any():
                    continue
                pts = self.point_cloud_vertices[_mask]
                self.ax_3d.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                                   color=_col, alpha=0.7, s=2)
                self.ax_xz.scatter(pts[:, 0], pts[:, 2],
                                   color=_col, alpha=0.7, s=2)
                self.ax_yz.scatter(pts[:, 1], pts[:, 2],
                                   color=_col, alpha=0.7, s=2)

        # Redraw all connections
        for child_idx in range(len(self.kinematic_tree)):
            parent_idx = self.kinematic_tree[child_idx]

            if parent_idx == -1:
                continue
            
            if parent_idx in self.smpl_landmarks['points'] and child_idx in self.smpl_landmarks['points']:
                parent_conf = self.smpl_landmarks['confidences'].get(parent_idx, 0.0)
                child_conf = self.smpl_landmarks['confidences'].get(child_idx, 0.0)

                if parent_conf >= self.confidence_threshold and child_conf >= self.confidence_threshold:
                    parent_point = self.smpl_landmarks['points'][parent_idx]
                    child_point = self.smpl_landmarks['points'][child_idx]

                    if hasattr(self, 'body_colors_modern'):
                        line_color = self.body_colors_modern.get(self.body_part_map.get(child_idx, 'torso'))
                    else:
                        line_color = self.body_colors.get(self.body_part_map.get(child_idx, 'torso'))

                    # Draw lines
                    line_3d, = self.ax_3d.plot(
                        [parent_point[0], child_point[0]],
                        [parent_point[1], child_point[1]],
                        [parent_point[2], child_point[2]],
                        c=line_color, linewidth=2, alpha=0.8
                    )

                    xz_line, = self.ax_xz.plot(
                        [self._xz_display_x(parent_point[0]), self._xz_display_x(child_point[0])],
                        [parent_point[2], child_point[2]],
                        c=line_color, linewidth=2, alpha=0.8
                    )

                    yz_line, = self.ax_yz.plot(
                        [parent_point[1], child_point[1]],
                        [parent_point[2], child_point[2]],
                        c=line_color, linewidth=2, alpha=0.8
                    )

                    connection_key = (parent_idx, child_idx)
                    self.joint_connections[connection_key] = {
                        '3d': line_3d,
                        'xz': xz_line,
                        'yz': yz_line
                    }

        # Redraw all joints
        for i, joint_idx in enumerate(self.detected_indices):
            joint_x, joint_y, joint_z = self.smpl_landmarks['points'][joint_idx]
            joint_confidence = self.smpl_landmarks['confidences'].get(joint_idx, 0.0)

            if hasattr(self, 'body_colors_modern'):
                joint_color = self.body_colors_modern.get(self.body_part_map.get(joint_idx, 'torso'))
            else:
                joint_color = self.body_colors.get(self.body_part_map.get(joint_idx, 'torso'))

            joint_size = 60 + 30 * joint_confidence
            joint_glow_size = joint_size + 20

            # 3D view with glow
            self.ax_3d.scatter(joint_x, joint_y, joint_z, c=joint_color, s=joint_glow_size, alpha=0.3, edgecolors='none')
            scatter_3d = self.ax_3d.scatter(
                joint_x, joint_y, joint_z, c=joint_color, s=joint_size,
                alpha=0.9, edgecolors='white', linewidths=0.5,
                picker=True, pickradius=5
            )
            self.joint_scatter_plots['3d'][joint_idx] = scatter_3d

            # Add label in 3D view
            self.ax_3d.text(joint_x, joint_y, joint_z, f'{joint_idx}', fontsize=9, color='white', weight='bold')

            # XZ projection with glow
            joint_x_display = self._xz_display_x(joint_x)
            self.ax_xz.scatter(joint_x_display, joint_z, c=joint_color, s=joint_glow_size, alpha=0.3, edgecolors='none')
            xz_scatter = self.ax_xz.scatter(
                joint_x_display, joint_z, c=joint_color, s=joint_size,
                alpha=0.9, edgecolors='white', linewidths=0.5,
                picker=True, pickradius=5
            )
            self.joint_scatter_plots['xz'][joint_idx] = xz_scatter

            # YZ projection with glow
            self.ax_yz.scatter(joint_y, joint_z, c=joint_color, s=joint_glow_size, alpha=0.3, edgecolors='none')
            yz_scatter = self.ax_yz.scatter(
                joint_y, joint_z, c=joint_color, s=joint_size,
                alpha=0.9, edgecolors='white', linewidths=0.5,
                picker=True, pickradius=5
            )
            self.joint_scatter_plots['yz'][joint_idx] = yz_scatter

            # Add labels to projections
            xz_text = self.ax_xz.annotate(
                f'{joint_idx}', (joint_x_display, joint_z), fontsize=9,
                xytext=(0, 0), textcoords='offset points',
                ha='center', va='center', color='white', weight='bold'
            )

            yz_text = self.ax_yz.annotate(
                f'{joint_idx}', (joint_y, joint_z), fontsize=9,
                xytext=(0, 0), textcoords='offset points',
                ha='center', va='center', color='white', weight='bold'
            )

            # Store points and labels
            self.joint_points[joint_idx] = {'x': joint_x, 'y': joint_y, 'z': joint_z}
            self.joint_labels[joint_idx] = {'xz': xz_text, 'yz': yz_text}

        # Highlight the currently dragged joint
        if dragged_joint in self.joint_scatter_plots['3d']:
            for v in ['xz', 'yz', '3d']:
                if dragged_joint in self.joint_scatter_plots[v]:
                    scatter = self.joint_scatter_plots[v][dragged_joint]
                    scatter.set_edgecolor('yellow')
                    scatter.set_linewidth(2)

        # Restore view settings
        self.ax_3d.view_init(elev=20, azim=30)
        self.ax_xz.set_aspect('equal', adjustable='box')
        self.ax_yz.set_aspect('equal', adjustable='box')

        # Set the limits
        if len(self.points_array) > 0:
            self._apply_axis_limits()

        # Add background images if available
        self.update_background_images()

        # Efficient redraw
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
    def get_text_color_for_theme(self):
        """Get appropriate text color for current theme"""
        if self.current_theme == 'dark':
            return 'white'
        else:
            return 'black'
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

        Translation Controls:
        - Use 'Trans X+/X-', 'Trans Y+/Y-', 'Trans Z+/Z-' buttons to translate all joints

        Background Image Controls:
        - Double-click on Front/XZ or Side/YZ view to load a background image
        - Middle-click and drag to move a background image
        - Use 'Image Controls' button to show/hide scaling and offset sliders
        - Sliders automatically hide after 5 seconds of inactivity

        Buttons:
        - Reset: Restore original joint positions
        - Light/Dark Theme: Toggle between light and dark interface themes
        - Load Front/Side Image: Load background images for reference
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
        try:
            plt.show(block=True)
            return self.get_edited_landmarks()
        finally:
            timer = getattr(self, 'control_hide_timer', None)
            if timer is not None:
                try:
                    timer.cancel()
                except Exception:
                    pass
            try:
                plt.close(self.fig)
            except Exception:
                pass
            gc.collect()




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
                   confidence_threshold=0.1, figsize=None):
    """
    Launch the interactive joint editor and return the edited joint positions.
    
    Args:
        point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
        smpl_landmarks: Dictionary of SMPL landmarks
        xz_image_path: Optional path to front background image for XZ projection
        yz_image_path: Optional path to side background image for YZ projection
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
    
    try:
        return editor.run()
    finally:
        try:
            plt.close(editor.fig)
        except Exception:
            pass
        gc.collect()
