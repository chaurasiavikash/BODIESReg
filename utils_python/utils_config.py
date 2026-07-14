# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Configuration paths and default parameters for BODIESReg runs.
"""

import json
import os

from utils_python.body_model import resolve_body_model_file


class Config:
    """Central path and runtime metadata for one BODIESReg input mesh."""

    def __init__(self, obj_file_name, input_dir, output_dir, gender, model_name, input_unit="auto"):
        # Repository root, used only for bundled support-data paths.
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

        # Folder containing user-supplied model files and bundled JSON metadata.
        self.support_dir = os.path.join(project_root, 'support_data')

        # Folder containing input scan meshes. Kept as provided by the script.
        self.input_dir = input_dir

        # Folder where per-scan result folders are written.
        self.results_dir = os.path.join(project_root, 'results')

        if output_dir is not None:
            self.results_dir = output_dir

        # VPoser model folder used for pose fitting.
        self.vposer_expr_dir = os.path.join(self.support_dir, 'vposer_v2_05')

        # Resolved SMPL, SMPL-H, or SMPL-X model file for requested gender.
        self.vposer_body_model_dir = resolve_body_model_file(self.support_dir, model_name, gender)

        # MediaPipe pose-landmarker task file used in auto mode.
        self.pose_detection_model = os.path.join(self.support_dir, 'pose_detector', 'pose_landmarker_heavy.task')

        # Default vertex segmentation JSON used for registration outputs and post-processing.
        self.template_segmentation = os.path.join(self.support_dir, 'json_files', 'smpl_vert_segmentation.json')

        # Default body-part colors JSON used by segmentation/color utilities.
        self.colors_file = os.path.join(self.support_dir, 'json_files', 'smpl_part_colors.json')

        # Number of shape coefficients passed to the body model.
        self.num_betas = 16

        # Dynamic shape coefficients are disabled in the current pipeline.
        self.num_dmpls = None

        # Requested body-model gender folder.
        self.subject_gender = gender

        # Requested body-model family: smpl, smplh, or smplx.
        self.model_name = model_name

        # Input mesh unit policy: auto, m, cm, or mm.
        self.input_unit = input_unit

        # Legacy default learning rate used by get_optimization_params.
        self.learning_rate = 0.01

        # Parameter groups optimized in Step 6 and optional later stages.
        _first_stage_params = ['root_orient', 'pose_body', 'betas', 'trans', 'pose_hand']
        self.to_optimize = {
            'first_stage': _first_stage_params,
            'second_stage': ['betas']  # Focus on shape parameters in second stage
        }

        # Manual-mode parameter penalties passed to the optimizer.
        self.param_weights = {
            'pose_body': 1.0,
            'pose_hand': 1.0,
            'betas': 1.0,
            'trans': 1,
            'root_orient': 1,
        }

        # Input mesh filename, without changing folder context.
        self.file_name = obj_file_name

        # Full path to the input mesh.
        self.obj_file = os.path.join(self.input_dir, obj_file_name)

        # Legacy downsampled-mesh path kept for compatibility with older helpers.
        self.downsampled_file = f"{self.support_dir}{obj_file_name}_downsample.obj"

        os.makedirs(self.results_dir, exist_ok=True)
        self.setup_result_paths(obj_file_name, self.results_dir)

        # Legacy resource paths kept for compatibility with older helper code.
        self._setup_model_paths()

        # Legacy visualization defaults kept for compatibility with older helper code.
        self._setup_visualization_params()

    def setup_result_paths(self, obj_file_name, results_dir):
        """
        Set up organized file paths for saving results.
        Args:
            obj_file_name: Name of the object file
            results_dir: Base directory for results
        """
        # Result folder is named after the input mesh stem.
        base_name = os.path.splitext(obj_file_name)[0]
        object_dir = os.path.join(results_dir, base_name)
        os.makedirs(object_dir, exist_ok=True)

        # Per-scan output folder.
        self.object_dir = object_dir

        # Optimized body parameters saved by Step 8.
        self.parameter_file = os.path.join(object_dir, "parameters.pt")

        # Body-model face topology saved beside registered vertices.
        self.faces_file = os.path.join(object_dir, "faces.npy")

        # Original-to-SMPL transform from automatic Step 2 alignment.
        self.transformation_path = os.path.join(object_dir, "transformation.json")

        # Optional manual vertex-aligner transform applied after transformation_path.
        self.transformation_UI_path = os.path.join(object_dir, "transformation_UI.json")

        # Correspondence from original scan vertices to SMPL vertices.
        self.correspondence_original_smpl = os.path.join(object_dir, "correspondence_original_smpl.npy")

        # Correspondence from aligned SMPL-frame scan vertices to SMPL vertices.
        self.correspondence_aligned_smpl = os.path.join(object_dir, "correspondence_aligned_smpl.npy")

        # Correspondence-error visualization.
        self.error_file = os.path.join(object_dir, "error.png")

        # Registered joints transformed back to original scan frame.
        self.joints_original_path = os.path.join(object_dir, "joints_original.json")

        # Registered joints in SMPL frame.
        self.joints_smpl_path = os.path.join(object_dir, "joints_smpl.json")

        # Matched scan subset in original frame, equivalent to original_vertices[correspondence].
        self.registered_vertices = os.path.join(object_dir, "registered_vertices_original_frame.npy")

        # Complete registered SMPL vertices transformed back to original scan frame.
        self.transformed_smpl_vertices = os.path.join(object_dir, "transformed_smpl_vertices.npy")

        # Complete registered SMPL vertices in SMPL frame.
        self.smpl_vertices = os.path.join(object_dir, "smpl_vertices.npy")

        # Downsampled/aligned scan vertices in SMPL frame.
        self.aligned_vertices = os.path.join(object_dir, "aligned_vertices.npy")

        # Registered SMPL mesh object in SMPL frame.
        self.smpl_object = os.path.join(object_dir, "smpl_object.obj")

        # Full body-part segmentation for registered vertices.
        self.segmentation = os.path.join(object_dir, "segmentation.json")

        # Reduced six-part segmentation for registered vertices.
        self.segmentation_reduced = os.path.join(object_dir, "segmentation_reduced.json")

        # JSON aggregation used by post-processing measurements.
        self.processed_data = os.path.join(object_dir, "processed_data.json")

        # Final original-frame overlay image.
        self.final_registration = os.path.join(object_dir, "original_registration_cloud.png")

        # Vertex-to-vertex error in SMPL frame.
        self.v2v_error_path = os.path.join(object_dir, "v2v_error.txt")

        # Vertex-to-vertex error in original scan frame.
        self.v2v_error_path_original = os.path.join(object_dir, "v2v_error_original.txt")

    def _setup_model_paths(self):
        """Set up paths for model files and weights."""
        # Legacy checkpoint folder.
        self.checkpoint_dir = os.path.join(self.support_dir, 'checkpoints')

        # Legacy SMPL-X model folder.
        self.smplx_model_dir = os.path.join(self.support_dir, 'models', 'smplx')

        # Legacy SMPL model folder.
        self.smpl_model_dir = os.path.join(self.support_dir, 'models', 'smpl')

        # Legacy template mesh path.
        self.template_mesh = os.path.join(self.support_dir, 'templates', f'{self.model_name}_{self.subject_gender}.obj')

        # Legacy joint-regressor path.
        self.joint_regressor = os.path.join(self.support_dir, 'regressors', f'{self.model_name}_joint_regressor.npy')

        # Legacy skinning-weights path.
        self.skinning_weights = os.path.join(self.support_dir, 'weights', f'{self.model_name}_skinning_weights.npy')

        # Legacy segmentation-template path.
        self.segmentation_template = os.path.join(self.support_dir, 'segmentation', f'{self.model_name}_segments.json')

    def _setup_visualization_params(self):
        """Set up parameters for visualization."""
        # Legacy visualization style defaults.
        self.vis_settings = {
            'point_size': 2.0,
            'line_width': 1.0,
            'joint_radius': 3.0,
            'colors': {
                'original': [0.7, 0.7, 1.0],  # Light blue
                'registered': [1.0, 0.7, 0.7],  # Light red
                'joints': [0.2, 0.8, 0.2],  # Green
                'skeleton': [0.8, 0.8, 0.2],  # Yellow
                'error_min': [0.0, 1.0, 0.0],  # Green
                'error_max': [1.0, 0.0, 0.0]   # Red
            }
        }

         
    def get_optimization_params(self, stage='first_stage'):
        """
        Get optimization parameters based on the stage.

        Args:
            stage: Optimization stage ('first_stage' or 'second_stage')

        Returns:
            Dictionary of optimization parameters
        """
        if stage not in self.to_optimize:
            raise ValueError(f"Stage {stage} not recognized. Use 'first_stage' or 'second_stage'")

        return {
            'learning_rate': self.learning_rate,
            'beta_loss_weight': 0.1 if stage == 'first_stage' else 1.0,
            'pose_loss_weight': 0.1 if stage == 'first_stage' else 10.0,
            'joint_loss_weight': 10.0,
            'shape_loss_weight': 1.0,
            'smooth_loss_weight': 0.1 if stage == 'first_stage' else 1.0
        }

    def save_config(self):
        """Save configuration parameters to a JSON file."""

        # Prepare a dictionary with all parameters
        config_dict = {
            'model_settings': {
                'gender': self.subject_gender,
                'model_name': self.model_name,
                'num_betas': self.num_betas,
                'num_dmpls': self.num_dmpls
            },
            'optimization': {
                'learning_rate': self.learning_rate,
                'to_optimize': self.to_optimize
            },
            'paths': {
                'object_file': self.obj_file,
                'results_dir': self.object_dir,
                'model_dir': self.vposer_body_model_dir
            }
        }

        # Save to file
        config_file = os.path.join(self.object_dir, 'config.json')
        with open(config_file, 'w') as f:
            json.dump(config_dict, f, indent=4)

        return config_file

    def __str__(self):
        """String representation of the configuration."""
        return f"Config(model={self.model_name}, gender={self.subject_gender}, file={self.file_name})"

    def __repr__(self):
        """Representation of the configuration."""
        return self.__str__()
