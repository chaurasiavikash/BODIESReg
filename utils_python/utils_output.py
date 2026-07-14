# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Save final registered meshes, joints, correspondences, and error metrics.
"""

import numpy as np
import torch

from utils_python.utils_correspondence import (
    map_smpl_indices_with_correspondence,
    spatial_filter_correspondence,
)
from utils_python.utils_io import (
    save_joints_to_json,
    save_transformation_json,
    save_vertices_numpy,
)
from utils_python.utils_transform import apply_inverse_transformation
from utils_python.utils_visualization import visualize_point_cloud


def smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=True):
        """
        Save registered outputs in SMPL frame and original scan frame.

        `original_target_vertices` already follows the final correspondence, so it
        can include repeated scan vertices when correspondence is non-unique.
        `transformed_smpl_vertices` is the complete SMPL body mapped back to the
        original scan frame.
        """

        body_output = bm(**optimized_params)
        num_joints = 22
        joints = body_output.Jtr[0, :num_joints]
        joints = joints.cpu().detach().numpy()


        torch.save(optimized_params, config.parameter_file)

        map_smpl_indices_with_correspondence(config.template_segmentation, config.segmentation, correspondence)

        save_vertices_numpy(smpl_vertices, config.smpl_vertices)
        save_joints_to_json(joints, config.joints_smpl_path)
        save_vertices_numpy(original_target_vertices, config.registered_vertices)
        save_vertices_numpy(correspondence,config.correspondence_original_smpl)

        print("saving correspondence between aligned input and smpl")
        correspondence_aligned = spatial_filter_correspondence(
        smpl_vertices,
        aligned_input_vertices,
        scale_factor=10.0
                )
        save_vertices_numpy(correspondence_aligned,config.correspondence_aligned_smpl)

        # Reorder aligned scan vertices by SMPL vertex index for v2v error output.
        aligned_input_vertices = aligned_input_vertices[correspondence_aligned]
        save_vertices_numpy(aligned_input_vertices ,config.aligned_vertices)

        # SMPL-frame vertex error is saved in millimetres.
        v2v_error = 1000*np.linalg.norm(smpl_vertices - aligned_input_vertices, axis=1)
        with open(config.v2v_error_path, "w") as f:
            for error in v2v_error:
                    f.write(f"{error}\n")






        # Inverse order is UI transform first, then base Step 2 transform.
        if transformation is not None or transformation_UI is not False:
            transformed_joints = apply_inverse_transformation(joints, transformation, transformation_UI)
            transformed_smpl_vertices = apply_inverse_transformation(smpl_vertices, transformation, transformation_UI)
        else:
            print("transformation is None, treating as identity (no inverse transform applied).")
            transformed_smpl_vertices = smpl_vertices.copy()
            transformed_joints = joints.copy()


        # Pin vertex 0 to the matched original target vertex for saved original-frame outputs.
        adjusted_centroid = original_target_vertices[0] -transformed_smpl_vertices[0]
        transformed_smpl_vertices = transformed_smpl_vertices + adjusted_centroid
        transformed_joints = transformed_joints + adjusted_centroid

        if transformation is not None:
            save_transformation_json(transformation, config.transformation_path)
        if transformation_UI is not False:
            save_transformation_json(transformation_UI, config.transformation_UI_path)
        save_vertices_numpy(transformed_smpl_vertices, config.transformed_smpl_vertices)
        save_joints_to_json(transformed_joints, config.joints_original_path)


        # Original-frame errors keep the original scan units.
        v2v_error_original =  np.linalg.norm(original_target_vertices - transformed_smpl_vertices, axis=1)
        with open(config.v2v_error_path_original, "w") as f:
            for error in v2v_error_original:
                f.write(f"{error}\n")

        visualize_point_cloud(original_target_vertices, transformed_smpl_vertices,shift_distance=0,verbose=verbose, output_path=config.final_registration)
