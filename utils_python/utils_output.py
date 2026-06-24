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
from utils_python.utils_visualization import visualize_two_point_clouds_plain


def smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=True):
        """Save registered outputs in SMPL frame and original scan frame."""

        body_output = bm(**optimized_params)
        num_joints = 22

        joints = body_output.Jtr[0, :num_joints]
        joints = joints.cpu().detach().numpy()


        # Step 1. Save optimized parameters.
        torch.save(optimized_params, config.parameter_file)

        # Step 2. Save segmented correspondences.
        map_smpl_indices_with_correspondence(config.template_segmentation, config.segmentation, correspondence)

        # Step 3. Save SMPL-frame vertices and joints.
        save_vertices_numpy(smpl_vertices, config.smpl_vertices)                     ## registered smpl vertices in the smpl coordinate system
        save_joints_to_json(joints, config.joints_smpl_path)                         ## registered smpl joints in the smpl coordinate system
        save_vertices_numpy(original_target_vertices, config.registered_vertices)    ## original target vertices is the registered vertices in the original space



        #===== saving vertices correspondences
        save_vertices_numpy(correspondence,config.correspondence_original_smpl)      ## correspondence between original vertices and smpl vertices (index of smpl vertex for each original target vertex) in smpl frame
        ##

        ## Step 4. Saving aligned input vertices and correspondence between aligned input vertices and smpl vertices
        print("saving correspondence between aligned input and smpl")
        correspondence_aligned = spatial_filter_correspondence(
        smpl_vertices,
        aligned_input_vertices,
        scale_factor=10.0
                )
        save_vertices_numpy(correspondence_aligned,config.correspondence_aligned_smpl)   ## correspondence between aligned input vertices and smpl vertices (index of aligned input vertex for each smpl vertex)


        ## rearranging aligned input vertices according to smpl vertices using the correspondence
        aligned_input_vertices = aligned_input_vertices[correspondence_aligned]
        ## saving aligned input vertices in the order of smpl vertices
        save_vertices_numpy(aligned_input_vertices ,config.aligned_vertices)  # saving aligned vertices for later use in pose estimation and correspondence evaluation

        ## saving vertex error between aligned input vertices and smpl vertices   in the smpl frame
        v2v_error = 1000*np.linalg.norm(smpl_vertices - aligned_input_vertices, axis=1) # error in mm
        ## smpl mesh height is 2 meters
        with open(config.v2v_error_path, "w") as f:
            for error in v2v_error:
                    f.write(f"{error}\n")






        # Step 5. Map SMPL vertices and joints back to original scan frame.
        # Inverse order is UI transform first, then base Step 2 transform.
        if transformation is not None or transformation_UI is not False:
            transformed_joints = apply_inverse_transformation(joints, transformation, transformation_UI)
            transformed_smpl_vertices = apply_inverse_transformation(smpl_vertices, transformation, transformation_UI)
        else:
            print("transformation is None, treating as identity (no inverse transform applied).")
            transformed_smpl_vertices = smpl_vertices.copy()
            transformed_joints = joints.copy()


        # Pin vertex 0 to the matched original target vertex for saved original-frame outputs.
        adjusted_centroid = original_target_vertices[0] -transformed_smpl_vertices[0]  # Using the first vertex of the original target as the reference point
        transformed_smpl_vertices = transformed_smpl_vertices + adjusted_centroid
        transformed_joints = transformed_joints + adjusted_centroid

        ## saving transformation from original to smpl (save None-safe JSON; skipped if no transformation)
        if transformation is not None:
            save_transformation_json(transformation, config.transformation_path)
        if transformation_UI is not False:
            save_transformation_json(transformation_UI, config.transformation_UI_path)
        save_vertices_numpy(transformed_smpl_vertices, config.transformed_smpl_vertices)  ## transformed smpl vertices in the original space
        save_joints_to_json(transformed_joints, config.joints_original_path)


        # error calculation in the original frame
        # NOTE: units match the vertex coordinate units (metres for CHI3D, mm for bodies dataset)
        v2v_error_original =  np.linalg.norm(original_target_vertices - transformed_smpl_vertices, axis=1)
        ## smpl mesh height is 2 meters
        # Z range: -0.2056 to 1.8400, height = 2.0456
        with open(config.v2v_error_path_original, "w") as f:
            for error in v2v_error_original:
                f.write(f"{error}\n")

        visualize_two_point_clouds_plain(original_target_vertices, transformed_smpl_vertices,shift_distance=0,verbose=verbose, output_path=config.final_registration)
