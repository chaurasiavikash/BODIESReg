import gc
import os
import time

import numpy as np
import open3d as o3d
import torch
import torch.optim as optim

# Force garbage collection to free memory
gc.collect()







# Get the current working directory


from utils_python.body_model import BodyModel, resolve_body_model_file
from utils_python.utils_config import Config
from utils_python.utils_mesh import (
    c2c,
    colors,
    make_o3d_triangle_mesh,
    open3d_mesh_vertices,
)
from utils_python.utils_model import (
    load_body_model,
    load_body_parameters_pt,
    load_amass_parameters,
)
from utils_python.utils_runtime import (
    OptimizationConfig,
    RuntimeConfig,
    apply_runtime_thread_settings,
    comp_device,
    make_optimization_config,
    make_runtime_config,
    print_gpu_memory,
    print_optimization_config,
    print_runtime_config,
    setup_device,
)
from utils_python.utils_correspondence import (
    spatial_filter_correspondence,
    spatial_filter_correspondence_dense,
    spatial_filter_correspondence_sparse,
    map_smpl_indices_with_correspondence,
)
from utils_python.utils_io import (
    save_vertices_numpy,
    save_joints_to_json,
    save_transformation_json,
)
from utils_python.utils_transform import (
    apply_inverse_transformation,
    apply_transformation_to_mesh_UI,
    detect_mesh_unit_and_scale_to_meters,
    load_align_and_transform_mesh_with_mass_preservation,
    load_transformation_json,
    load_and_apply_transformation,
    apply_transformation_to_vertices,
    apply_full_transformation,
    copy_mesh_properties,
    downsample_original_vertices,
    align_and_get_transform,
)
from utils_python.utils_visualization import (
    visualize_two_point_clouds_stable,
    visualize_two_point_clouds_plain,
    visualize_point_cloud_plain,
    visualize_correspondence_quality,
    visualize_sparse_to_dense_correspondence,
    create_focused_correspondence_view,
    visualize_high_error_regions,
    visualize_error_distribution_with_highlights,
    analyze_and_visualize_errors,
    classify_body_region,
    visualize_3d_landmarks_and_pointcloud,
    visualize_smpl_landmarks_and_pointcloud,
)


# Configuration parameters

print_gpu_memory()



def _chunk_min_distances(source_vertices, target_vertices, chunk_size=1024):
    """Return minimum pairwise distances without allocating the full pairwise matrix."""
    if len(source_vertices) == 0 or len(target_vertices) == 0:
        return torch.empty(0, dtype=source_vertices.dtype, device=source_vertices.device)

    mins = []
    for start in range(0, len(source_vertices), chunk_size):
        source_chunk = source_vertices[start:start + chunk_size]
        chunk_min = None
        for target_start in range(0, len(target_vertices), chunk_size):
            target_chunk = target_vertices[target_start:target_start + chunk_size]
            distances = torch.cdist(source_chunk, target_chunk)
            target_min = torch.min(distances, dim=1)[0]
            chunk_min = target_min if chunk_min is None else torch.minimum(chunk_min, target_min)
        mins.append(chunk_min)
    return torch.cat(mins, dim=0)


def _directed_chamfer_distance(source_vertices, target_vertices, chunk_size=1024):
    min_source_to_target = _chunk_min_distances(source_vertices, target_vertices, chunk_size)
    return torch.mean(min_source_to_target)


def _chunked_chamfer_distance(
    smpl_vertices,
    input_vertices,
    chunk_size=1024,
    direction='bidirectional',
    scan_to_smpl_weight=1.0,
):
    direction = direction.lower()
    if direction not in ('bidirectional', 'smpl_to_scan', 'scan_to_smpl'):
        raise ValueError(f"Unknown chamfer direction: {direction}")

    smpl_to_scan = _directed_chamfer_distance(smpl_vertices, input_vertices, chunk_size)
    if direction == 'smpl_to_scan':
        return smpl_to_scan

    scan_to_smpl = _directed_chamfer_distance(input_vertices, smpl_vertices, chunk_size)
    if direction == 'scan_to_smpl':
        return scan_to_smpl

    return smpl_to_scan + scan_to_smpl_weight * scan_to_smpl


def chamfer_distance(
    smpl_vertices,
    input_vertices,
    register="full",
    correspondences=None,
    chunk_size=1024,
    direction='bidirectional',
    scan_to_smpl_weight=1.0,
):
    """
    Compute the Chamfer Distance between two point clouds: `smpl_vertices` and `input_vertices`.
    Can optionally use manually selected correspondences.

    Args:
        smpl_vertices: tensor of SMPL vertices [N, 3]
        input_vertices: tensor of input vertices [M, 3]
        correspondences: optional list of tuples [(cloud1_indices, cloud2_indices), ...] where:
                         - cloud1_indices are indices in input_vertices
                         - cloud2_indices are indices in smpl_vertices
                         If None, standard Chamfer distance is computed for all points.

    Returns:
        Chamfer distance loss
    """
    # If no correspondences provided, use standard Chamfer distance
    if correspondences is None or len(correspondences) == 0:
        return _chunked_chamfer_distance(
            smpl_vertices,
            input_vertices,
            chunk_size,
            direction,
            scan_to_smpl_weight,
        )

    # With correspondences, process each group separately
    total_loss = torch.tensor(0.0, dtype=smpl_vertices.dtype, device=smpl_vertices.device)
    correspondence_count = 0

    # Keep track of which vertices have been assigned correspondence
    input_used_indices = set()
    smpl_used_indices = set()

    # Process each correspondence group
    for i, (input_indices, smpl_indices) in enumerate(correspondences):
        # Convert to tensors if they're lists
        input_indices = torch.tensor(input_indices, dtype=torch.long, device=input_vertices.device)
        smpl_indices = torch.tensor(smpl_indices, dtype=torch.long, device=smpl_vertices.device)

        # Get the corresponding vertices from each cloud
        input_correspondence = input_vertices[input_indices]
        smpl_correspondence = smpl_vertices[smpl_indices]

        # Track used indices
        input_used_indices.update(input_indices.tolist())
        smpl_used_indices.update(smpl_indices.tolist())

        group_loss = _chunked_chamfer_distance(
            smpl_correspondence,
            input_correspondence,
            chunk_size,
            direction,
            scan_to_smpl_weight,
        )
        total_loss += group_loss
        correspondence_count += 1

    ## if register is not full then we return loss only from the correspondence indices
    if register!="full":
        if correspondence_count == 0:
            return total_loss
        return total_loss / correspondence_count

    # Find unused indices
    all_input_indices = set(range(len(input_vertices)))
    all_smpl_indices = set(range(len(smpl_vertices)))

    remaining_input_indices = list(all_input_indices - input_used_indices)
    remaining_smpl_indices = list(all_smpl_indices - smpl_used_indices)

    # If there are remaining points, compute standard Chamfer distance for them
    if remaining_input_indices and remaining_smpl_indices:
        remaining_input = input_vertices[remaining_input_indices]
        remaining_smpl = smpl_vertices[remaining_smpl_indices]

        remaining_loss = _chunked_chamfer_distance(
            remaining_smpl,
            remaining_input,
            chunk_size,
            direction,
            scan_to_smpl_weight,
        )
        total_loss += remaining_loss
        correspondence_count += 1

    # Return average loss
    return total_loss / correspondence_count


def optimize_body_parameters(input_vertices, body_params, bm, params_to_optimize, segmentation_indices=None, register="full", correspondences=None,
                           num_iterations=3000, learning_rate=0.01, param_weights=None,
                           runtime_config=None, chamfer_direction=None,
                           chamfer_scan_to_smpl_weight=None, chamfer_chunk_size=None,
                           optimization_config=None):
    """
    Optimizes the SMPL parameters to fit the input point cloud with parameter-specific penalties.

    Args:
        input_vertices: Target input vertices for matching (numpy array)
        body_params: Initial body parameters dictionary
        bm: The BodyModel instance
        params_to_optimize: List of parameters to optimize (e.g., ['pose_body', 'betas'])
        segmentation_indices: Indices of vertices to use for optimization (None for all)
        register: Registration mode ('full' or 'partial')
        correspondences: Optional correspondences between input and model
        num_iterations: Number of optimization iterations
        learning_rate: Learning rate for the optimizer
        param_weights: Dictionary mapping parameter names to their regularization weights
                       e.g., {'pose_body': 10.0, 'pose_hand': 5.0} (higher = more penalized)
        runtime_config: RuntimeConfig with hardware-aware Chamfer defaults
        chamfer_direction: Override for 'bidirectional', 'smpl_to_scan', or 'scan_to_smpl'
        chamfer_scan_to_smpl_weight: Weight for the scan-to-SMPL term in bidirectional mode
        chamfer_chunk_size: Chunk size for differentiable pairwise distance blocks
        optimization_config: OptimizationConfig controlling opt-in faster profiles

    Returns:
        optimized_params: Dictionary of optimized parameters
    """

    # Start timing
    start_time = time.time()
    if runtime_config is None:
        runtime_config = make_runtime_config(comp_device)
    if optimization_config is None:
        optimization_config = make_optimization_config()
    active_chamfer_direction = chamfer_direction or runtime_config.chamfer_direction
    active_scan_to_smpl_weight = (
        runtime_config.chamfer_scan_to_smpl_weight
        if chamfer_scan_to_smpl_weight is None
        else chamfer_scan_to_smpl_weight
    )
    active_chunk_size = chamfer_chunk_size or runtime_config.chamfer_chunk_size
    adam_iterations = (
        num_iterations
        if optimization_config.adam_iterations is None
        else max(0, min(num_iterations, optimization_config.adam_iterations))
    )
    lbfgs_iterations = (
        max(0, num_iterations - adam_iterations)
        if optimization_config.lbfgs_iterations is None
        else max(0, optimization_config.lbfgs_iterations)
    )

    # Set default parameter weights if not provided
    if param_weights is None:
        param_weights = {param: 1.0 for param in params_to_optimize}
    else:
        # Fill in missing weights with default value 1.0
        for param in params_to_optimize:
            if param not in param_weights:
                param_weights[param] = 1.0

    print("Parameter weights:")
    for param, weight in param_weights.items():
        if param in params_to_optimize:
            print(f"  {param}: {weight}")
    print("Chamfer settings:")
    print(f"  direction: {active_chamfer_direction}")
    print(f"  scan_to_smpl_weight: {active_scan_to_smpl_weight}")
    print(f"  chunk_size: {active_chunk_size}")
    print("  backend: chunked torch.cdist Chamfer")
    print("Optimization settings:")
    print(f"  total_iterations: {num_iterations}")
    print(f"  adam_iterations: {adam_iterations}")
    print(f"  lbfgs_iterations: {lbfgs_iterations}")
    print(f"  log_interval: {optimization_config.log_interval}")
    print(f"  record_loss_history: {optimization_config.record_loss_history}")

    # When segmentation is not provided
    if segmentation_indices is None:
        body_output = bm(**body_params)
        # Extract vertices
        model_vertices = body_output.v[0]  # Shape: [num_vertices, 3]
        segmentation_indices = np.array(range(len(model_vertices)))

    # Convert input vertices to a PyTorch tensor if not already
    if not isinstance(input_vertices, torch.Tensor):
        input_vertices = torch.tensor(input_vertices, dtype=torch.float32, device=comp_device)

    # Create a working copy of the parameters
    params_copy = {k: v.clone() for k, v in body_params.items()}

    # Store initial parameter values for regularization reference
    initial_params = {param_name: params_copy[param_name].clone().detach()
                     for param_name in params_to_optimize if param_name in params_copy}

    # Prepare parameters for optimization
    parameters = []
    param_names = []  # Keep track of parameter names in the same order
    for param_name in params_to_optimize:
        if param_name in params_copy:
            # Make parameter requires gradient
            param = params_copy[param_name].clone().detach().requires_grad_(True)
            params_copy[param_name] = param
            parameters.append(param)
            param_names.append(param_name)
        else:
            print(f"Warning: Parameter '{param_name}' not found in body parameters.")

    # Set up the optimizer
    losses = []

    def compute_loss(active_input_vertices, iteration, total_iterations):
        # Update the parameters dictionary with current values
        for param_name, param in zip(param_names, parameters):
            params_copy[param_name] = param

        # Forward pass through the body model
        body_output = bm(**params_copy)
        model_vertices = body_output.v[0]

        iteration_chamfer_direction = active_chamfer_direction
        iteration_scan_to_smpl_weight = active_scan_to_smpl_weight
        if (
            runtime_config.final_bidirectional_fraction > 0
            and active_chamfer_direction == 'smpl_to_scan'
            and iteration >= int(total_iterations * (1.0 - runtime_config.final_bidirectional_fraction))
        ):
            iteration_chamfer_direction = 'bidirectional'
            iteration_scan_to_smpl_weight = runtime_config.final_scan_to_smpl_weight

        base_loss = chamfer_distance(
            model_vertices[segmentation_indices],
            active_input_vertices,
            register,
            correspondences,
            chunk_size=active_chunk_size,
            direction=iteration_chamfer_direction,
            scan_to_smpl_weight=iteration_scan_to_smpl_weight,
        )

        reg_loss = torch.tensor(0.0, dtype=base_loss.dtype, device=base_loss.device)
        for param_name, param in zip(param_names, parameters):
            if param_name in initial_params:
                weight = param_weights.get(param_name, 1.0)
                reg_loss = reg_loss + torch.norm(param - initial_params[param_name]) * weight

        reg_loss_weight = 0.001   # use 0 for no pose aware initialization

        loss = base_loss + reg_loss * reg_loss_weight
        return loss, base_loss, reg_loss

    if optimization_config.use_torch_compile and hasattr(torch, "compile"):
        try:
            compute_loss = torch.compile(compute_loss)
            print("torch.compile enabled for Step 6 loss function.")
        except Exception as exc:
            print(f"torch.compile setup failed ({exc}); continuing without compilation.")

    def maybe_record_loss(loss):
        if optimization_config.record_loss_history:
            losses.append(float(loss.detach().cpu()))

    def run_adam_stage(stage_name, active_input_vertices, iterations, lr):
        if iterations <= 0:
            return
        optimizer = optim.Adam(parameters, lr=lr)
        stage_start = time.time()
        print(f"{stage_name}: Adam for {iterations} iterations on {len(active_input_vertices)} points (lr={lr})")
        for iteration in range(iterations):
            optimizer.zero_grad()
            loss, base_loss, reg_loss = compute_loss(active_input_vertices, iteration, iterations)
            maybe_record_loss(loss)

            if iteration % optimization_config.log_interval == 0 or iteration == iterations - 1:
                print(
                    f"{stage_name} iter {iteration}: "
                    f"Base Loss = {base_loss.item():.6f}, "
                    f"Reg Loss = {reg_loss.item():.6f}, "
                    f"Total = {loss.item():.6f}"
                )

            loss.backward()
            optimizer.step()
        print(f"{stage_name}: Adam completed in {time.time() - stage_start:.2f} seconds")

    def run_lbfgs_stage(stage_name, active_input_vertices, iterations):
        if iterations <= 0:
            return
        optimizer = optim.LBFGS(
            parameters,
            lr=1.0,
            max_iter=iterations,
            line_search_fn='strong_wolfe',
        )
        stage_start = time.time()
        print(f"{stage_name}: LBFGS finisher for up to {iterations} steps on {len(active_input_vertices)} points")

        def closure():
            optimizer.zero_grad()
            loss, _, _ = compute_loss(active_input_vertices, iterations - 1, iterations)
            loss.backward()
            return loss

        final_loss = optimizer.step(closure)
        maybe_record_loss(final_loss)
        with torch.no_grad():
            _, final_base_loss, final_reg_loss = compute_loss(active_input_vertices, iterations - 1, iterations)
        print(
            f"{stage_name}: LBFGS completed in {time.time() - stage_start:.2f} seconds "
            f"(Base Loss = {final_base_loss.item():.6f}, Reg Loss = {final_reg_loss.item():.6f})"
        )

    run_adam_stage("Step 6 Adam", input_vertices, adam_iterations, learning_rate)
    run_lbfgs_stage("Step 6 LBFGS", input_vertices, lbfgs_iterations)

    # End timing
    end_time = time.time()
    print(f"Optimization completed in {end_time - start_time:.2f} seconds")

    # Create the final optimized parameters dictionary
    optimized_params = {k: v.clone() for k, v in body_params.items()}
    for param_name, param in zip(param_names, parameters):
        optimized_params[param_name] = param.detach()

    return optimized_params



def finetune_optimized_body_parameters(input_vertices, body_params, bm, params_to_optimize,
                            num_iterations=3000, learning_rate=0.01,
                            optimization_config=None):
    """
    Optimizes the SMPL parameters to fit the input point cloud.

    Args:
        input_vertices: Target input vertices for matching (numpy array)
        body_params: Initial body parameters dictionary
        bm: The BodyModel instance
        params_to_optimize: List of parameters to optimize (e.g., ['pose_body', 'betas'])
        num_iterations: Number of optimization iterations
        learning_rate: Learning rate for the optimizer

    Returns:
        optimized_params: Dictionary of optimized parameters
    """

    # Start timing
    start_time = time.time()
    if optimization_config is None:
        optimization_config = make_optimization_config()

    # Convert input vertices to a PyTorch tensor if not already
    if not isinstance(input_vertices, torch.Tensor):
        input_vertices = torch.tensor(input_vertices, dtype=torch.float32, device=comp_device)

    # Create a working copy of the parameters
    params_copy = {k: v.clone() for k, v in body_params.items()}

    # Prepare parameters for optimization
    parameters = []
    for param_name in params_to_optimize:
        if param_name in params_copy:
            # Make parameter requires gradient
            param = params_copy[param_name].clone().detach().requires_grad_(True)
            params_copy[param_name] = param
            parameters.append(param)
        else:
            print(f"Warning: Parameter '{param_name}' not found in body parameters.")

    # Set up the optimizer
    optimizer = optim.Adam(parameters, lr=learning_rate)

    # Optimization loop
    losses = []
    for iteration in range(num_iterations):
        optimizer.zero_grad()

        # Update the parameters dictionary with current values
        for param_name, param in zip(params_to_optimize, parameters):
            params_copy[param_name] = param

        # Forward pass through the body model
        body_output = bm(**params_copy)

        # Extract vertices
        model_vertices = body_output.v[0]  # Shape: [num_vertices, 3]

        # Compute the loss (chamfer distance between model and target vertices)
        loss = torch.mean((model_vertices - input_vertices) ** 2)
        if optimization_config.record_loss_history:
            losses.append(float(loss.detach().cpu()))

        # Print the loss at regular intervals
        if iteration % optimization_config.log_interval == 0 or iteration == num_iterations - 1:
            print(f"Iteration {iteration}: Loss = {loss.item():.6f}")

        # Backpropagation and optimization step
        loss.backward()
        optimizer.step()

    # End timing
    end_time = time.time()
    print(f"Optimization completed in {end_time - start_time:.2f} seconds")

    # Create the final optimized parameters dictionary
    optimized_params = {k: v.clone() for k, v in body_params.items()}
    for param_name, param in zip(params_to_optimize, parameters):
        optimized_params[param_name] = param.detach()

    return optimized_params

def optimize_pose_to_landmarks(smpl_landmarks, body_params, bm, params_to_optimize,
                               num_iterations=3000, learning_rate=0.01, comp_device=None):
    """
    Optimizes the SMPL parameters to fit the detected landmarks.

    Args:
        smpl_landmarks: Dictionary of SMPL landmarks from convert_mediapipe_to_smpl_landmarks
        body_params: Initial body parameters dictionary
        bm: The BodyModel instance
        params_to_optimize: List of parameters to optimize (e.g., ['pose_body', 'betas'])
        num_iterations: Number of optimization iterations
        learning_rate: Learning rate for the optimizer
        comp_device: Computation device (cuda or cpu)

    Returns:
        optimized_params: Dictionary of optimized parameters
    """

    # Use the module runtime device by default so CUDA/MPS/CPU stay consistent.
    active_device = torch.device(comp_device if comp_device is not None else globals().get("comp_device", "cpu"))

    # Helper function to compute loss between model joints and target landmarks
    def compute_joint_landmark_loss(model_joints, target_landmarks, relevant_indices):
        # Extract only the relevant joints using the indices
        relevant_model_joints = model_joints[relevant_indices]

        # Convert target landmarks to tensor if it's not already
        if isinstance(target_landmarks, np.ndarray):
            target_landmarks = torch.tensor(target_landmarks, dtype=torch.float32, device=active_device)
        else:
            target_landmarks = target_landmarks.to(active_device)
        relevant_model_joints = relevant_model_joints.to(active_device)

        # Compute MSE loss
        loss = torch.mean((relevant_model_joints - target_landmarks) ** 2)
        return loss

    # Start timing
    start_time = time.time()

    # Get the indices of detected landmarks
    relevant_indices = smpl_landmarks['indices']
    print(f"Optimizing for {len(relevant_indices)} detected landmarks: {relevant_indices}")

    # Create target landmarks tensor
    target_points = []
    for idx in relevant_indices:
        target_points.append(smpl_landmarks['points'][idx])
    target_landmarks = torch.tensor(target_points, dtype=torch.float32, device=active_device)

    # Create a working copy of the parameters
    params_copy = {k: v.clone() for k, v in body_params.items()}

    # Prepare parameters for optimization
    parameters = []
    for param_name in params_to_optimize:
        if param_name in params_copy:
            # Make parameter requires gradient
            param = params_copy[param_name].clone().detach().requires_grad_(True)
            params_copy[param_name] = param
            parameters.append(param)
        else:
            print(f"Warning: Parameter '{param_name}' not found in body parameters.")

    # Set up the optimizer
    optimizer = optim.Adam(parameters, lr=learning_rate)

    # Optional: learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=200,   min_lr=1e-6
    )

    # Optimization loop
    losses = []
    best_loss = float('inf')
    best_params = None

    for iteration in range(num_iterations):
        optimizer.zero_grad()

        # Update the parameters dictionary with current values
        for param_name, param in zip(params_to_optimize, parameters):
            params_copy[param_name] = param

        # Forward pass through the body model
        body_output = bm(**params_copy)

        # Extract the joint positions (first 22 joints for SMPL)
        num_joints = 22
        joints = body_output.Jtr[0, :num_joints]  # Shape: [22, 3]

        # Compute the loss between model joints and target landmarks
        loss = compute_joint_landmark_loss(joints, target_landmarks, relevant_indices)
        losses.append(loss.item())

        # Save best parameters
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_params = {k: v.clone().detach() for k, v in params_copy.items()}

        # Print the loss at regular intervals
        if iteration % 100 == 0:
            print(f"Iteration {iteration}: Loss = {loss.item():.6f}")

        # Backpropagation and optimization step
        loss.backward()
        optimizer.step()

        # Update learning rate
        scheduler.step(loss)

    # End timing
    end_time = time.time()
    print(f"Optimization completed in {end_time - start_time:.2f} seconds")
    print(f"Best loss achieved: {best_loss:.6f}")

    # Use the best parameters if we found a better solution
    if best_params is not None:
        optimized_params = best_params
    else:
        # Create the final optimized parameters dictionary
        optimized_params = {k: v.clone() for k, v in body_params.items()}
        for param_name, param in zip(params_to_optimize, parameters):
            optimized_params[param_name] = param.detach()

    return optimized_params


def downsample_mesh(file_path, target_num_vertices, output_path=None):
    """
    Downsample a mesh using Open3D to approximately the target number of vertices.

    Parameters:
    -----------
    file_path : str
        Path to the input .obj mesh file
    target_num_vertices : int
        Target number of vertices after downsampling
    output_path : str, optional
        Path to save the downsampled mesh. If None, saves in the same directory as input file

    Returns:
    --------
    str
        Path to the saved downsampled mesh file
    """
    # Validate input file
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")

    mesh = o3d.io.read_triangle_mesh(file_path, enable_post_processing=False)
    if mesh.is_empty():
        raise ValueError(f"Open3D could not load mesh: {file_path}")

    original_vertices = len(mesh.vertices)
    print(f"Original mesh vertices: {original_vertices}")

    if original_vertices > target_num_vertices and len(mesh.triangles) > 0:
        target_triangles = max(target_num_vertices * 2, 4)
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
    elif original_vertices > target_num_vertices:
        pcd = o3d.geometry.PointCloud()
        pcd.points = mesh.vertices
        voxel_size = 0.01 * (original_vertices / target_num_vertices) ** (1 / 3)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        mesh = make_o3d_triangle_mesh(np.asarray(pcd.points))

    decimated_vertices = len(mesh.vertices)
    print(f"After Open3D downsampling: {decimated_vertices} vertices")

    # Determine output path
    if output_path is None:
        # Create output filename
        base_name = os.path.splitext(file_path)[0]
        output_path = f"{base_name}_decimated_{decimated_vertices}verts.obj"

    o3d.io.write_triangle_mesh(output_path, mesh)

    print(f"Downsampled mesh saved to: {output_path}")

    return output_path

from utils_python.utils_pose_detection import (
    create_mesh_projections,
    create_projection_image,
    detect_pose_from_projection,
    combine_projections_to_3d_with_report,
    draw_landmarks_on_image,
    convert_mediapipe_to_smpl_landmarks,
    smpl_to_mediapipe_map,
    conditionally_swap_left_right_landmarks,
    estimate_pose_from_point_cloud,
)


### vertex aligner moved to utils_python/utils_aligner.py


#### post processing code




# Set the print precision for NumPy arrays
np.set_printoptions(precision=7)  # Set to 4 decimal places



# Method 1: Using NumPy (simplest, just vertices)


## segmentation file



def smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=True):

        body_output = bm(**optimized_params)
        ## extracting and saving joints
        num_joints = 22

        joints = body_output.Jtr[0, :num_joints]
        joints = joints.cpu().detach().numpy()


        ## Step 1. Saving optimized parameters
        torch.save(optimized_params, config.parameter_file)

        ## Step 2. Saving segmented correspondences


        map_smpl_indices_with_correspondence(config.template_segmentation, config.segmentation, correspondence)

        ## Step3. Saving registered vertices and smpl joints
        #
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






        # Step 5. Creating and saving original joints
        # If transformation is None it is treated as identity (no-op) — SMPL vertices are
        # already in the original coordinate frame, so we copy them directly and still
        # apply the centroid alignment and save all outputs as normal.
        if transformation is not None or transformation_UI is not False:
            ## mapping smpl to original joints
            transformed_joints = apply_inverse_transformation(joints, transformation, transformation_UI)
            transformed_smpl_vertices = apply_inverse_transformation(smpl_vertices, transformation, transformation_UI)
        else:
            print("transformation is None — treating as identity (no inverse transform applied).")
            transformed_smpl_vertices = smpl_vertices.copy()
            transformed_joints = joints.copy()


        # final adjustment to match the original target vertices since they have different centroids
        # Explanation: Due to different distribution of vertices in the original target and the smpl mesh, even after applying the inverse transformation, there can still be a noticeable offset between the two. This is because the original target vertices may have a different centroid (center of mass) compared to the smpl vertices. To address this, we calculate the centroid of both the transformed smpl vertices and the original target vertices, and then translate the transformed smpl vertices and joints so that their centroid matches that of the original target. This final adjustment helps to ensure that the registered smpl mesh is properly aligned with the original target in terms of position, which can improve the accuracy of any subsequent analysis or visualization.
        # since matching the centroid does not necessarily mean that the smpl vertices will be perfectly aligned with the original target vertices.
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
        #Z range: -0.2056 to 1.8400  → height = 2.0456
        with open(config.v2v_error_path_original, "w") as f:
            for error in v2v_error_original:
                f.write(f"{error}\n")

        visualize_two_point_clouds_plain(original_target_vertices, transformed_smpl_vertices,shift_distance=0,verbose=verbose, output_path=config.final_registration)
