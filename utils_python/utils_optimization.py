# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Chamfer losses and SMPL parameter optimization routines.
"""

import time

import numpy as np
import torch
import torch.optim as optim

from utils_python.utils_runtime import (
    comp_device,
    make_optimization_config,
    make_runtime_config,
)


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
    """Compute one-way Chamfer term from source points to target points."""
    min_source_to_target = _chunk_min_distances(source_vertices, target_vertices, chunk_size)
    return torch.mean(min_source_to_target)


def _chunked_chamfer_distance(
    smpl_vertices,
    input_vertices,
    chunk_size=1024,
    direction='bidirectional',
    scan_to_smpl_weight=1.0,
):
    """Compute differentiable Chamfer loss without materializing full distance matrix."""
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
    Compute Chamfer loss, optionally with manual correspondence groups.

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
    # No manual groups means pure geometric Chamfer over all active vertices.
    if correspondences is None or len(correspondences) == 0:
        return _chunked_chamfer_distance(
            smpl_vertices,
            input_vertices,
            chunk_size,
            direction,
            scan_to_smpl_weight,
        )

    # Manual groups add local anchors before remaining vertices use Chamfer.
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

    # Partial registration uses only selected correspondence groups.
    if register!="full":
        if correspondence_count == 0:
            return total_loss
        return total_loss / correspondence_count

    # Find unused indices
    all_input_indices = set(range(len(input_vertices)))
    all_smpl_indices = set(range(len(smpl_vertices)))

    remaining_input_indices = list(all_input_indices - input_used_indices)
    remaining_smpl_indices = list(all_smpl_indices - smpl_used_indices)

    # Full registration keeps global coverage after manual anchors are applied.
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
    Fit SMPL parameters to scan vertices with Chamfer loss and parameter penalties.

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
        param_weights: Regularization weights. Higher values penalize movement from initial parameters.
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

    # Regularization anchors Step 6 to pose/shape estimated before full-body fitting.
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

        reg_loss_weight = 0.001   # Set to 0 to disable pose-aware regularization.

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
    Fine-tune SMPL parameters against ordered dense correspondences from Step 7.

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
