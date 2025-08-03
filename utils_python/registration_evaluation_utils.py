"""
3D Human Mesh Registration Evaluation Utilities
Comprehensive evaluation metrics for human 3D scan registration quality assessment
"""

import numpy as np
import trimesh
from scipy.spatial.distance import directed_hausdorff
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

# Standard body part groupings for analysis
BODY_PART_GROUPS = {
    'core': ['hips', 'spine', 'spine1', 'spine2'],
    'upper_body': ['head', 'neck', 'leftShoulder', 'rightShoulder', 'leftArm', 'rightArm', 'leftForeArm', 'rightForeArm'],
    'hands': ['leftHand', 'rightHand', 'leftHandIndex1', 'rightHandIndex1'],
    'lower_body': ['leftUpLeg', 'rightUpLeg', 'leftLeg', 'rightLeg'],
    'feet': ['leftFoot', 'rightFoot', 'leftToeBase', 'rightToeBase']
}

ALL_SEGMENTATION_KEYS = [
    'rightHand', 'rightUpLeg', 'leftArm', 'leftLeg', 'leftToeBase', 'leftFoot',
    'spine1', 'spine2', 'leftShoulder', 'rightShoulder', 'rightFoot', 'head', 
    'rightArm', 'leftHandIndex1', 'rightLeg', 'rightHandIndex1', 'leftForeArm', 
    'rightForeArm', 'neck', 'rightToeBase', 'spine', 'leftUpLeg', 'leftHand', 'hips'
]

class RegistrationEvaluator:
    """Main class for evaluating 3D human mesh registration quality"""
    
    def __init__(self, segmentation_keys: List[str] = None):
        """
        Initialize evaluator
        
        Args:
            segmentation_keys: List of body part keys to evaluate. If None, uses all standard keys.
        """
        self.segmentation_keys = segmentation_keys or ALL_SEGMENTATION_KEYS
        self.results_history = []
    
    def evaluate_single_registration(self, 
                                   input_vertices: np.ndarray, 
                                   registered_vertices: np.ndarray,
                                   faces: np.ndarray,
                                   segmentation: Dict,
                                   obj_file_name: str = "unknown",
                                   included_parts: List[str] = None,
                                   excluded_parts: List[str] = None,
                                   fast_mode: bool = False) -> Dict:
        """
        Comprehensive evaluation of a single registration
        
        Args:
            input_vertices: Original scan vertices (N, 3)
            registered_vertices: Registered SMPL vertices (N, 3)  
            faces: Mesh faces for surface area calculation
            segmentation: Segmentation dictionary
            obj_file_name: Identifier for this registration
            included_parts: If specified, only evaluate these parts
            excluded_parts: Parts to exclude from evaluation
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        results = {
            'file_name': obj_file_name,
            'num_vertices': len(input_vertices)
        }
        
    def evaluate_single_registration(self, 
                                   input_vertices: np.ndarray, 
                                   registered_vertices: np.ndarray,
                                   faces: np.ndarray,
                                   segmentation: Dict,
                                   obj_file_name: str = "unknown",
                                   included_parts: List[str] = None,
                                   excluded_parts: List[str] = None,
                                   fast_mode: bool = False) -> Dict:
        """
        Clean, comprehensive evaluation of a single registration
        """
        results = {
            'file_name': obj_file_name,
            'num_vertices': len(input_vertices)
        }
        
        # Global metrics
        global_metrics = self.compute_global_metrics(input_vertices, registered_vertices, faces, fast_mode)
        results.update(global_metrics)
        
        # Per-body-part metrics (clean, no bias)
        part_metrics = self.compute_per_part_metrics(
            input_vertices, registered_vertices, faces, segmentation, 
            included_parts, excluded_parts, fast_mode
        )
        results.update(part_metrics)
        
        # Store for batch analysis
        self.results_history.append(results)
        
        return results
        
        # Store for batch analysis
        self.results_history.append(results)
        
        return results
    
    def compute_global_metrics(self, 
                             input_vertices: np.ndarray, 
                             registered_vertices: np.ndarray,
                             faces: np.ndarray,
                             fast_mode: bool = False) -> Dict:
        """
        Compute global registration metrics (including both Chamfer and Hausdorff)
        """
        metrics = {}
        
        # Core distance metrics (always compute these)
        metrics['chamfer_distance'] = compute_chamfer_distance(input_vertices, registered_vertices)
        metrics['hausdorff_distance'] = compute_hausdorff_distance(input_vertices, registered_vertices)
        metrics['rms_error'] = compute_rms_error(input_vertices, registered_vertices)
        metrics['mae_error'] = compute_mae_error(input_vertices, registered_vertices)
        
        # Volume preservation (important for shape fidelity)
        metrics['volume_error'] = compute_volume_error(input_vertices, registered_vertices, faces)
        
        return metrics
    
    def compute_per_part_metrics(self, 
                               input_vertices: np.ndarray, 
                               registered_vertices: np.ndarray,
                               faces: np.ndarray,
                               segmentation: Dict,
                               included_parts: List[str] = None,
                               excluded_parts: List[str] = None,
                               fast_mode: bool = False) -> Dict:
        """
        Compute clean metrics for each body part (including Chamfer and Hausdorff)
        """
        part_metrics = {}
        
        # Determine which parts to evaluate
        parts_to_evaluate = self._get_parts_to_evaluate(included_parts, excluded_parts)
        
        print(f"  Computing metrics for {len(parts_to_evaluate)} body parts...")
        
        for i, part_name in enumerate(parts_to_evaluate):
            if part_name not in segmentation:
                continue
                
            try:
                # Get part indices
                part_indices = segmentation[part_name]
                if len(part_indices) == 0:
                    continue
                
                # Extract part vertices
                input_part = input_vertices[part_indices]
                registered_part = registered_vertices[part_indices]
                
                # Skip very small parts
                if len(input_part) < 10:
                    continue
                
                # Compute both key distance metrics
                if fast_mode and len(input_part) > 500:
                    # Subsample for very large parts to speed up computation
                    sample_size = min(500, len(input_part))
                    sample_indices = np.random.choice(len(input_part), sample_size, replace=False)
                    input_sample = input_part[sample_indices]
                    registered_sample = registered_part[sample_indices]
                    
                    part_chamfer = compute_chamfer_distance(input_sample, registered_sample)
                    part_hausdorff = compute_hausdorff_distance(input_sample, registered_sample)
                    part_rms = compute_rms_error(input_sample, registered_sample)
                    part_mae = compute_mae_error(input_sample, registered_sample)
                else:
                    part_chamfer = compute_chamfer_distance(input_part, registered_part)
                    part_hausdorff = compute_hausdorff_distance(input_part, registered_part)
                    part_rms = compute_rms_error(input_part, registered_part)
                    part_mae = compute_mae_error(input_part, registered_part)
                
                # Store clean results with both distance metrics
                part_metrics[f'{part_name}_chamfer'] = part_chamfer
                part_metrics[f'{part_name}_hausdorff'] = part_hausdorff
                part_metrics[f'{part_name}_rms'] = part_rms
                part_metrics[f'{part_name}_mae'] = part_mae
                part_metrics[f'{part_name}_vertex_count'] = len(part_indices)
                
                # Progress indicator
                if (i + 1) % 5 == 0:
                    print(f"    Processed {i + 1}/{len(parts_to_evaluate)} parts")
                
            except Exception as e:
                print(f"Warning: Could not evaluate part {part_name}: {e}")
                continue
        
        return part_metrics
    
    def compute_body_region_metrics(self, part_metrics: Dict) -> Dict:
        """
        Compute summary metrics for major body regions with proper weighting
        """
        # Use the new weighted computation
        weighted_metrics = compute_weighted_body_region_metrics(part_metrics)
        
        # Also compute the original metrics for comparison
        region_metrics = {}
        
        for region_name, part_list in BODY_PART_GROUPS.items():
            # Collect metrics for parts in this region
            region_chamfer_values = []
            region_rms_values = []
            region_vertex_counts = []
            
            for part_name in part_list:
                chamfer_key = f'{part_name}_chamfer'
                rms_key = f'{part_name}_rms'
                count_key = f'{part_name}_vertex_count'
                
                if chamfer_key in part_metrics:
                    region_chamfer_values.append(part_metrics[chamfer_key])
                    region_rms_values.append(part_metrics[rms_key])
                    region_vertex_counts.append(part_metrics[count_key])
            
            if region_chamfer_values:
                # Traditional weighted average by vertex count
                weights = np.array(region_vertex_counts)
                weights = weights / weights.sum()
                
                region_metrics[f'{region_name}_chamfer_mean'] = np.average(region_chamfer_values, weights=weights)
                region_metrics[f'{region_name}_rms_mean'] = np.average(region_rms_values, weights=weights)
                region_metrics[f'{region_name}_chamfer_std'] = np.std(region_chamfer_values)
                region_metrics[f'{region_name}_part_count'] = len(region_chamfer_values)
                region_metrics[f'{region_name}_total_vertices'] = sum(region_vertex_counts)
        
        # Merge with weighted metrics
        region_metrics.update(weighted_metrics)
        
        return region_metrics
    
    def _get_parts_to_evaluate(self, included_parts: List[str], excluded_parts: List[str]) -> List[str]:
        """Determine which parts to evaluate based on include/exclude lists"""
        if included_parts is not None:
            return [part for part in included_parts if part in self.segmentation_keys]
        elif excluded_parts is not None:
            return [part for part in self.segmentation_keys if part not in excluded_parts]
        else:
            return self.segmentation_keys
    
    def get_batch_summary(self) -> pd.DataFrame:
        """
        Get summary statistics across all evaluated registrations
        """
        if not self.results_history:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.results_history)
        return df
    
    def get_body_part_summary(self) -> pd.DataFrame:
        """
        Get clean summary statistics for each body part with both Chamfer and Hausdorff
        """
        if not self.results_history:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.results_history)
        
        # Extract part-specific metrics
        part_summary = []
        
        for part_name in self.segmentation_keys:
            chamfer_key = f'{part_name}_chamfer'
            hausdorff_key = f'{part_name}_hausdorff'
            rms_key = f'{part_name}_rms'
            mae_key = f'{part_name}_mae'
            
            if chamfer_key in df.columns:
                chamfer_values = df[chamfer_key].dropna()
                hausdorff_values = df[hausdorff_key].dropna()
                rms_values = df[rms_key].dropna()
                mae_values = df[mae_key].dropna()
                
                if len(chamfer_values) > 0:
                    part_summary.append({
                        'body_part': part_name,
                        # Chamfer distance metrics
                        'chamfer_mean': chamfer_values.mean(),
                        'chamfer_std': chamfer_values.std(),
                        'chamfer_median': chamfer_values.median(),
                        'chamfer_p95': chamfer_values.quantile(0.95),
                        # Hausdorff distance metrics
                        'hausdorff_mean': hausdorff_values.mean(),
                        'hausdorff_std': hausdorff_values.std(),
                        'hausdorff_median': hausdorff_values.median(),
                        'hausdorff_p95': hausdorff_values.quantile(0.95),
                        # Other metrics
                        'rms_mean': rms_values.mean(),
                        'rms_std': rms_values.std(),
                        'mae_mean': mae_values.mean(),
                        'mae_std': mae_values.std(),
                        'sample_count': len(chamfer_values),
                        # Success rates based on Chamfer distance
                        'success_rate_15mm': (chamfer_values < 0.015).mean() * 100,  # < 15mm
                        'success_rate_20mm': (chamfer_values < 0.020).mean() * 100,  # < 20mm
                        'success_rate_25mm': (chamfer_values < 0.025).mean() * 100   # < 25mm
                    })
        
        return pd.DataFrame(part_summary)


# =============================================================================
# DISTANCE COMPUTATION FUNCTIONS
# =============================================================================

def compute_chamfer_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """
    Compute bidirectional Chamfer distance between two point clouds (optimized)
    """
    # For small point clouds, use faster implementation
    if len(points_a) < 1000 and len(points_b) < 1000:
        # Use scipy's distance matrix for small clouds
        from scipy.spatial.distance import cdist
        
        # Distance from A to B
        distances_a_to_b = cdist(points_a, points_b)
        min_dist_a_to_b = np.min(distances_a_to_b, axis=1)
        mean_dist_a_to_b = np.mean(min_dist_a_to_b)
        
        # Distance from B to A  
        min_dist_b_to_a = np.min(distances_a_to_b, axis=0)
        mean_dist_b_to_a = np.mean(min_dist_b_to_a)
        
        return mean_dist_a_to_b + mean_dist_b_to_a
    
    else:
        # Use KDTree for larger point clouds
        tree_a = cKDTree(points_a)
        tree_b = cKDTree(points_b)
        
        # Distance from A to B
        distances_a_to_b, _ = tree_b.query(points_a)
        mean_dist_a_to_b = np.mean(distances_a_to_b)
        
        # Distance from B to A  
        distances_b_to_a, _ = tree_a.query(points_b)
        mean_dist_b_to_a = np.mean(distances_b_to_a)
        
        return mean_dist_a_to_b + mean_dist_b_to_a

def compute_hausdorff_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """
    Compute Hausdorff distance between two point clouds
    """
    try:
        # Directed Hausdorff distances
        hd_a_to_b = directed_hausdorff(points_a, points_b)[0]
        hd_b_to_a = directed_hausdorff(points_b, points_a)[0]
        
        # Symmetric Hausdorff distance
        hausdorff_dist = max(hd_a_to_b, hd_b_to_a)
        
        return hausdorff_dist
    except:
        # Fallback to max Chamfer distance
        tree_a = cKDTree(points_a)
        tree_b = cKDTree(points_b)
        
        distances_a_to_b, _ = tree_b.query(points_a)
        distances_b_to_a, _ = tree_a.query(points_b)
        
        return max(np.max(distances_a_to_b), np.max(distances_b_to_a))

def compute_rms_error(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """
    Compute Root Mean Square error between corresponding points
    Assumes point correspondence (same number of points in same order)
    """
    if len(points_a) != len(points_b):
        raise ValueError("Points must have correspondence for RMS computation")
    
    squared_distances = np.sum((points_a - points_b) ** 2, axis=1)
    rms_error = np.sqrt(np.mean(squared_distances))
    
    return rms_error

def compute_mae_error(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """
    Compute Mean Absolute Error between corresponding points
    """
    if len(points_a) != len(points_b):
        raise ValueError("Points must have correspondence for MAE computation")
    
    distances = np.linalg.norm(points_a - points_b, axis=1)
    mae_error = np.mean(distances)
    
    return mae_error

def compute_volume_error(input_vertices: np.ndarray, 
                        registered_vertices: np.ndarray, 
                        faces: np.ndarray) -> float:
    """
    Compute relative volume error between two meshes
    """
    try:
        if faces is None or len(faces) == 0:
            print("Warning: No faces provided for volume computation")
            return float('nan')
        
        # Validate vertex-face compatibility
        max_face_idx = faces.max()
        if max_face_idx >= len(input_vertices) or max_face_idx >= len(registered_vertices):
            print(f"Warning: Face indices ({max_face_idx}) exceed vertex count ({len(input_vertices)})")
            return float('nan')
        
        # Create meshes with validation
        input_mesh = trimesh.Trimesh(vertices=input_vertices, faces=faces, validate=True)
        registered_mesh = trimesh.Trimesh(vertices=registered_vertices, faces=faces, validate=True)
        
        # Check if meshes are watertight (required for volume computation)
        if not input_mesh.is_watertight or not registered_mesh.is_watertight:
            print("Warning: Meshes are not watertight, volume computation may be inaccurate")
            return float('nan')
        
        # Compute volumes
        vol_input = abs(input_mesh.volume)
        vol_registered = abs(registered_mesh.volume)
        
        # Check for valid volumes
        if vol_input <= 0 or vol_registered <= 0 or not np.isfinite(vol_input) or not np.isfinite(vol_registered):
            print(f"Warning: Invalid volumes - input: {vol_input}, registered: {vol_registered}")
            return float('nan')
        
        # Relative volume error
        volume_error = abs(vol_input - vol_registered) / vol_input
        
        return volume_error
        
    except Exception as e:
        print(f"Warning: Volume computation failed: {e}")
        return float('nan')

def compute_surface_area_error(input_vertices: np.ndarray, 
                              registered_vertices: np.ndarray, 
                              faces: np.ndarray) -> float:
    """
    Compute relative surface area error between two meshes
    """
    try:
        if faces is None or len(faces) == 0:
            print("Warning: No faces provided for surface area computation")
            return float('nan')
        
        # Validate vertex-face compatibility
        max_face_idx = faces.max()
        if max_face_idx >= len(input_vertices) or max_face_idx >= len(registered_vertices):
            print(f"Warning: Face indices ({max_face_idx}) exceed vertex count ({len(input_vertices)})")
            return float('nan')
        
        # Create meshes with validation
        input_mesh = trimesh.Trimesh(vertices=input_vertices, faces=faces, validate=True)
        registered_mesh = trimesh.Trimesh(vertices=registered_vertices, faces=faces, validate=True)
        
        # Compute surface areas
        area_input = input_mesh.area
        area_registered = registered_mesh.area
        
        # Check for valid areas
        if area_input <= 0 or area_registered <= 0 or not np.isfinite(area_input) or not np.isfinite(area_registered):
            print(f"Warning: Invalid areas - input: {area_input}, registered: {area_registered}")
            return float('nan')
        
        # Relative surface area error
        area_error = abs(area_input - area_registered) / area_input
        
        return area_error
        
    except Exception as e:
        print(f"Warning: Surface area computation failed: {e}")
        return float('nan')


# =============================================================================
# ANALYSIS AND REPORTING FUNCTIONS  
# =============================================================================

def print_evaluation_summary(results: Dict, detailed: bool = True):
    """
    Print a formatted summary of evaluation results
    """
    print(f"\n" + "="*60)
    print(f"REGISTRATION EVALUATION SUMMARY: {results['file_name']}")
    print(f"="*60)
    
    # Global metrics
    print(f"\nGLOBAL METRICS:")
    print(f"  Vertices: {results['num_vertices']:,}")
    print(f"  Chamfer Distance: {results['chamfer_distance']:.6f}")
    print(f"  Hausdorff Distance: {results['hausdorff_distance']:.6f}")
    print(f"  RMS Error: {results['rms_error']:.6f}")
    print(f"  MAE Error: {results['mae_error']:.6f}")
    print(f"  Volume Error: {results['volume_error']:.4%}")
    print(f"  Surface Area Error: {results['surface_area_error']:.4%}")
    
    if detailed:
        # Body region summary
        print(f"\nBODY REGION SUMMARY:")
        for region in BODY_PART_GROUPS.keys():
            chamfer_key = f'{region}_chamfer_mean'
            if chamfer_key in results:
                print(f"  {region.title()}: {results[chamfer_key]:.6f} ± {results[f'{region}_chamfer_std']:.6f}")
        
        # Individual body parts
        print(f"\nBODY PART DETAILS:")
        for part in ALL_SEGMENTATION_KEYS:
            chamfer_key = f'{part}_chamfer'
            if chamfer_key in results:
                print(f"  {part:15s}: {results[chamfer_key]:.6f}")

def save_results_to_csv(results_list: List[Dict], output_path: str):
    """
    Save evaluation results to CSV file
    """
    df = pd.DataFrame(results_list)
    df.to_csv(output_path, index=False)
    print(f"Results saved to: {output_path}")

def create_error_heatmap_data(evaluator: RegistrationEvaluator) -> pd.DataFrame:
    """
    Create data suitable for error heatmap visualization
    Returns DataFrame with files as rows and body parts as columns
    """
    df = evaluator.get_batch_summary()
    
    # Extract Chamfer distances for each body part
    heatmap_data = []
    
    for _, row in df.iterrows():
        file_data = {'file_name': row['file_name']}
        
        for part in ALL_SEGMENTATION_KEYS:
            chamfer_key = f'{part}_chamfer'
            if chamfer_key in row and not pd.isna(row[chamfer_key]):
                file_data[part] = row[chamfer_key]
            else:
                file_data[part] = np.nan
        
        heatmap_data.append(file_data)
    
    return pd.DataFrame(heatmap_data).set_index('file_name')

# =============================================================================
# STATISTICAL ANALYSIS FUNCTIONS
# =============================================================================

def compute_percentile_errors(evaluator: RegistrationEvaluator, 
                            percentiles: List[float] = [50, 75, 90, 95, 99]) -> Dict:
    """
    Compute percentile statistics for global and per-part errors
    """
    df = evaluator.get_batch_summary()
    
    percentile_stats = {}
    
    # Global metrics
    for metric in ['chamfer_distance', 'hausdorff_distance', 'rms_error']:
        if metric in df.columns:
            values = df[metric].dropna()
            if len(values) > 0:  # Check if we have any valid values
                metric_percentiles = {}
                for p in percentiles:
                    metric_percentiles[f'p{p}'] = np.percentile(values, p)
                percentile_stats[metric] = metric_percentiles
            else:
                print(f"Warning: No valid values for {metric}")
    
    # Per-part metrics
    for part in ALL_SEGMENTATION_KEYS:
        chamfer_key = f'{part}_chamfer'
        if chamfer_key in df.columns:
            values = df[chamfer_key].dropna()
            if len(values) > 0:  # Check if we have any valid values
                part_percentiles = {}
                for p in percentiles:
                    part_percentiles[f'p{p}'] = np.percentile(values, p)
                percentile_stats[part] = part_percentiles
            else:
                print(f"Warning: No valid values for {part}")
    
    return percentile_stats

def detect_mesh_units(vertices: np.ndarray) -> tuple:
    """
    Detect the likely units of a mesh based on its size
    Returns (suggested_units, scale_factor_to_mm)
    """
    # Compute bounding box dimensions
    bbox_size = np.max(vertices, axis=0) - np.min(vertices, axis=0)
    max_dimension = np.max(bbox_size)
    
    # Human body height is typically 1.5-2.0m
    if 1.2 < max_dimension < 2.5:
        return "meters", 1000.0  # Convert to mm
    elif 1200 < max_dimension < 2500:
        return "millimeters", 1.0  # Already in mm
    elif 120 < max_dimension < 250:
        return "centimeters", 10.0  # Convert to mm
    else:
        return "unknown", 1.0
    
def analyze_mesh_scale(input_vertices: np.ndarray, registered_vertices: np.ndarray):
    """
    Analyze and report mesh scale information
    """
    input_units, input_scale = detect_mesh_units(input_vertices)
    reg_units, reg_scale = detect_mesh_units(registered_vertices)
    
    input_bbox = np.max(input_vertices, axis=0) - np.min(input_vertices, axis=0)
    reg_bbox = np.max(registered_vertices, axis=0) - np.min(registered_vertices, axis=0)
    
    print(f"Input mesh: {input_bbox} ({input_units}, height: {np.max(input_bbox):.3f})")
    print(f"Registered mesh: {reg_bbox} ({reg_units}, height: {np.max(reg_bbox):.3f})")
    
    return input_units, input_scale, reg_units, reg_scale
    """
    Identify registration failure cases based on error thresholds
    """
    df = evaluator.get_batch_summary()
    
    # Define failure threshold as 95th percentile of Chamfer distance
    threshold = np.percentile(df['chamfer_distance'].dropna(), threshold_percentile)
    
    # Find failure cases
    failure_cases = df[df['chamfer_distance'] > threshold].copy()
    failure_cases = failure_cases.sort_values('chamfer_distance', ascending=False)
    
def identify_failure_cases(evaluator: RegistrationEvaluator, 
                          threshold_percentile: float = 95) -> pd.DataFrame:
    """
    Identify registration failure cases based on error thresholds
    """
    df = evaluator.get_batch_summary()
    
    if 'chamfer_distance' not in df.columns:
        print("Warning: No chamfer_distance column found")
        return pd.DataFrame()
    
    chamfer_values = df['chamfer_distance'].dropna()
    
    if len(chamfer_values) == 0:
        print("Warning: No valid chamfer distance values")
        return pd.DataFrame()
    
    # Define failure threshold as 95th percentile of Chamfer distance
    threshold = np.percentile(chamfer_values, threshold_percentile)
    
    # Find failure cases
    failure_cases = df[df['chamfer_distance'] > threshold].copy()
    
    if len(failure_cases) == 0:
        print("No failure cases identified")
        return pd.DataFrame()
    
    failure_cases = failure_cases.sort_values('chamfer_distance', ascending=False)
    
    # Select available columns
    available_cols = ['file_name']
    for col in ['chamfer_distance', 'hausdorff_distance', 'rms_error']:
        if col in failure_cases.columns:
            available_cols.append(col)
    
    return failure_cases[available_cols]

def compute_part_surface_area(input_part: np.ndarray, registered_part: np.ndarray, 
                             faces: np.ndarray, part_indices: np.ndarray) -> float:
    """
    Compute surface area for a specific body part
    """
    try:
        # Find faces that belong to this part
        part_faces = []
        for face in faces:
            # Check if all vertices of this face belong to the part
            if all(vertex_idx in part_indices for vertex_idx in face):
                # Remap face indices to local part indices
                local_face = [np.where(part_indices == vertex_idx)[0][0] for vertex_idx in face]
                part_faces.append(local_face)
        
        if len(part_faces) == 0:
            return np.nan
        
        part_faces = np.array(part_faces)
        part_mesh = trimesh.Trimesh(vertices=input_part, faces=part_faces, validate=False)
        return part_mesh.area
    except:
        return np.nan

def analyze_vertex_distribution(segmentation: Dict, total_vertices: int) -> pd.DataFrame:
    """
    Analyze how vertices are distributed across body parts
    """
    distribution_data = []
    
    for part_name, part_indices in segmentation.items():
        if len(part_indices) > 0:
            distribution_data.append({
                'body_part': part_name,
                'vertex_count': len(part_indices),
                'percentage': len(part_indices) / total_vertices * 100,
                'vertices_per_mm2': np.nan  # Will be filled if area is available
            })
    
    df = pd.DataFrame(distribution_data)
    df = df.sort_values('vertex_count', ascending=False)
    
    return df

def compute_weighted_body_region_metrics(part_metrics: Dict) -> Dict:
    """
    Compute body region metrics weighted by surface area and vertex count
    """
    region_metrics = {}
    
    for region_name, part_list in BODY_PART_GROUPS.items():
        # Collect metrics for parts in this region
        region_chamfer_values = []
        region_vertex_counts = []
        region_areas = []
        
        for part_name in part_list:
            chamfer_key = f'{part_name}_chamfer'
            count_key = f'{part_name}_vertex_count'
            area_key = f'{part_name}_surface_area'
            
            if chamfer_key in part_metrics:
                region_chamfer_values.append(part_metrics[chamfer_key])
                region_vertex_counts.append(part_metrics[count_key])
                
                area_val = part_metrics.get(area_key, np.nan)
                region_areas.append(area_val if not np.isnan(area_val) else 0)
        
        if region_chamfer_values:
            vertex_weights = np.array(region_vertex_counts)
            vertex_weights = vertex_weights / vertex_weights.sum()
            
            # Vertex-weighted average
            region_metrics[f'{region_name}_chamfer_vertex_weighted'] = np.average(
                region_chamfer_values, weights=vertex_weights
            )
            
            # Area-weighted average (if areas available)
            area_weights = np.array(region_areas)
            if area_weights.sum() > 0:
                area_weights = area_weights / area_weights.sum()
                region_metrics[f'{region_name}_chamfer_area_weighted'] = np.average(
                    region_chamfer_values, weights=area_weights
                )
            
            # Simple average (equal weight per part)
            region_metrics[f'{region_name}_chamfer_equal_weighted'] = np.mean(region_chamfer_values)
            
            region_metrics[f'{region_name}_total_vertices'] = sum(region_vertex_counts)
            region_metrics[f'{region_name}_total_area'] = sum(region_areas) if sum(region_areas) > 0 else np.nan
    
    return region_metrics
    """
    Convert error measurements to millimeters based on detected units
    """
    # Use the average scale factor (assuming both meshes should be in same units)
    scale_factor = (input_scale + reg_scale) / 2
    
    # Convert distance-based metrics
    distance_metrics = ['chamfer_distance', 'hausdorff_distance', 'rms_error', 'mae_error']
    
    for metric in distance_metrics:
        if metric in results and not pd.isna(results[metric]):
            results[f'{metric}_mm'] = results[metric] * scale_factor
    
    # Convert per-part metrics
    for part_name in ALL_SEGMENTATION_KEYS:
        for metric_type in ['chamfer', 'rms', 'mae']:
            key = f'{part_name}_{metric_type}'
            if key in results and not pd.isna(results[key]):
                results[f'{key}_mm'] = results[key] * scale_factor
    
    return results