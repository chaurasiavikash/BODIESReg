from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_pose_editor import *
from utils_python.utils_vertex_selection import *

class ManualRegPipeline:
    """
    Manual registration pipeline with GUI interactions for precise human mesh registration.
    Designed for interactive processing with manual alignment, pose editing, and correspondence selection.
    """
    
    def __init__(self, verbose=1, num_iterations=3000, downsampling=None):
        """
        Initialize manual pipeline with global settings.
        
        Args:
            verbose: 0=silent, 1=show output and visualizations
            num_iterations: Number of optimization iterations
            downsampling: Vertex count for downsampling (None=no downsampling)
        """
        self.verbose = verbose
        self.num_iterations = num_iterations
        self.downsampling = downsampling
        
        # Pipeline state
        self.bm = None
        self.faces = None
        self.config = None
        
    def setup_config(self, obj_file_name, input_dir, output_dir, gender, model_name):
        """
        Setup configuration for current processing task.
        
        Args:
            obj_file_name: Name of the input mesh file
            input_dir: Directory containing input file
            output_dir: Directory for output files
            gender: 'male', 'female', or 'neutral'
            model_name: 'smpl', 'smplh', or 'smplx'
            
        Returns:
            config: Configuration object
        """
        self.config = Config(
            obj_file_name=obj_file_name, 
            input_dir=input_dir, 
            output_dir=output_dir,
            gender=gender, 
            model_name=model_name
        )
        return self.config
    
    def step1_load_parameters(self):
        """Step 1: Load SMPL model and initial parameters."""
        if self.verbose >= 1:
            print("################################")
            print('Step 1: Loading parameters')
            print("################################")
        
        # Load model
        self.bm, self.faces = load_body_model(self.config)
        
        # Load initial parameters
        body_params, _, smpl_vertices0 = load_amass_parameters(self.config, self.bm)
        
        # Handle downsampling if requested
        if self.downsampling is not None:
            downsample_mesh(self.config.obj_file, self.downsampling, self.config.downsampled_file)
            self.config.obj_file = self.config.downsampled_file
            
        return body_params, smpl_vertices0
    
    def step2_align_mesh(self, smpl_vertices0):
        """Step 2: Align input mesh to template mesh."""
        if self.verbose >= 1:
            print("################################")
            print('Step 2: Aligning input mesh to template mesh')
            print("################################")
        
        aligned_input_vertices, original_vertices, _, transformed_mesh, original_faces, transformation = \
            load_align_and_transform_mesh_with_mass_preservation(self.config, smpl_vertices0)
        
        return aligned_input_vertices, original_vertices, transformed_mesh, original_faces, transformation
    
    def step3_optimize_translation(self, aligned_input_vertices, body_params):
        """Step 3: Optimize translation parameters."""
        if self.verbose >= 1:
            print("################################")
            print('Step 3: Optimizing translation')
            print("################################")
        
        optimized_params = optimize_body_parameters(
            aligned_input_vertices,
            body_params,
            self.bm,
            ['trans'],
            num_iterations=300,
            learning_rate=0.1
        )
        
        # Generate mesh with optimized parameters
        body_output = self.bm(**body_params)
        optimized_mesh = trimesh.Trimesh(
            vertices=c2c(body_output.v[0]),
            faces=self.faces,
            vertex_colors=np.tile(colors['red'], (6890, 1))
        )
        smpl_vertices = optimized_mesh.vertices
        
        return optimized_params, smpl_vertices, body_output
    
    def step4_manual_alignment_gui(self, aligned_input_vertices, smpl_vertices0, transformed_mesh):
        """Step 4: Manual alignment using GUI (INTERACTIVE)."""
        if self.verbose >= 1:
            print("################################")
            print('Step 4: Manual alignment using GUI')
            print("################################")
        
        # Create the alignment GUI
        aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0)
        
        # Run the GUI and get the aligned vertices (BLOCKS FOR USER INTERACTION)
        _, transformation_UI = aligner.run()
        
        # Apply transformation to mesh
        transformed_mesh, aligned_input_vertices = apply_transformation_to_mesh_UI(self.config,transformed_mesh,transformation_UI,target_count = 10000)

        
        return aligned_input_vertices, transformed_mesh, transformation_UI
    
    def step5_pose_editing_gui(self, aligned_input_vertices, body_output, optimized_params):
        """Step 5: Manual pose editing using GUI (INTERACTIVE)."""
        if self.verbose >= 1:
            print("################################")
            print('Step 5: Manual pose editing')
            print("################################")
        
        # Create SMPL landmarks dictionary
        smpl_landmarks = create_smpl_dictionary(body_output)
        
        # Launch interactive pose editor (BLOCKS FOR USER INTERACTION)
        edited_landmarks = edit_smpl_joints(
            point_cloud_vertices=aligned_input_vertices,
            smpl_landmarks=smpl_landmarks
        )
        
        # Print edited joint positions
        if self.verbose >= 1:
            print("Edited joint positions:")
            for idx, point in edited_landmarks['points'].items():
                print(f"Joint {idx}: {point}")
        
        # Optimize pose using VPoser
        optimized_params = run_with_memory_cleanup(
            estimate_pose_and_update_body_params_LBFGS,
            edited_landmarks,
            optimized_params,
            self.config,
            device=comp_device
        )
        
        # Generate mesh with optimized parameters
        body_output = self.bm(**optimized_params)
        optimized_mesh = trimesh.Trimesh(
            vertices=c2c(body_output.v[0]),
            faces=self.faces,
            vertex_colors=np.tile(colors['red'], (6890, 1))
        )
        smpl_vertices = optimized_mesh.vertices
        
        # Visualize results if verbose
        if self.verbose >= 1:
            visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=self.verbose)
        
        return optimized_params, smpl_vertices, body_output
    
    def step6_manual_correspondence_selection(self, aligned_input_vertices, smpl_vertices):
        """Step 6: Manual correspondence selection using GUI (INTERACTIVE)."""
        if self.verbose >= 1:
            print("################################")
            print('Step 6: Manual correspondence selection')
            print("################################")
        
        # Launch correspondence selector GUI (BLOCKS FOR USER INTERACTION)
        selector = CorrespondenceSelector(aligned_input_vertices, smpl_vertices)
        correspondences = selector.run()
        
        return correspondences
    
    def step7_optimize_full_body(self, aligned_input_vertices, optimized_params, correspondences):
        """Step 7: Optimize full body parameters using manual correspondences."""
        if self.verbose >= 1:
            print("################################")
            print('Step 7: Optimizing full body parameters')
            print("################################")
        
        # Registration mode
        register = "full"
        
        # Optimize with manual correspondences
        optimized_params = optimize_body_parameters(
            aligned_input_vertices,
            optimized_params,
            self.bm,
            self.config.to_optimize['first_stage'],
            segmentation_indices=None,
            register=register,
            correspondences=correspondences,
            num_iterations=self.num_iterations,
            learning_rate=0.05,
            param_weights=self.config.param_weights
        )
        
        # Generate optimized mesh
        body_output = self.bm(**optimized_params)
        optimized_mesh = trimesh.Trimesh(
            vertices=c2c(body_output.v[0]),
            faces=self.faces,
            vertex_colors=np.tile(colors['red'], (6890, 1))
        )
        smpl_vertices = optimized_mesh.vertices
        
        # Visualize results after full optimization
        if self.verbose >= 1:
            print('Shapes after full optimization')
            visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=self.verbose)
        
        return optimized_params, smpl_vertices
    
    def step8_establish_dense_correspondence(self, smpl_vertices, transformed_mesh):
        """Step 8: Establish dense correspondence between meshes."""
        if self.verbose >= 1:
            print("################################")
            print('Step 8: Establishing dense correspondence')
            print("################################")
        
        dense_aligned_input_vertices = np.asarray(transformed_mesh.vertices)
        
        # Find correspondence using spatial filtering
        correspondence = spatial_filter_correspondence(
            smpl_vertices,
            dense_aligned_input_vertices,
            scale_factor=50.0
        )
        
        # Extract corresponding vertices
        target_vertices = dense_aligned_input_vertices[correspondence]
        
        return correspondence, target_vertices, dense_aligned_input_vertices
    
    def step9_finetune_parameters(self, target_vertices, optimized_params):
        """Step 9: Fine-tune parameters using dense correspondence."""
        if self.verbose >= 1:
            print("################################")
            print('Step 9: Fine-tuning parameters using correspondence')
            print("################################")
        
        optimized_params = finetune_optimized_body_parameters(
            target_vertices,
            optimized_params,
            self.bm,
            self.config.to_optimize['first_stage'],
            num_iterations=1000,
            learning_rate=0.005
        )
        
        return optimized_params
    
    def step10_save_results(self, optimized_params, aligned_input_vertices, smpl_vertices):
        """Step 10: Save optimized parameters and visualize final results."""
        if self.verbose >= 1:
            print("################################")
            print('Step 10: Saving results')
            print("################################")
        
        # Save optimized parameters
        if self.verbose >= 1:
            print('Parameter file path:', self.config.parameter_file)
        torch.save(optimized_params, self.config.parameter_file)
        
        # Final visualization
        if self.verbose >= 1:
            visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, 
                                           shift_distance=0.3, verbose=self.verbose)
        
        return optimized_params
    
    def step11_evaluate_and_save_correspondence(self, optimized_params, smpl_vertices, dense_aligned_input_vertices, 
                                              aligned_input_vertices, original_vertices, 
                                              correspondence, transformation,transformation_UI):
        """Step 11: Evaluate correspondence quality and save final results."""
        if self.verbose >= 1:
            print("################################")
            print('Step 11: Evaluating correspondence quality')
            print("################################")
        
        # Re-establish correspondence for evaluation
        correspondence = spatial_filter_correspondence(
            smpl_vertices,
            dense_aligned_input_vertices,
            scale_factor=50.0
        )
        
        if self.verbose >= 1:
            print("################################")
            print('Step 12: Saving registered mesh and joints')
            print("################################")
        
        # Save correspondence and transformations
        original_target_vertices = original_vertices[correspondence]
        smpl_to_original(self.bm, optimized_params, smpl_vertices, aligned_input_vertices,
                        original_target_vertices, correspondence, transformation, self.config, transformation_UI=transformation_UI,
                        verbose=self.verbose)
        
        if self.verbose >= 1:
            print("Correspondence saved as correspondence.npy")
        
        # Visualize correspondence quality
        visualize_correspondence_quality(
            smpl_vertices,
            dense_aligned_input_vertices,
            correspondence,
            output_path=self.config.error_file,
            verbose=self.verbose
        )
        
        return correspondence
    
    def process_manual(self, obj_file_name, input_dir, output_dir, gender, model_name):
        """
        Process a single mesh file through the complete manual registration pipeline.
        
        Args:
            obj_file_name: Name of the input mesh file
            input_dir: Directory containing input file
            output_dir: Directory for output files
            gender: 'male', 'female', or 'neutral'
            model_name: 'smpl', 'smplh', or 'smplx'
            
        Returns:
            dict: Results including optimized parameters and correspondence
        """
        try:
            # Setup
            self.setup_config(obj_file_name, input_dir, output_dir, gender, model_name)
            
            # Execute pipeline steps
            body_params, smpl_vertices0 = self.step1_load_parameters()
            
            aligned_input_vertices, original_vertices, transformed_mesh, original_faces, transformation = \
                self.step2_align_mesh(smpl_vertices0)
            
            optimized_params, smpl_vertices, body_output = \
                self.step3_optimize_translation(aligned_input_vertices, body_params)
            
            # INTERACTIVE STEP: Manual alignment GUI
            aligned_input_vertices, transformed_mesh, transformation_UI = \
                self.step4_manual_alignment_gui(aligned_input_vertices, smpl_vertices0, transformed_mesh)
            
            # INTERACTIVE STEP: Manual pose editing GUI
            optimized_params, smpl_vertices, body_output = \
                self.step5_pose_editing_gui(aligned_input_vertices, body_output, optimized_params)
            
            # INTERACTIVE STEP: Manual correspondence selection GUI
            correspondences = self.step6_manual_correspondence_selection(aligned_input_vertices, smpl_vertices)
            
            optimized_params, smpl_vertices = \
                self.step7_optimize_full_body(aligned_input_vertices, optimized_params, correspondences)
            
            correspondence, target_vertices, dense_aligned_input_vertices = \
                self.step8_establish_dense_correspondence(smpl_vertices, transformed_mesh)
            
            optimized_params = self.step9_finetune_parameters(target_vertices, optimized_params)
            
            optimized_params = self.step10_save_results(optimized_params, aligned_input_vertices, smpl_vertices)
             
            final_correspondence = self.step11_evaluate_and_save_correspondence(optimized_params,
                smpl_vertices, dense_aligned_input_vertices, aligned_input_vertices,
                original_vertices, correspondence, transformation,transformation_UI)
            
            if self.verbose >= 1:
                print(f"✅ Successfully processed: {obj_file_name}")
            
            return {
                'success': True,
                'optimized_params': optimized_params,
                'correspondence': final_correspondence,
                'smpl_vertices': smpl_vertices,
                'config': self.config
            }
            
        except Exception as e:
            if self.verbose >= 1:
                print(f"❌ Error processing {obj_file_name}: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'obj_file_name': obj_file_name
            }


# Convenience function for backward compatibility and ease of use
def process_manual_mesh(obj_file_name, input_dir, output_dir, gender, model_name, 
                       verbose=1, num_iterations=3000, downsampling=None):
    """
    Convenience function to process a single mesh with manual registration.
    """
    pipeline = ManualRegPipeline(verbose=verbose, num_iterations=num_iterations, 
                                downsampling=downsampling)
    return pipeline.process_manual(obj_file_name, input_dir, output_dir, gender, model_name)


# Example usage (replace your current main execution)
if __name__ == "__main__":
    # Define your file selection (from your original code)
    obj_list = ['3DScan_118_03_mesh_open.obj', "3DScan_107_03_x2_mesh_open.obj",
                "3DScan_010_03_mesh_open.obj", "3DScan_009_03_mesh_open.obj"]
    gender_list = ["male", "male", "female", "female"]
    
    # Select specific file (your original logic)
    obj_file_name = obj_list[3]  # Select the fourth object from the list
    gender = gender_list[3]     # Select the corresponding gender
    
    # Alternative file specification (from your commented sections)
    input_dir = "/home/vikash/Documents/FastReg/input/colored_meshes/"
    output_dir = '/home/vikash/Desktop'
    obj_file_name = "s04_Grab_5_person0_frame0.ply"
    # gender = 'female'  # Uncomment if needed
    
    # Pipeline settings
    model_name = 'smplh'
    verbose = 1
    num_iterations = 3000
    downsampling = None
    
    # Method 1: Using the convenience function (most similar to your current code)
    result = process_manual_mesh(
        obj_file_name=obj_file_name,
        input_dir=input_dir,
        output_dir=output_dir,
        gender=gender,
        model_name=model_name,
        verbose=verbose,
        num_iterations=num_iterations,
        downsampling=downsampling
    )
    
    # Method 2: Using the pipeline class directly (more control)
    # pipeline = ManualRegPipeline(verbose=verbose, num_iterations=num_iterations, downsampling=downsampling)
    # result = pipeline.process_manual(obj_file_name, input_dir, output_dir, gender, model_name)