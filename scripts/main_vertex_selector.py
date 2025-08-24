
from utils_python.utils_main import *

from utils_python.utils_vertex_selection import *

  
# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs


## specify the path of the input mesh 
output_dir = "/home/vikash/Documents/FastReg/support_data/pretrained_models/"
gender = "female"
model_name = "smplh"

config = Config(obj_file_name= "", input_dir="", output_dir = output_dir,gender=gender, model_name=model_name)

# specifiy the path of the input mesh 
 
def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    custom_parameter, _, smpl_vertices  = load_amass_parameters(config, bm)



    # ## loading custom parameters and generating mesh
    # custom_parameter_path = "/home/vikash/Documents/FastReg/support_data/pretrained_models/sit_parameters.pt"
    # custom_parameter = torch.load(custom_parameter_path)  # loaded the torch variable parameters
    
    body_output = bm(**custom_parameter)
    custom_mesh = trimesh.Trimesh(
            vertices=c2c(body_output.v[0]), 
            faces=faces, 
            vertex_colors=np.tile(colors['red'], (6890, 1))
        )
    
    smpl_vertices = custom_mesh.vertices

    


    selector = VertexSelector(smpl_vertices)
    selected_indices = selector.run()

    ## saving the selected indices 

    #file_path = os.path.join(config.results_dir, f"noisy_indices_sit_pose_{gender}_{model_name}.npy")
    file_path = os.path.join(config.results_dir, f"noisy_indices_A_pose_{gender}_{model_name}.npy")
    np.save(file_path, selected_indices)
 
   

      
    
if __name__ == "__main__":
    main()