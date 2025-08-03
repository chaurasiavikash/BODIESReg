# import os

# # Define input and output directories
# results_dir = '/home/vikash/Documents/FastReg/results/'
# output_dir = 'input/colored_meshes'
# output_file = os.path.join(output_dir, 'completed_human3D_files.txt')

# # Create output directory if it doesn't exist
# os.makedirs(output_dir, exist_ok=True)

# # Get list of folders starting with 's' in results_dir
# folders = [f for f in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, f)) and f.startswith('s')]

# # Add '.ply' extension to each folder name
# ply_files = [f + '.ply' for f in folders]

# # Write to output file
# with open(output_file, 'w') as f:
#     for ply_file in ply_files:
#         f.write(ply_file + '\n')

# print(f"Saved {len(ply_files)} file names to {output_file}")


import os

# Define directories and files
results_dir = '/home/vikash/Documents/FastReg/results/'
input_dir = 'input/colored_meshes'
input_text_file = os.path.join(input_dir, 'completed_human3D_files.txt')
output_text_file = os.path.join(input_dir, 'missing_aligned_vertices.txt')

# Create output directory if it doesn't exist
os.makedirs(input_dir, exist_ok=True)

# Read .ply file names from completed_human3D_files.txt
ply_files = []
with open(input_text_file, 'r') as f:
    ply_files = [line.strip() for line in f if line.strip().endswith('.ply')]

# List to store folders missing aligned_vertices.npy
missing_folders = []

# Check each folder for aligned_vertices.npy
for ply_file in ply_files:
    # Get folder name by removing .ply
    folder_name = ply_file.replace('.ply', '')
    # Construct path to aligned_vertices.npy
    npy_file_path = os.path.join(results_dir, folder_name, 'aligned_vertices.npy')
    
    # Check if file exists
    if not os.path.exists(npy_file_path):
        a=1
    else:
        missing_folders.append(folder_name)
# Save missing folder names to output text file
with open(output_text_file, 'w') as f:
    for folder in missing_folders:
        f.write(folder + '\n')

print(f"Found {len(missing_folders)} folders missing aligned_vertices.npy")
print(f"Saved missing folder names to {output_text_file}")





#### finding out erroneous files 
