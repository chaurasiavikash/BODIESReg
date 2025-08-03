# import os
# import glob

# # Define input directory
# input_dir = 'input/colored_meshes'
# ply_folder = 'input/colored_meshes'
# output_dir = 'input/colored_meshes'

# # Get all PLY files
# ply_files = glob.glob(os.path.join(ply_folder, "*.ply"))
# total_files = len(ply_files)

# print(f"Found {total_files} PLY files")

# # Ensure we don't try to access more files than available
# num_files_to_save = min(445, total_files)

# # Get the first 445 file names (or fewer if total_files < 445)
# successful_files = [os.path.basename(ply_file) for ply_file in ply_files[:num_files_to_save]]

# # Save to a text file
# os.makedirs(output_dir, exist_ok=True)
# output_file = os.path.join(output_dir, 'first_445_files.txt')

# with open(output_file, 'w') as f:
#     for file_name in successful_files:
#         f.write(file_name + '\n')

# print(f"Saved {len(successful_files)} file names to {output_file}")


import os
import glob

# Define paths
input_dir = 'input/colored_meshes'
ply_folder = 'input/colored_meshes'
processed_files_path = 'input/colored_meshes/first_445_files.txt'
output_dir ='input/colored_meshes'

# Read the processed file names from first_445_files.txt
processed_files = set()
try:
    with open(processed_files_path, 'r') as f:
        processed_files = {line.strip() for line in f if line.strip()}
    print(f"Read {len(processed_files)} file names from {processed_files_path}")
except FileNotFoundError:
    print(f"Error: {processed_files_path} not found")
    exit(1)

# Get all PLY files in the colored_meshes folder
ply_files = glob.glob(os.path.join(ply_folder, "*.ply"))
all_ply_files = {os.path.basename(ply_file) for ply_file in ply_files}
print(f"Found {len(all_ply_files)} PLY files in {ply_folder}")

# Find files that are not in the processed list
unused_files = all_ply_files - processed_files
print(f"Found {len(unused_files)} unused PLY files")

# Save unused file names to a text file
os.makedirs(output_dir, exist_ok=True)
unused_files_path = os.path.join(output_dir, 'unused_files.txt')
with open(unused_files_path, 'w') as f:
    for file_name in sorted(unused_files):  # Sort for consistent output
        f.write(file_name + '\n')

print(f"Saved {len(unused_files)} unused file names to {unused_files_path}")

