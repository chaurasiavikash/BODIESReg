# import os

# input_path = "./scripts/job_list.txt"
# output_path = "./scripts/job_list_with_x2.txt"
# scan_root = "/scratch/vchaurasia/SkinMeshes/"

# with open(input_path, "r") as f:
#     lines = [line.strip() for line in f if line.strip()]

# folders = sorted(set(line.split(",")[0] for line in lines))

# new_lines = []
# for folder in folders:
#     scan_dir = os.path.join(scan_root, folder, f"3DScan_{folder}")
#     if not os.path.isdir(scan_dir):
#         print(f"Warning: {scan_dir} does not exist, skipping.")
#         continue
#     for subfolder in sorted(os.listdir(scan_dir)):
#         subfolder_path = os.path.join(scan_dir, subfolder)
#         if os.path.isdir(subfolder_path):
#             prefix = f"3DScan_{folder}_"
#             if subfolder.startswith(prefix):
#                 pose = subfolder[len(prefix):]
#                 new_lines.append(f"{folder},{pose}")

# with open(output_path, "w") as f:
#     for line in new_lines:
#         f.write(line + "\n")

# print(f"New job list with _x2 and all poses saved to {output_path}")

input_path = "./scripts/job_list_with_x2.txt"
output_path = "./scripts/job_list_only_02.txt"

new_lines = []
with open(input_path, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        folder, pose = line.split(",")
        # Accept '02' or '02_x2' only
        if pose.startswith("02"):
            new_lines.append(line)

with open(output_path, "w") as f:
    for line in new_lines:
        f.write(line + "\n")

print(f"Filtered job list with only 02/02_x2 saved to {output_path}")