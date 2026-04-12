import psutil
import GPUtil
import time
import sys
sys.path.append('/home/vchaurasia/projects/FastReg')
sys.path.append('/home/vchaurasia/projects/FastReg/scripts')
sys.path.append('/home/vchaurasia/projects/FastReg/utils_python')


import os
import sys 
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils_python')))


from utils_python.utils_slrum import *
  
# specifiy the path of the input mesh 


## main function for slrum 
 

    
###### main funciton done. function called below 
 


def monitor_resources():
    # Get initial memory
    process = psutil.Process()
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # Get GPU info
    try:
        gpus = GPUtil.getGPUs()
        if gpus:
            initial_gpu_memory = gpus[0].memoryUsed
        else:
            initial_gpu_memory = 0
    except:
        initial_gpu_memory = 0
    
    return initial_memory, initial_gpu_memory

print("Starting resource monitoring...")
start_time = time.time()
initial_cpu_mem, initial_gpu_mem = monitor_resources()




completed_jobs_file = "./scripts/completed_jobs.txt"

# Load already completed jobs into a set for fast lookup
if os.path.exists(completed_jobs_file):
    with open(completed_jobs_file, "r") as f:
        completed_jobs = set(line.strip() for line in f)
else:
    completed_jobs = set()

# Process all jobs in the list
with open("./scripts/job_list.txt", "r") as file:
    for line in file:
        person_id, pose_id = line.strip().split(",")
        job_key = f"{person_id},{pose_id}"

        # if job_key in completed_jobs:
        #     print(f"Skipping already completed job: {job_key}")
        #     continue

        print(f"Processing job: person_id = {person_id}, pose_id = {pose_id}")

        try:
            paths = setup_paths(person_id, pose_id)
            obj_file_name = paths['obj_file_name']
            config = Config(
                obj_file_name=obj_file_name,
                input_dir=paths['input_dir'],
                output_dir=paths['output_dir'],
                gender=paths['gender'],
                model_name='smplh'
            )
            config = Config(obj_file_name=obj_file_name,
                input_dir=paths['input_dir'], output_dir=paths['output_dir'], gender=paths['gender'], model_name='smplh' )

            main_for_slrum(config)

            # Your processing logic here, e.g., run_pipeline(config)
            # Assume it runs successfully:
            
            # Append job to completed file
            with open(completed_jobs_file, "a") as f_done:
                f_done.write(job_key + "\n")

        except Exception as e:
            print(f"Error processing {job_key}: {e}")

 




# main_for_slrum(config)
#         # Now you can use person_id and pose_id as needed


# # Your pipeline
# person_id = '002'
# pose_id = '03'
# paths = setup_paths(person_id, pose_id)
# obj_file_name = paths['obj_file_name']
# config = Config(
#     obj_file_name=paths['obj_file_name'],
#     input_dir=paths['input_dir'],
#     output_dir=paths['output_dir'],
#     gender=paths['gender'],
#     model_name='smplh'
# )





# main_for_slrum(config)

# # Final measurements
# end_time = time.time()
# final_cpu_mem, final_gpu_mem = monitor_resources()

# print(f"\n=== RESOURCE USAGE SUMMARY ===")
# print(f"Total time: {end_time - start_time:.2f} seconds")
# print(f"CPU Memory used: {final_cpu_mem - initial_cpu_mem:.2f} MB")
# print(f"GPU Memory used: {final_gpu_mem - initial_gpu_mem:.2f} MB")
# print(f"Peak CPU Memory: {final_cpu_mem:.2f} MB")