import subprocess

subprocess.run(["python", "split_4d_to_3d.py"])
subprocess.run(["python", "predict_all_frames.py"])
subprocess.run(["python", "merge_frames_to_4d.py"])
