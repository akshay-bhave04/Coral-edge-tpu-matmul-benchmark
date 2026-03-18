import time
import numpy as np
import tensorflow as tf
import os
from setting import *
from pycoral.utils.edgetpu import make_interpreter

# 1. SETUP DATA
size = SIZE
# Create random 8-bit matrices (Required for Coral)
mat_a = np.random.randint(0, 255, (size, size), dtype=np.uint8)
mat_b = np.random.randint(0, 255, (size, size), dtype=np.uint8)

# --- CPU BENCHMARK ---
print(f"\n--- Running {size}x{size} MatMul on CPU ---")
start_cpu = time.perf_counter()
# Standard NumPy math on CPU
_ = np.matmul(mat_a.astype(np.int8), mat_b.astype(np.int8))
#print(_[0,:5])
cpu_time1 = (time.perf_counter() - start_cpu) * 1000
print(f"CPU Time: {cpu_time1:.4f} ms\n")

#--- TENSORFLOW CPU BENCHMARK ---
#os.environ["CUDA_VISIBLE_DEVICE"] = "-1"
print(f" --- Running {size}x{size} MatMul on CPU using Tensorflow ---")
# Convert matrix to tensors
a_tensor = tf.constant(mat_a, dtype=tf.float32)
b_tensor = tf.constant(mat_b, dtype=tf.float32)
start_cpu = time.perf_counter()
result_cpu = tf.matmul(a_tensor, b_tensor)
#print(result_cpu[0,:5])
cpu_time2 = (time.perf_counter() - start_cpu)*1000
print(f"\nUsing Tensorflow CPU Time: {cpu_time2:.4f} ms")

# --- CORAL TPU BENCHMARK ---
model_tpu = 'matmul_1000_edgetpu.tflite'

try:
    print(f"\n--- Running {size}x{size} MatMul on Coral TPU ---")
    interpreter = make_interpreter(model_tpu)
    interpreter.allocate_tensors()
    
    input_idx = interpreter.get_input_details()[0]['index']
    output_idx = interpreter.get_output_details()[0]['index']

    # FIX: Reshape the input to include the 'Batch' dimension (1, 1000)
    # The TPU expects a 4D or 2D tensor with a leading 1
    input_data = np.expand_dims(mat_a[0], axis=0) 

    # Warm-up (Ensures the TPU is awake)
    interpreter.set_tensor(input_idx, input_data)
    interpreter.invoke()

    # Measure only the actual inference time
    start_tpu = time.perf_counter()
    interpreter.set_tensor(input_idx, input_data)
    interpreter.invoke()
    '''raw_result = interpreter.get_tensor(output_idx)
    output_details = interpreter.get_output_details()[0]
    scale, zero_point = output_details['quantization']
    if scale >0:
    	final_matrix = scale * (raw_result.astype(np.float32) - zero_point)
    else: 
    	final_matrix = raw_result
    print(final_matrix[0,:5])'''
    tpu_time = (time.perf_counter() - start_tpu) * 1000
    
    # numpy cpu vs tpu
    print(f"TPU Time: {tpu_time:.4f} ms")
    print(f"Coral Speedup Factor for Numpy cpu: {cpu_time1 / tpu_time:.4f}x")
    print(f"Coral Speedup Percentage: {(cpu_time1 - tpu_time)* 100/ tpu_time:.4f}%")
    
    # tensorflow cpu vs tpu
    print(f"TPU Time: {tpu_time:.4f} ms")
    print(f"Coral Speedup Factor for tensorflow cpu: {cpu_time2 / tpu_time:.4f}x")
    print(f"Coral Speedup Percentage: {(cpu_time2 - tpu_time)* 100/ tpu_time:.4f}%")

except Exception as e:
    print(f"TPU Error: {e}")
    print("Tip: Check if 'matmul_1000_edgetpu.tflite' exists in this folder.")
