import tensorflow as tf
import numpy as np
from setting import *
size = SIZE
# Define a simple model that performs Matrix Multiplication
# We use a Dense layer with 1000 units and no bias to simulate MatMul
model = tf.keras.Sequential([
    tf.keras.layers.InputLayer(input_shape=(size,)),
    tf.keras.layers.Dense(size, use_bias=False)
])

# Coral requires Representative Data for quantization
def representative_data_gen():
    for _ in range(100):
        data = np.random.rand(1, size).astype(np.float32)
        yield [data]

# Convert to Quantized TFLite (Requirement for Edge TPU)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8

tflite_model = converter.convert()

with open('matmul_1000_edgetpu.tflite', 'wb') as f:
    f.write(tflite_model)
print("Quantized model created: matmul_1000_edgetpu.tflite")
