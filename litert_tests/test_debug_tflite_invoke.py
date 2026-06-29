import numpy as np
import tensorflow as tf

model_path = "/tmp/tvm_litert_debug_model_0.tflite"

print("[test] TensorFlow version:", tf.__version__)
print("[test] loading model:", model_path)

interpreter = tf.lite.Interpreter(model_path=model_path)

print("[test] allocate_tensors")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("[test] input details:")
for item in input_details:
    print(item)

print("[test] output details:")
for item in output_details:
    print(item)

x = np.array([[1.0, -2.0, 3.0, -4.0]], dtype=np.float32)
y = np.array([[10.0, 20.0, -30.0, -40.0]], dtype=np.float32)

expected = np.maximum(x + y, 0.0)

interpreter.set_tensor(input_details[0]["index"], x)
interpreter.set_tensor(input_details[1]["index"], y)

print("[test] invoke")
interpreter.invoke()

out = interpreter.get_tensor(output_details[0]["index"])

print("[test] x =", x)
print("[test] y =", y)
print("[test] expected relu(x + y) =", expected)
print("[test] output =", out)

np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)

print("[test] PASS")