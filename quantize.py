import os
from onnxruntime.quantization import quantize_dynamic, QuantType

def quantize_model():
    print("Starting INT8 Quantization Process...")
    
    # 1. Define your input and output files
    model_fp32 = 'best.onnx'
    model_int8 = 'best_int8.onnx'

    # Check if the original model exists
    if not os.path.exists(model_fp32):
        print(f"Error: {model_fp32} not found. Make sure it's in the same folder.")
        return

    # 2. Run Dynamic Quantization
    # This maps the 32-bit weights (Float) to 8-bit weights (Integer)
    quantize_dynamic(
        model_input=model_fp32,
        model_output=model_int8,
        weight_type=QuantType.QUInt8
    )

    # 3. Calculate and display the compression metrics for your README
    size_fp32 = os.path.getsize(model_fp32) / (1024 * 1024)
    size_int8 = os.path.getsize(model_int8) / (1024 * 1024)

    print("\n--- Quantization Complete ---")
    print(f"Original FP32 Size: {size_fp32:.2f} MB")
    print(f"Quantized INT8 Size: {size_int8:.2f} MB")
    print(f"Total Compression: {((size_fp32 - size_int8) / size_fp32) * 100:.1f}%")

if __name__ == "__main__":
    quantize_model()