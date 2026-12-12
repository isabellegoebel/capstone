#pragma once
#include <torch/script.h>

extern "C" {

// Holds the JIT model
struct ModelHandle {
    torch::jit::script::Module module;
};

// Load TorchScript model
__declspec(dllexport)
ModelHandle* load_model(const char* model_path);

// Run inference on a batch
__declspec(dllexport)
void run_inference(
    ModelHandle* handle,
    float* input_data,
    int B,      // batch size
    int T,      // sequence length
    int F,      // features
    float* output_data
);

// Free memory
__declspec(dllexport)
void free_model(ModelHandle* handle);

}
