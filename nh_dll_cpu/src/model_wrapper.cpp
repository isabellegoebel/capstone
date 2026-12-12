#include "model_wrapper.h"
#include <iostream>
#include <vector>

extern "C" {

ModelHandle* load_model(const char* model_path) {
    auto handle = new ModelHandle();
    try {
        handle->module = torch::jit::load(model_path);
        handle->module.eval();
    }
    catch (const c10::Error& e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        delete handle;
        return nullptr;
    }
    return handle;
}

void run_inference(
    ModelHandle* handle,
    float* input_data,
    int B,
    int T,
    int F,
    float* output_data
) {
    if (!handle) {
        std::cerr << "Model handle is null!" << std::endl;
        return;
    }

    // Tensor shape: (B, T, F)
    std::vector<int64_t> sizes = { B, T, F };
    torch::Tensor input_tensor = torch::from_blob(
        input_data,
        sizes,
        torch::TensorOptions().dtype(torch::kFloat32)
    ).clone();

    torch::NoGradGuard guard;
    torch::Tensor output;

    try {
        output = handle->module.forward({ input_tensor }).toTensor();
    }
    catch (const std::exception& e) {
        std::cerr << "Forward error: " << e.what() << std::endl;
        return;
    }

    int total = B * T;  // since output_dim = 1
    float* out_ptr = output.data_ptr<float>();

    for (int i = 0; i < total; i++) {
        float val = out_ptr[i];
        output_data[i] = (val < 0.0f) ? 0.0f : val;  // clip negatives to zero
    }
}

void free_model(ModelHandle* handle) {
    delete handle;
}

}
