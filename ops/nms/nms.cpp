#include <torch/extension.h>
#include <vector>
#include <cmath>

// Squared Euclidean distance avoids an unnecessary square root.
inline float dist_sq(const float* p1, const float* p2, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = p1[i] - p2[i];
        sum += diff * diff;
    }
    return sum;
}

// Greedy radius-based NMS on CPU.
torch::Tensor nms_2d_points_cpp(torch::Tensor points, float radius) {
    TORCH_CHECK(points.dim() == 2, "Points must be a 2D tensor (N, D)");
    TORCH_CHECK(points.is_contiguous(), "Points tensor must be contiguous");
    
    TORCH_CHECK(points.device().is_cpu(), "points must be a CPU tensor");

    int64_t num_points = points.size(0);
    int64_t dim = points.size(1);
    
    if (num_points == 0) {
        return torch::zeros({0}, torch::dtype(torch::kBool));
    }

    const float* points_data = points.data_ptr<float>();
    float radius_sq = radius * radius;

    // uint8_t avoids vector<bool>'s packed-bit access overhead.
    std::vector<uint8_t> suppressed(num_points, 0);
    
    // O(N^2) greedy suppression.
    for (int64_t i = 0; i < num_points; ++i) {
        if (suppressed[i]) {
            continue;
        }

        const float* current_point = points_data + i * dim;

        for (int64_t j = i + 1; j < num_points; ++j) {
            if (suppressed[j]) {
                continue;
            }

            const float* other_point = points_data + j * dim;
            
            if (dist_sq(current_point, other_point, dim) < radius_sq) {
                suppressed[j] = 1;
            }
        }
    }

    auto keep_mask = torch::zeros({num_points}, torch::dtype(torch::kBool));
    bool* keep_mask_data = keep_mask.data_ptr<bool>();

    for (int64_t i = 0; i < num_points; ++i) {
        keep_mask_data[i] = !suppressed[i];
    }

    return keep_mask;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nms_2d", &nms_2d_points_cpp, "NMS 2D Points (CPU)");
}
