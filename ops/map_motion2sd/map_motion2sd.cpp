#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using ssize = py::ssize_t;
using int64 = long long;

constexpr double VEHICLE_LENGTH = 4.3;
constexpr double VEHICLE_WIDTH  = 1.8;
constexpr double PEDESTRIAN_SIZE = 0.5;
constexpr double CYCLIST_LENGTH = 1.9;
constexpr double CYCLIST_WIDTH  = 0.5;

std::vector<std::array<double, 2>> resample_line(
    const std::vector<std::array<double, 2>>& points,
    ssize num_samples) {
    if (num_samples <= 0) {
        return {};
    }

    if (points.size() < 2) {
        std::vector<std::array<double, 2>> zeros(num_samples, {0.0, 0.0});
        return zeros;
    }

    if (num_samples == 1) {
        return {points.front()};
    }

    const double last_index = static_cast<double>(points.size() - 1);
    const double step = last_index / static_cast<double>(num_samples - 1);
    std::vector<std::array<double, 2>> result(num_samples);

    for (ssize i = 0; i < num_samples; ++i) {
        const double position = static_cast<double>(i) * step;
        ssize left_index = static_cast<ssize>(std::floor(position));
        ssize right_index = static_cast<ssize>(std::ceil(position));
        double weight = position - static_cast<double>(left_index);

        if (right_index >= static_cast<ssize>(points.size())) {
            right_index = static_cast<ssize>(points.size()) - 1;
            weight = 0.0;
        }

        const auto& left_point = points[left_index];
        const auto& right_point = points[right_index];

        std::array<double, 2> interpolated{};
        for (int axis = 0; axis < 2; ++axis) {
            const double left_val = left_point[axis];
            const double right_val = right_point[axis];
            interpolated[axis] = left_val * (1.0 - weight) + right_val * weight;
        }
        result[i] = interpolated;
    }
    return result;
}

py::array_t<long long> make_edge_cartesian(ssize first_size, ssize second_size) {
    std::array<ssize, 2> shape{2, first_size * second_size};
    py::array_t<long long> edge_index(shape);
    auto view = edge_index.mutable_unchecked<2>();

    ssize cursor = 0;
    for (ssize i = 0; i < first_size; ++i) {
        for (ssize j = 0; j < second_size; ++j) {
            view(0, cursor) = static_cast<int64>(i);
            view(1, cursor) = static_cast<int64>(j);
            ++cursor;
        }
    }
    return edge_index;
}

py::array_t<long long> make_lane_agent_edges(ssize num_lanes, ssize num_agents) {
    std::array<ssize, 2> shape{2, num_lanes * num_agents};
    py::array_t<long long> edge_index(shape);
    auto view = edge_index.mutable_unchecked<2>();

    ssize cursor = 0;
    for (ssize lane = 0; lane < num_lanes; ++lane) {
        for (ssize agent = 0; agent < num_agents; ++agent) {
            view(0, cursor) = static_cast<int64>(lane);
            view(1, cursor) = static_cast<int64>(agent);
            ++cursor;
        }
    }
    return edge_index;
}

py::array_t<long long> make_dense_lane_indices(ssize num_lanes) {
    const ssize total = num_lanes * num_lanes;
    std::array<ssize, 2> shape{2, total};
    py::array_t<long long> index_array(shape);
    auto view = index_array.mutable_unchecked<2>();

    ssize cursor = 0;
    for (ssize src = 0; src < num_lanes; ++src) {
        for (ssize dst = 0; dst < num_lanes; ++dst) {
            view(0, cursor) = static_cast<int64>(src);
            view(1, cursor) = static_cast<int64>(dst);
            ++cursor;
        }
    }
    return index_array;
}

py::array_t<long long> make_one_hot(const std::vector<int64>& labels, ssize num_classes) {
    std::vector<ssize> shape{static_cast<ssize>(labels.size()), num_classes};
    py::array_t<long long> one_hot(shape);
    auto view = one_hot.mutable_unchecked<2>();

    for (ssize i = 0; i < static_cast<ssize>(labels.size()); ++i) {
        for (ssize c = 0; c < num_classes; ++c) {
            view(i, c) = 0;
        }
        const int64 label = labels[i];
        if (label >= 0 && label < num_classes) {
            view(i, label) = 1;
        }
    }
    return one_hot;
}

py::array_t<bool> make_bool_array(ssize length, bool value) {
    std::array<ssize, 1> shape{length};
    py::array_t<bool> arr(shape);
    auto view = arr.mutable_unchecked<1>();
    for (ssize i = 0; i < length; ++i) {
        view(i) = value;
    }
    return arr;
}

py::array_t<double> make_zero_agent_states(ssize num_agents, ssize features = 7) {
    std::array<ssize, 2> shape{num_agents, features};
    py::array_t<double> arr(shape);
    auto view = arr.mutable_unchecked<2>();
    for (ssize i = 0; i < num_agents; ++i) {
        for (ssize j = 0; j < features; ++j) {
            view(i, j) = 0.0;
        }
    }
    return arr;
}

} // namespace

py::list map_motion2SD_cpp(
    py::array_t<long long, py::array::c_style | py::array::forcecast> pts2poly_edge_index,
    py::array_t<double,    py::array::c_style | py::array::forcecast> map_pts,
    py::array_t<long long, py::array::c_style | py::array::forcecast> poly2poly_edge_index,
    py::array_t<long long, py::array::c_style | py::array::forcecast> poly2poly_type,
    py::array_t<uint8_t,   py::array::c_style | py::array::forcecast> map_validate_mask,
    py::array_t<double,    py::array::c_style | py::array::forcecast> pred_head,
    py::array_t<double,    py::array::c_style | py::array::forcecast> pred_pos,
    py::array_t<long long, py::array::c_style | py::array::forcecast> pred_type,
    py::array_t<uint8_t,   py::array::c_style | py::array::forcecast> pred_state,
    double dt = 0.1,
    ssize num_points_per_line = 20) {

    auto pts2poly = pts2poly_edge_index.unchecked<2>();
    auto map_points = map_pts.unchecked<3>();
    auto poly2poly = poly2poly_edge_index.unchecked<2>();
    auto poly_types = poly2poly_type.unchecked<1>();
    auto validate_mask = map_validate_mask.unchecked<2>();
    auto heads = pred_head.unchecked<2>();
    auto positions = pred_pos.unchecked<3>();
    auto agent_types = pred_type.unchecked<1>();
    auto states = pred_state.unchecked<2>();

    const ssize num_map_points = map_points.shape(0);
    const ssize num_time_steps = map_points.shape(1);
    const ssize num_agents = positions.shape(0);

    if (num_time_steps < 2) {
        throw std::runtime_error("map_motion2SD requires at least two timesteps.");
    }
    if (num_points_per_line < 1) {
        throw std::runtime_error("num_points_per_line must be positive.");
    }

    std::vector<std::vector<double>> speed(num_agents, std::vector<double>(num_time_steps, 0.0));
    for (ssize agent = 0; agent < num_agents; ++agent) {
        for (ssize t = 1; t < num_time_steps; ++t) {
            const double dx = positions(agent, t, 0) - positions(agent, t - 1, 0);
            const double dy = positions(agent, t, 1) - positions(agent, t - 1, 1);
            const double vel_norm = std::sqrt(dx * dx + dy * dy);
            speed[agent][t] = dt > 0.0 ? vel_norm / dt : 0.0;
        }
    }

    py::list batch_data;

    for (ssize t = 1; t < num_time_steps; ++t) {
        std::vector<ssize> valid_agents;
        valid_agents.reserve(num_agents);
        for (ssize agent = 0; agent < num_agents; ++agent) {
            if (states(agent, t) != 0) {
                valid_agents.push_back(agent);
            }
        }

        const ssize num_valid_agents = static_cast<ssize>(valid_agents.size());

        py::array_t<double> agent_state_array = make_zero_agent_states(num_valid_agents);
    std::vector<ssize> agent_type_shape{num_valid_agents, 3};
    py::array_t<long long> agent_type_one_hot(agent_type_shape);
        auto agent_state_view = agent_state_array.mutable_unchecked<2>();
        auto agent_type_view = agent_type_one_hot.mutable_unchecked<2>();

        for (ssize idx = 0; idx < num_valid_agents; ++idx) {
            const ssize agent = valid_agents[idx];

            agent_state_view(idx, 0) = positions(agent, t, 0);
            agent_state_view(idx, 1) = positions(agent, t, 1);
            agent_state_view(idx, 2) = speed[agent][t];
            agent_state_view(idx, 3) = std::cos(heads(agent, t));
            agent_state_view(idx, 4) = std::sin(heads(agent, t));

            const int64 type = agent_types(agent);
            double length = VEHICLE_LENGTH;
            double width = VEHICLE_WIDTH;
            if (type == 1) {
                length = PEDESTRIAN_SIZE;
                width = PEDESTRIAN_SIZE;
            } else if (type == 2) {
                length = CYCLIST_LENGTH;
                width = CYCLIST_WIDTH;
            }
            agent_state_view(idx, 5) = length;
            agent_state_view(idx, 6) = width;

            for (ssize c = 0; c < 3; ++c) {
                agent_type_view(idx, c) = 0;
            }
            if (type >= 0 && type < 3) {
                agent_type_view(idx, static_cast<ssize>(type)) = 1;
            }
        }

        std::vector<ssize> valid_point_indices;
        valid_point_indices.reserve(num_map_points);
        for (ssize i = 0; i < num_map_points; ++i) {
            if (validate_mask(i, t) != 0) {
                valid_point_indices.push_back(i);
            }
        }

        if (valid_point_indices.empty()) {
            py::dict data_dict;
            data_dict["valid"] = false;
            data_dict["num_lanes"] = 0;
            data_dict["num_agents"] = num_valid_agents;
            batch_data.append(data_dict);
            continue;
        }

        std::vector<int64> old_to_new(num_map_points, -1);
        std::vector<std::array<double, 2>> valid_points;
        valid_points.reserve(valid_point_indices.size());

        for (ssize new_idx = 0; new_idx < static_cast<ssize>(valid_point_indices.size()); ++new_idx) {
            const ssize original_idx = valid_point_indices[new_idx];
            old_to_new[original_idx] = static_cast<int64>(new_idx);
            valid_points.push_back({map_points(original_idx, t, 0), map_points(original_idx, t, 1)});
        }

        std::unordered_map<int64, std::vector<std::array<double, 2>>> polygon_to_points;
        std::unordered_set<int64> polygon_ids_set;

        const ssize num_edges = pts2poly.shape(1);
        for (ssize edge_idx = 0; edge_idx < num_edges; ++edge_idx) {
            const int64 point_id = pts2poly(0, edge_idx);
            const int64 polygon_id = pts2poly(1, edge_idx);
            if (point_id < 0 || point_id >= num_map_points) {
                continue;
            }
            const int64 remapped = old_to_new[static_cast<ssize>(point_id)];
            if (remapped >= 0) {
                polygon_to_points[polygon_id].push_back(valid_points[static_cast<ssize>(remapped)]);
                polygon_ids_set.insert(polygon_id);
            }
        }

        std::vector<int64> polygon_ids(polygon_ids_set.begin(), polygon_ids_set.end());
        std::sort(polygon_ids.begin(), polygon_ids.end());

        std::vector<std::vector<std::array<double, 2>>> resampled_lines;
        resampled_lines.reserve(polygon_ids.size());
        for (const int64 polygon_id : polygon_ids) {
            const auto& point_list = polygon_to_points[polygon_id];
            resampled_lines.push_back(resample_line(point_list, num_points_per_line));
        }

        const ssize num_lanes = static_cast<ssize>(resampled_lines.size());

    std::vector<ssize> lane_shape{num_lanes, num_points_per_line, 2};
    py::array_t<double> lane_points(lane_shape);
        auto lane_points_view = lane_points.mutable_unchecked<3>();
        for (ssize lane_idx = 0; lane_idx < num_lanes; ++lane_idx) {
            const auto& line = resampled_lines[static_cast<std::size_t>(lane_idx)];
            for (ssize sample_idx = 0; sample_idx < num_points_per_line; ++sample_idx) {
                lane_points_view(lane_idx, sample_idx, 0) = line[static_cast<std::size_t>(sample_idx)][0];
                lane_points_view(lane_idx, sample_idx, 1) = line[static_cast<std::size_t>(sample_idx)][1];
            }
        }

        std::unordered_map<int64, ssize> polygon_to_lane_index;
        for (ssize lane_idx = 0; lane_idx < num_lanes; ++lane_idx) {
            polygon_to_lane_index[polygon_ids[static_cast<std::size_t>(lane_idx)]] = lane_idx;
        }

        std::vector<std::pair<ssize, ssize>> lane_edges;
        lane_edges.reserve(poly2poly.shape(1));
        std::vector<int64> lane_edge_types;
        lane_edge_types.reserve(poly2poly.shape(1));

        const ssize poly_edge_count = poly2poly.shape(1);
        for (ssize edge_idx = 0; edge_idx < poly_edge_count; ++edge_idx) {
            const int64 src_poly = poly2poly(0, edge_idx);
            const int64 dst_poly = poly2poly(1, edge_idx);
            auto it_src = polygon_to_lane_index.find(src_poly);
            auto it_dst = polygon_to_lane_index.find(dst_poly);
            if (it_src != polygon_to_lane_index.end() && it_dst != polygon_to_lane_index.end()) {
                lane_edges.emplace_back(it_src->second, it_dst->second);
                lane_edge_types.push_back(poly_types(edge_idx));
            }
        }

        const ssize dense_edge_count = num_lanes * num_lanes;
        py::array_t<long long> lane_to_lane_index = make_dense_lane_indices(num_lanes);
    std::array<ssize, 1> lane_type_shape{dense_edge_count};
    py::array_t<long long> lane_to_lane_type(lane_type_shape);
        auto l2l_type_view = lane_to_lane_type.mutable_unchecked<1>();

        for (ssize i = 0; i < dense_edge_count; ++i) {
            l2l_type_view(i) = 0;
        }
        for (ssize lane_idx = 0; lane_idx < num_lanes; ++lane_idx) {
            const ssize diag = lane_idx * num_lanes + lane_idx;
            l2l_type_view(diag) = 5;
        }
        for (ssize edge_idx = 0; edge_idx < static_cast<ssize>(lane_edges.size()); ++edge_idx) {
            const auto& edge = lane_edges[static_cast<std::size_t>(edge_idx)];
            const ssize flat_index = edge.first * num_lanes + edge.second;
            if (flat_index >= 0 && flat_index < dense_edge_count) {
                l2l_type_view(flat_index) = lane_edge_types[static_cast<std::size_t>(edge_idx)];
            }
        }

        std::vector<int64> dense_types(static_cast<std::size_t>(dense_edge_count));
        for (ssize i = 0; i < dense_edge_count; ++i) {
            dense_types[static_cast<std::size_t>(i)] = l2l_type_view(i);
        }
        py::array_t<long long> lane_to_lane_type_one_hot = make_one_hot(dense_types, 6);

    std::array<ssize, 1> lane_partition_shape{num_lanes};
    py::array_t<bool> lane_partition_mask(lane_partition_shape);
        auto lane_partition_view = lane_partition_mask.mutable_unchecked<1>();
        for (ssize i = 0; i < num_lanes; ++i) {
            lane_partition_view(i) = false;
        }

        const ssize lane_to_agent_edge_count = (num_lanes > 0 && num_valid_agents > 0)
            ? num_lanes * num_valid_agents
            : 0;
        py::array_t<long long> lane_to_agent_index;
        if (lane_to_agent_edge_count > 0) {
            lane_to_agent_index = make_lane_agent_edges(num_lanes, num_valid_agents);
        } else {
            lane_to_agent_index = py::array_t<long long>(std::array<ssize, 2>{2, 0});
        }

        const ssize agent_to_agent_edge_count = (num_valid_agents > 0)
            ? num_valid_agents * num_valid_agents
            : 0;
        py::array_t<long long> agent_to_agent_index;
        if (agent_to_agent_edge_count > 0) {
            agent_to_agent_index = make_edge_cartesian(num_valid_agents, num_valid_agents);
        } else {
            agent_to_agent_index = py::array_t<long long>(std::array<ssize, 2>{2, 0});
        }

        py::array_t<bool> lane_to_lane_encoder_mask = make_bool_array(dense_edge_count, true);
        py::array_t<bool> lane_to_agent_encoder_mask = make_bool_array(lane_to_agent_edge_count, true);
        py::array_t<bool> agent_to_agent_encoder_mask = make_bool_array(agent_to_agent_edge_count, true);

        py::dict agent_dict;
        agent_dict["x"] = agent_state_array;
        agent_dict["type"] = agent_type_one_hot;

        py::dict lane_dict;
        lane_dict["x"] = lane_points;
        lane_dict["partition_mask"] = lane_partition_mask;

        py::dict lane_to_lane_dict;
        lane_to_lane_dict["edge_index"] = lane_to_lane_index;
        lane_to_lane_dict["type"] = lane_to_lane_type_one_hot;
        lane_to_lane_dict["encoder_mask"] = lane_to_lane_encoder_mask;

        py::dict lane_to_agent_dict;
        lane_to_agent_dict["edge_index"] = lane_to_agent_index;
        lane_to_agent_dict["encoder_mask"] = lane_to_agent_encoder_mask;

        py::dict agent_to_agent_dict;
        agent_to_agent_dict["edge_index"] = agent_to_agent_index;
        agent_to_agent_dict["encoder_mask"] = agent_to_agent_encoder_mask;

        py::dict data_dict;
        data_dict["num_lanes"] = num_lanes;
        data_dict["num_agents"] = num_valid_agents;
        data_dict["lg_type"] = 0;
        data_dict["agent"] = agent_dict;
        data_dict["lane"] = lane_dict;
        data_dict["num_agents_after_origin"] = 0;
        data_dict["num_lanes_after_origin"] = 0;
        data_dict["['lane', 'to', 'lane']"] = lane_to_lane_dict;
        data_dict["['lane', 'to', 'agent']"] = lane_to_agent_dict;
        data_dict["['agent', 'to', 'agent']"] = agent_to_agent_dict;
        data_dict["valid"] = (num_lanes > 0 && num_valid_agents > 0);

        batch_data.append(data_dict);
    }

    return batch_data;
}

PYBIND11_MODULE(map_motion2sd_cpp, m) {
    m.doc() = "Pure C++ implementation of map_motion2SD without Torch dependencies.";
    m.def(
        "map_motion2SD",
        &map_motion2SD_cpp,
        py::arg("pts2poly_edge_index"),
        py::arg("map_pts"),
        py::arg("poly2poly_edge_index"),
        py::arg("poly2poly_type"),
        py::arg("map_validate_mask"),
        py::arg("pred_head"),
        py::arg("pred_pos"),
        py::arg("pred_type"),
        py::arg("pred_state"),
        py::arg("dt") = 0.1,
        py::arg("num_points_per_line") = 20
    );
}