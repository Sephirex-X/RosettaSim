import jax.numpy as jnp
from jax import Array
from typing import Tuple


NUM_VERTICES_IN_BOX = 4


def minkowski_sum_of_box_and_box_points(box1_points: Array, 
                                        box2_points: Array) -> Array:
    """Batched Minkowski sum of two boxes (counter-clockwise corners in xy)."""
    point_order_1 = jnp.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=jnp.int32)
    point_order_2 = jnp.array([0, 1, 1, 2, 2, 3, 3, 0], dtype=jnp.int32)

    box1_start_idx, downmost_box1_edge_direction = _get_downmost_edge_in_box(
        box1_points)
    box2_start_idx, downmost_box2_edge_direction = _get_downmost_edge_in_box(
        box2_points)

    condition = (cross_product_2d(downmost_box1_edge_direction, downmost_box2_edge_direction) >= 0.)
    
    box1_point_order = jnp.where(condition[:, None], point_order_2, point_order_1)
    box1_point_order = (box1_point_order + box1_start_idx) % NUM_VERTICES_IN_BOX
    
    # Equivalent of torch.gather using advanced indexing
    batch_indices = jnp.arange(box1_points.shape[0])[:, None]
    ordered_box1_points = box1_points[batch_indices, box1_point_order]

    box2_point_order = jnp.where(condition[:, None], point_order_1, point_order_2)
    box2_point_order = (box2_point_order + box2_start_idx) % NUM_VERTICES_IN_BOX
    ordered_box2_points = box2_points[batch_indices, box2_point_order]

    minkowski_sum = ordered_box1_points + ordered_box2_points

    return minkowski_sum


def signed_distance_from_point_to_convex_polygon(query_points: Array, polygon_points: Array) -> Array:
    """Finds the signed distances from query points to convex polygons."""
    tangent_unit_vectors, normal_unit_vectors, edge_lengths = _get_edge_info(
        polygon_points)

    query_points_expanded = jnp.expand_dims(query_points, 1)
    vertices_to_query_vectors = query_points_expanded - polygon_points
    vertices_distances = jnp.linalg.norm(vertices_to_query_vectors, axis=-1)

    edge_signed_perp_distances = jnp.sum(-normal_unit_vectors * vertices_to_query_vectors, axis=-1)

    is_inside = jnp.all(edge_signed_perp_distances <= 0, axis=-1)

    projection_along_tangent = jnp.sum(tangent_unit_vectors * vertices_to_query_vectors, axis=-1)
    projection_along_tangent_proportion = projection_along_tangent / edge_lengths

    is_projection_on_edge = (projection_along_tangent_proportion >= 0.) & (
                             projection_along_tangent_proportion <= 1.)

    edge_perp_distances = jnp.abs(edge_signed_perp_distances)
    edge_distances = jnp.where(is_projection_on_edge, edge_perp_distances, jnp.inf)

    edge_and_vertex_distance = jnp.concatenate([edge_distances, vertices_distances], axis=-1)
    min_distance = jnp.min(edge_and_vertex_distance, axis=-1)

    signed_distances = jnp.where(is_inside, -min_distance, min_distance)

    return signed_distances


def _get_downmost_edge_in_box(box: Array) -> Tuple[Array, Array]:
    """Finds the downmost (lowest y-coordinate) edge in the box."""
    downmost_vertex_idx = jnp.argmin(box[..., 1], axis=-1, keepdims=True)

    batch_indices = jnp.arange(box.shape[0])[:, None]
    edge_start_vertex = box[batch_indices, downmost_vertex_idx]
    
    edge_end_idx = (downmost_vertex_idx + 1) % NUM_VERTICES_IN_BOX
    edge_end_vertex = box[batch_indices, edge_end_idx]
    
    downmost_edge = edge_end_vertex - edge_start_vertex
    downmost_edge_length = jnp.linalg.norm(downmost_edge, axis=-1, keepdims=True)
    downmost_edge_direction = downmost_edge / downmost_edge_length
    
    return downmost_vertex_idx, downmost_edge_direction


def cross_product_2d(a: Array, b: Array) -> Array:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def dot_product_2d(a: Array, b: Array) -> Array:
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]


def _get_edge_info(polygon_points: Array) -> Tuple[Array, Array, Array]:
    """
    Computes properties about the edges of a polygon.

    Args:
        polygon_points: Array containing the vertices of each polygon, with
          shape (num_polygons, num_points_per_polygon, 2). Each polygon is assumed
          to have an equal number of vertices.

    Returns:
        tangent_unit_vectors: A unit vector in (x,y) with the same direction as
          the tangent to the edge. Shape: (num_polygons, num_points_per_polygon, 2).
        normal_unit_vectors: A unit vector in (x,y) with the same direction as
          the normal to the edge.
          Shape: (num_polygons, num_points_per_polygon, 2).
        edge_lengths: Lengths of the edges.
          Shape (num_polygons, num_points_per_polygon).
    """
    # Shift the polygon points by 1 position to get the edges.
    first_point_in_polygon = polygon_points[:, 0:1, :]  # Shape: (num_polygons, 1, 2)
    shifted_polygon_points = jnp.concatenate([polygon_points[:, 1:, :], first_point_in_polygon], axis=1)  
    # Shape: (num_polygons, num_points_per_polygon, 2)

    edge_vectors = shifted_polygon_points - polygon_points  # Shape: (num_polygons, num_points_per_polygon, 2)
    edge_lengths = jnp.linalg.norm(edge_vectors, axis=-1)  # Shape: (num_polygons, num_points_per_polygon)

    # Avoid division by zero by adding a small epsilon
    eps = jnp.finfo(edge_lengths.dtype).eps
    tangent_unit_vectors = edge_vectors / (edge_lengths[..., None] + eps)  # Shape: (num_polygons, num_points_per_polygon, 2)

    normal_unit_vectors = jnp.stack(
        [-tangent_unit_vectors[..., 1], tangent_unit_vectors[..., 0]], axis=-1
    )  # Shape: (num_polygons, num_points_per_polygon, 2)

    return tangent_unit_vectors, normal_unit_vectors, edge_lengths


def rotate_2d_points(xys: Array, rotation_yaws: Array) -> Array:
    """Rotates `xys` counterclockwise using the `rotation_yaws`."""
    cos_yaws = jnp.cos(rotation_yaws)
    sin_yaws = jnp.sin(rotation_yaws)
    
    rotated_x = cos_yaws * xys[..., 0] - sin_yaws * xys[..., 1]
    rotated_y = sin_yaws * xys[..., 0] + cos_yaws * xys[..., 1]
    
    return jnp.stack([rotated_x, rotated_y], axis=-1)
