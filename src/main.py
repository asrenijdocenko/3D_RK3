import math
from pathlib import Path
import numpy as np
import pygame


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 960, 540
RENDER_WIDTH, RENDER_HEIGHT = 512, 288
FOV = 52.0
NEAR = 0.5


def load_mtl(path):
    materials = {}
    if not path.exists():
        return materials
    name = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        if parts[0] == "newmtl":
            name = " ".join(parts[1:])
        elif parts[0] == "Kd":
            materials[name] = [float(value) for value in parts[1:4]]
    return materials


def load_obj(path):
    path = Path(path)
    vertices, faces, face_materials = [], [], []
    materials = {}
    material = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(value) for value in parts[1:4]])
        elif parts[0] == "mtllib":
            for name in parts[1:]:
                materials.update(load_mtl(path.parent / name))
        elif parts[0] == "usemtl":
            material = " ".join(parts[1:])
        elif parts[0] == "f":
            indices = [int(value.split("/")[0]) for value in parts[1:]]
            indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
            for i in range(1, len(indices) - 1):
                faces.append([indices[0], indices[i], indices[i + 1]])
                face_materials.append(material)
    colors = [materials.get(name, [0.75, 0.75, 0.75]) for name in face_materials]
    return np.array(vertices, dtype=float), np.array(faces, dtype=int), np.array(colors)


def rotation(angles):
    x, y, z = np.radians(angles)
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def normalize(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def clip_near(vertices):
    polygon = []
    previous = vertices[-1]
    for current in vertices:
        previous_inside = previous[2] >= NEAR
        current_inside = current[2] >= NEAR
        if previous_inside != current_inside:
            fraction = (NEAR - previous[2]) / (current[2] - previous[2])
            polygon.append(previous + fraction * (current - previous))
        if current_inside:
            polygon.append(current)
        previous = current
    return [np.array([polygon[0], polygon[i], polygon[i + 1]])
            for i in range(1, len(polygon) - 1)]


def edge(a, b, x, y):
    return (b[..., 0] - a[..., 0]) * (y - a[..., 1]) - (b[..., 1] - a[..., 1]) * (x - a[..., 0])


def triangle(image, z_buffer, points, colors):
    height, width = z_buffer.shape
    xmin = max(0, int(np.floor(points[:, 0].min())))
    xmax = min(width - 1, int(np.ceil(points[:, 0].max())))
    ymin = max(0, int(np.floor(points[:, 1].min())))
    ymax = min(height - 1, int(np.ceil(points[:, 1].max())))
    if xmin > xmax or ymin > ymax:
        return
    area = edge(points[0], points[1], points[2, 0], points[2, 1])
    if abs(area) < 1e-9:
        return
    x = np.arange(xmin, xmax + 1, dtype=np.float32)[None, :] + 0.5
    y = np.arange(ymin, ymax + 1, dtype=np.float32)[:, None] + 0.5
    a = edge(points[1], points[2], x, y) / area
    b = edge(points[2], points[0], x, y) / area
    c = 1.0 - a - b
    inverse_z = a * points[0, 2] + b * points[1, 2] + c * points[2, 2]
    depth_region = z_buffer[ymin:ymax + 1, xmin:xmax + 1]
    visible = ((a >= -1e-8) & (b >= -1e-8) & (c >= -1e-8)
               & (inverse_z > depth_region))
    if not visible.any():
        return
    depth_region[visible] = inverse_z[visible]
    color_sum = ((a[visible] * points[0, 2])[:, None] * colors[0]
                 + (b[visible] * points[1, 2])[:, None] * colors[1]
                 + (c[visible] * points[2, 2])[:, None] * colors[2])
    image[ymin:ymax + 1, xmin:xmax + 1][visible] = color_sum / inverse_z[visible, None]


def draw_triangles(image, z_buffer, points, colors):
    if not len(points):
        return
    height, width = z_buffer.shape
    lower = np.maximum(np.floor(points[:, :, :2].min(axis=1)), 0).astype(int)
    upper = np.minimum(np.ceil(points[:, :, :2].max(axis=1)), [width - 1, height - 1]).astype(int)
    sizes = upper - lower + 1
    valid = np.all(sizes > 0, axis=1)
    extent = sizes.max(axis=1)
    for vertices, shades in zip(points[valid & (extent > 64)], colors[valid & (extent > 64)]):
        triangle(image, z_buffer, vertices, shades)
    for size in (8, 16, 32, 64):
        small = valid & (extent <= size)
        if small.any():
            small_triangles(image, z_buffer, points[small], colors[small], lower[small], upper[small], size)
        valid &= ~small


def small_triangles(image, z_buffer, points, colors, lower, upper, size):
    p0, p1, p2 = (points[:, i, None, None, :] for i in range(3))
    area = edge(p0, p1, p2[..., 0], p2[..., 1])
    valid_area = np.abs(area) >= 1e-9
    area = np.where(valid_area, area, 1.0)
    x = lower[:, 0, None, None].astype(np.float32) + np.arange(size, dtype=np.float32)[None, None, :] + 0.5
    y = lower[:, 1, None, None].astype(np.float32) + np.arange(size, dtype=np.float32)[None, :, None] + 0.5
    a = edge(p1, p2, x, y) / area
    b = edge(p2, p0, x, y) / area
    c = 1.0 - a - b
    inside = ((a >= -1e-8) & (b >= -1e-8) & (c >= -1e-8) & valid_area
              & (x <= upper[:, 0, None, None] + 0.5)
              & (y <= upper[:, 1, None, None] + 0.5))
    face, row, column = np.nonzero(inside)
    px, py = lower[face, 0] + column, lower[face, 1] + row
    wa = a[face, row, column] * points[face, 0, 2]
    wb = b[face, row, column] * points[face, 1, 2]
    wc = c[face, row, column] * points[face, 2, 2]
    inverse_z = (wa + wb + wc).astype(np.float32)
    visible = inverse_z > z_buffer[py, px]
    face, px, py, wa, wb, wc, inverse_z = (
        values[visible] for values in (face, px, py, wa, wb, wc, inverse_z))
    np.maximum.at(z_buffer, (py, px), inverse_z)
    nearest = inverse_z == z_buffer[py, px]
    face, px, py, wa, wb, wc, inverse_z = (
        values[nearest] for values in (face, px, py, wa, wb, wc, inverse_z))
    color_sum = wa[:, None] * colors[face, 0] + wb[:, None] * colors[face, 1] + wc[:, None] * colors[face, 2]
    image[py, px] = color_sum / inverse_z[:, None]


def render(meshes, camera_position, camera_angles, light_position, light_angles,
           width=RENDER_WIDTH, height=RENDER_HEIGHT):
    camera = np.asarray(camera_position)
    light = np.asarray(light_position)
    light_axis = rotation(light_angles)[:, 2]
    camera_rotation = rotation(camera_angles)
    focal = height / (2 * math.tan(math.radians(FOV) / 2))
    outer = math.cos(math.radians(85))
    inner = math.cos(math.radians(55))
    image = np.empty((height, width, 3), dtype=np.float32)
    image[:] = np.linspace([0.42, 0.62, 0.75], [0.72, 0.83, 0.88], height)[:, None, :]
    z_buffer = np.zeros((height, width), dtype=np.float32)

    for vertices, faces, colors in meshes:
        view_vertices = (vertices - camera) @ camera_rotation
        view_triangles = view_vertices[faces]
        x, y, z = view_triangles[:, :, 0], view_triangles[:, :, 1], view_triangles[:, :, 2]
        visible = ((z.max(axis=1) >= NEAR)
                   & np.any(focal * x + width / 2 * z >= 0, axis=1)
                   & np.any(width / 2 * z - focal * x >= 0, axis=1)
                   & np.any(focal * y + height / 2 * z >= 0, axis=1)
                   & np.any(height / 2 * z - focal * y >= 0, axis=1))
        world_triangles = vertices[faces[visible]]
        view_triangles = view_triangles[visible]
        if not len(world_triangles):
            continue
        centers = world_triangles.mean(axis=1)
        normals = normalize(np.cross(world_triangles[:, 1] - world_triangles[:, 0],
                                     world_triangles[:, 2] - world_triangles[:, 0]))
        facing_camera = np.sum(normals * (camera - centers), axis=1)
        normals *= np.where(facing_camera < 0, -1.0, 1.0)[:, None]
        to_light = normalize(light - world_triangles)
        cosine = np.maximum(0, np.sum(normals[:, None, :] * to_light, axis=2))
        spot_cosine = np.sum(-to_light * light_axis, axis=2)
        spot = np.clip((spot_cosine - outer) / (inner - outer), 0, 1)
        spot = spot * spot * (3 - 2 * spot)
        vertex_colors = (colors[visible, None, :] * (0.38 + 0.62 * (cosine * spot)[:, :, None])).astype(np.float32)
        inside = np.all(view_triangles[:, :, 2] >= NEAR, axis=1)
        positions = view_triangles[inside]
        inverse_z = 1.0 / positions[:, :, 2]
        projected = np.stack((width / 2 + focal * positions[:, :, 0] * inverse_z,
                              height / 2 + focal * positions[:, :, 1] * inverse_z,
                              inverse_z), axis=2).astype(np.float32)
        draw_triangles(image, z_buffer, projected, vertex_colors[inside])
        for positions, shades in zip(view_triangles[~inside], vertex_colors[~inside]):
            for values in clip_near(np.concatenate((positions, shades), axis=1)):
                inverse_z = 1.0 / values[:, 2]
                points = np.column_stack((width / 2 + focal * values[:, 0] * inverse_z,
                                          height / 2 + focal * values[:, 1] * inverse_z,
                                          inverse_z))
                triangle(image, z_buffer, points, values[:, 3:])
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def sample_pose(samples, time):
    duration = samples[-1, 0] - samples[0, 0]
    time = samples[0, 0] + time % duration
    index = min(np.searchsorted(samples[:, 0], time, side="right") - 1, len(samples) - 2)
    left, right = samples[index], samples[index + 1]
    fraction = (time - left[0]) / (right[0] - left[0])
    pose = left + fraction * (right - left)
    for start in (4, 10, 16):
        angles = slice(start, start + 3)
        difference = (right[angles] - left[angles] + 180) % 360 - 180
        pose[angles] = left[angles] + fraction * difference
    return pose


def main():
    shuttle = load_obj(ROOT / "assets/shuttle.obj")
    airfield = load_obj(ROOT / "assets/airfield.obj")
    samples = np.atleast_2d(np.loadtxt(ROOT / "assets/frames.txt"))
    vertices, faces, colors = shuttle
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    centered_vertices = vertices - center
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Shuttle - 3D scene")
    framebuffer = pygame.Surface((RENDER_WIDTH, RENDER_HEIGHT))
    clock = pygame.time.Clock()
    start = pygame.time.get_ticks()
    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
            if not running:
                break
            elapsed = (pygame.time.get_ticks() - start) / 1000
            pose = sample_pose(samples, elapsed)
            placed_vertices = centered_vertices @ rotation(pose[4:7]).T + pose[1:4]
            placed_shuttle = (placed_vertices, faces, colors)
            rgb = render([airfield, placed_shuttle], pose[13:16], pose[16:19], pose[7:10], pose[10:13])
            pygame.surfarray.blit_array(framebuffer, rgb.swapaxes(0, 1))
            pygame.transform.smoothscale(framebuffer, (WIDTH, HEIGHT), screen)
            pygame.display.flip()
            clock.tick(30)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
