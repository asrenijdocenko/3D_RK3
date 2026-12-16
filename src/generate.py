from pathlib import Path
import math
import numpy as np


vertices, faces = [], []
materials = {
    "grass": (0.47, 0.56, 0.41), "hill": (0.43, 0.52, 0.38),
    "runway": (0.29, 0.32, 0.33), "apron": (0.48, 0.51, 0.50),
    "white": (0.88, 0.89, 0.84), "wall": (0.73, 0.75, 0.70),
    "roof": (0.40, 0.48, 0.51), "door": (0.46, 0.51, 0.49),
    "glass": (0.29, 0.45, 0.55), "frame": (0.62, 0.66, 0.64),
}
shuttle_materials = {
    "glass": (0.10, 0.30, 0.38), "bone": (0.94, 0.94, 0.90),
    "fldkdkgrey": (0.35, 0.38, 0.40), "redbrick": (0.78, 0.23, 0.16),
    "black": (0.08, 0.11, 0.14), "brass": (0.56, 0.42, 0.25),
    "dkdkgrey": (0.22, 0.25, 0.28),
}


def face(group, material, points):
    start = len(vertices) + 1
    vertices.extend(points)
    faces.append((group, material, list(range(start, start + len(points)))))


def plane(group, material, x0, y0, x1, y1, z):
    face(group, material, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])


def box(group, material, x0, y0, z0, x1, y1, z1):
    points = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
              (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    for indices in [(0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5),
                    (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]:
        face(group, material, [points[i] for i in indices])


def hangar(name, x, y, width, depth, height):
    left, right = x - width / 2, x + width / 2
    front, back = y - depth / 2, y + depth / 2
    top = height + 2.3
    box(name, "wall", left, front, 0.03, right, back, height)
    face(name, "wall", [(left, front, height), (right, front, height), (x, front, top)])
    face(name, "wall", [(right, back, height), (left, back, height), (x, back, top)])
    face(name + "_roof", "roof", [(left - 0.3, front - 0.3, height),
                                 (x, front - 0.3, top), (x, back + 0.3, top),
                                 (left - 0.3, back + 0.3, height)])
    face(name + "_roof", "roof", [(x, front - 0.3, top),
                                 (right + 0.3, front - 0.3, height),
                                 (right + 0.3, back + 0.3, height), (x, back + 0.3, top)])
    face(name + "_door", "door", [(left + 1.1, front - 0.015, 0.04),
                                  (right - 1.1, front - 0.015, 0.04),
                                  (right - 1.1, front - 0.015, height - 0.65),
                                  (left + 1.1, front - 0.015, height - 0.65)])
    face(name + "_window", "glass", [(left + 1.5, front - 0.025, height - 1.9),
                                     (right - 1.5, front - 0.025, height - 1.9),
                                     (right - 1.5, front - 0.025, height - 1.1),
                                     (left + 1.5, front - 0.025, height - 1.1)])
    face(name + "_joint", "frame", [(x - 0.05, front - 0.035, 0.04),
                                    (x + 0.05, front - 0.035, 0.04),
                                    (x + 0.05, front - 0.035, height - 0.65),
                                    (x - 0.05, front - 0.035, height - 0.65)])


def hill(x, y, rx, ry, height):
    outer, inner = [], []
    for i in range(8):
        a = i * math.pi / 4
        outer.append((x + rx * math.cos(a), y + ry * math.sin(a), 0.01))
        inner.append((x + 0.48 * rx * math.cos(a), y + 0.48 * ry * math.sin(a), height * 0.72))
    peak = (x - rx * 0.1, y + ry * 0.06, height)
    for i in range(8):
        j = (i + 1) % 8
        face("low_hills", "hill", [outer[i], outer[j], inner[j], inner[i]])
        face("low_hills", "hill", [inner[i], inner[j], peak])


def tower(x, y):
    box("tower_base", "wall", x - 3.2, y - 3.2, 0.03, x + 3.2, y + 3.2, 2.2)
    box("tower_shaft", "wall", x - 1.45, y - 1.45, 2.2, x + 1.45, y + 1.45, 8.5)
    box("tower_cabin", "glass", x - 2.65, y - 2.65, 8.5, x + 2.65, y + 2.65, 10.9)
    box("tower_roof", "roof", x - 2.95, y - 2.95, 10.9, x + 2.95, y + 2.95, 11.3)
    for dx in (-2.6, 0, 2.6):
        face("tower_frames", "frame", [(x + dx - 0.06, y - 2.66, 8.5),
                                       (x + dx + 0.06, y - 2.66, 8.5),
                                       (x + dx + 0.06, y - 2.66, 10.9),
                                       (x + dx - 0.06, y - 2.66, 10.9)])
    for dy in (-2.6, 0, 2.6):
        face("tower_frames", "frame", [(x + 2.66, y + dy - 0.06, 8.5),
                                       (x + 2.66, y + dy + 0.06, 8.5),
                                       (x + 2.66, y + dy + 0.06, 10.9),
                                       (x + 2.66, y + dy - 0.06, 10.9)])


def write_materials(path, colors):
    lines = []
    for name, color in colors.items():
        lines.extend(["newmtl " + name, "Kd {:.5f} {:.5f} {:.5f}".format(*color), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_airfield(folder):
    vertices.clear()
    faces.clear()
    grid = np.linspace(-100, 100, 7)
    for y0, y1 in zip(grid[:-1], grid[1:]):
        for x0, x1 in zip(grid[:-1], grid[1:]):
            plane("ground", "grass", x0, y0, x1, y1, 0)
    for bounds in [(-2000, -2000, -100, 2000), (100, -2000, 2000, 2000),
                   (-100, -2000, 100, -100), (-100, 100, 100, 2000)]:
        plane("ground", "grass", *bounds, 0)
    plane("apron", "apron", -40, 11, 26, 37, 0.02)
    plane("taxiway", "apron", -14, 4.5, -6, 12, 0.025)
    plane("runway", "runway", -58, -4.5, 58, 4.5, 0.05)
    for x in range(-40, 41, 10):
        plane("centerline", "white", x, -0.13, x + 5.2, 0.13, 0.07)
    for y in (-4.0, 3.9):
        plane("runway_edges", "white", -54, y, 54, y + 0.1, 0.07)
    for left, right in ((-55, -49), (49, 55)):
        for y in (-3.5, -2.5, -1.5, 0.9, 1.9, 2.9):
            plane("threshold", "white", left, y, right, y + 0.55, 0.075)
    hangar("hangar_a", -10, 26, 20, 15, 5.7)
    hangar("hangar_b", 14, 27, 15, 14, 4.8)
    tower(-33, 23)
    hill(-66, 85, 29, 23, 8)
    hill(-5, 98, 34, 24, 10)
    hill(62, 82, 31, 25, 7)
    lines = ["mtllib airfield.mtl"]
    lines.extend("v {:.6f} {:.6f} {:.6f}".format(*vertex) for vertex in vertices)
    old_group = old_material = None
    for group, material, indices in faces:
        if group != old_group:
            lines.append("g " + group)
            old_group = group
        if material != old_material:
            lines.append("usemtl " + material)
            old_material = material
        lines.append("f " + " ".join(map(str, indices)))
    (folder / "airfield.obj").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_materials(folder / "airfield.mtl", materials)
    write_materials(folder / "vp.mtl", shuttle_materials)


def look_angles(position, target, roll=0.0):
    forward = np.asarray(target, dtype=float) - np.asarray(position, dtype=float)
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(forward, up)) > 0.9999:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    a = math.radians(roll)
    rz = np.array([[math.cos(a), -math.sin(a), 0],
                   [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rotation = np.column_stack((right, down, forward)) @ rz
    ry = math.asin(float(np.clip(-rotation[2, 0], -1, 1)))
    if abs(math.cos(ry)) > 1e-8:
        rx = math.atan2(rotation[2, 1], rotation[2, 2])
        rz = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        rx = math.atan2(-rotation[1, 2], rotation[1, 1])
        rz = 0.0
    return np.degrees([rx, ry, rz])


def write_frames(folder):
    rows = []
    for i in range(201):
        phase = 2 * math.pi * i / 200
        position = np.array([42 * math.cos(phase), 17 * math.sin(phase),
                             18 + 3 * math.sin(2 * phase)])
        vx, vy = -42 * math.sin(phase), 17 * math.cos(phase)
        vz = 6 * math.cos(2 * phase)
        angles = [9 + 5 * math.cos(phase),
                  math.degrees(math.atan2(vz, math.hypot(vx, vy))),
                  math.degrees(math.atan2(-vy, -vx))]
        camera = position + [23 + 4 * math.sin(phase), -36 + 4 * math.cos(phase),
                             12 + 2 * math.sin(2 * phase)]
        camera_angles = look_angles(camera, position - [0, 0, 4], 1.5 * math.sin(phase))
        light = position + [-8 + 9 * math.cos(phase + 0.5),
                            12 + 6 * math.sin(phase + 0.5), 12 + 2 * math.cos(phase)]
        light_angles = look_angles(light, position)
        rows.append([i / 20, *position, *angles, *light, *light_angles, *camera, *camera_angles])
    rows = np.array(rows)
    for column in (4, 5, 6, 10, 11, 12, 16, 17, 18):
        rows[:, column] = np.degrees(np.unwrap(np.radians(rows[:, column])))
    header = ("time_s object_x object_y object_z object_rx_deg object_ry_deg object_rz_deg "
              "light_x light_y light_z light_rx_deg light_ry_deg light_rz_deg "
              "camera_x camera_y camera_z camera_rx_deg camera_ry_deg camera_rz_deg")
    np.savetxt(folder / "frames.txt", rows, fmt="%.8f", header=header)


if __name__ == "__main__":
    assets = Path(__file__).resolve().parent.parent / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    write_airfield(assets)
    write_frames(assets)
    print("Airfield triangles:", sum(len(indices) - 2 for _, _, indices in faces))
    print("Time grid: 201 rows, 19 columns, 0.00 to 10.00 seconds")
