"""Shaded wireframe meshes as SVG polygons (orthographic camera, painter's algorithm), plus a z-buffer to tell
which points are visible. Coordinates: x right and y up in the camera, z towards the viewer; SVG y points down."""
import numpy as np

LIGHT = np.array([-0.45, 0.6, 0.75]) / np.linalg.norm([-0.45, 0.6, 0.75])


def rotation(axis, degrees):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def euler(yaw, pitch, roll):
    """Camera rotation: yaw about the object's z (up) axis, then pitch and roll in the camera."""
    upright = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])     # object z up -> camera y up
    return rotation([0, 0, 1], roll) @ rotation([1, 0, 0], pitch) @ upright @ rotation([0, 0, 1], yaw)


def hexcolor(rgb):
    rgb = np.clip(np.asarray(rgb, float), 0, 1)
    return "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in rgb)


def rgb_of(hexstr):
    h = hexstr.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


class View:
    """Where a set of 3D points lands in the figure: rotation, then scale and offset (in pt)."""

    def __init__(self, rot, scale, cx, cy, centre):
        self.rot, self.scale, self.cx, self.cy = rot, scale, cx, cy
        self.centre = np.asarray(centre, float)

    def cam(self, p):
        return (np.asarray(p, float) - self.centre) @ self.rot.T

    def xy(self, p):
        c = self.cam(p)
        return np.stack([self.cx + self.scale * c[..., 0], self.cy - self.scale * c[..., 1]], -1)

    def depth(self, p):
        return self.cam(p)[..., 2]


def polygons(view, verts, faces, face_rgb, wire="#7d7d7d", wire_width=0.13, ambient=0.5, wire_opacity=1.0):
    """[(depth, svg)] for the faces of one mesh; face_rgb is (m, 3) or (3,)."""
    cam = view.cam(verts)
    xy = view.xy(verts)
    tri = cam[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    shade = ambient + (1 - ambient) * np.abs(normal @ LIGHT)
    base = np.broadcast_to(np.asarray(face_rgb, float), (len(faces), 3))
    color = np.clip(base * shade[:, None], 0, 1)
    depth = tri[:, :, 2].mean(1)
    out = []
    op = f' stroke-opacity="{wire_opacity}"' if wire_opacity < 1 else ""
    for k in range(len(faces)):
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in xy[faces[k]])
        fill = hexcolor(color[k])
        stroke = fill if wire is None else wire
        out.append((depth[k], f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" '
                              f'stroke-width="{wire_width}"{op}/>'))
    return out


def painter(items):
    return [svg for _, svg in sorted(items, key=lambda t: t[0])]


class ZBuffer:
    """Depth of the front-most surface per pixel, for visibility tests (resolution in pixels per pt)."""

    def __init__(self, view, verts, faces, res=4.0):
        xy = view.xy(verts) * res
        z = view.depth(verts)
        self.res = res
        self.lo = np.floor(xy.min(0)).astype(int) - 2
        size = np.ceil(xy.max(0)).astype(int) - self.lo + 3
        self.buf = np.full((size[1], size[0]), -np.inf)
        for f in faces:
            p = xy[f] - self.lo
            x0, y0 = np.floor(p.min(0)).astype(int)
            x1, y1 = np.ceil(p.max(0)).astype(int)
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            a, b, c = p
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-12:
                continue
            w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
            w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not inside.any():
                continue
            depth = w0 * z[f[0]] + w1 * z[f[1]] + w2 * z[f[2]]
            region = self.buf[y0:y1 + 1, x0:x1 + 1]
            h, w = region.shape
            depth, inside = depth[:h, :w], inside[:h, :w]
            np.maximum(region, np.where(inside, depth, -np.inf), out=region)

    def visible(self, view, points, tol):
        xy = (view.xy(points) * self.res - self.lo).astype(int)
        z = view.depth(points)
        h, w = self.buf.shape
        ok = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        front = np.full(len(points), -np.inf)
        # the largest depth in a 3x3 pixel neighbourhood, so points on silhouettes count as visible
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                x = np.clip(xy[:, 0] + dx, 0, w - 1)
                y = np.clip(xy[:, 1] + dy, 0, h - 1)
                front = np.maximum(front, self.buf[y, x])
        return ok & (z >= front - tol)


def farthest(points, k, start=0):
    """Indices of k points by farthest-point sampling."""
    points = np.asarray(points, float)
    if len(points) <= k:
        return np.arange(len(points))
    chosen = [start]
    dist = np.linalg.norm(points - points[start], axis=1)
    for _ in range(k - 1):
        nxt = int(dist.argmax())
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(points - points[nxt], axis=1))
    return np.array(chosen)
