"""
Interactive Pygame Visualization: SVM Kernel Trick & Dimensionality Projection (1D -> 2D -> 3D)
Features:
  - 1D View: Overlapping Red (Diabetes) and Blue (No Diabetes) on a 1D line.
  - 2D View: Convex parabolic lifting (y = x^2) with shaded convex region + separating line.
  - 3D View: Full 3D gridded cube (X, Y, Z axes), floor contour rings, hollow wireframe /
             height-colored 3D surface mesh (Convex Paraboloid z = x^2 + y^2 or Saddle),
             data points lifted onto the surface, and a 3D separating hyperplane.

Controls:
  1 / 2 / 3 or SPACE : Switch between 1D, 2D, and 3D (smooth animation)
  M                  : Toggle between Kernel Trick Demo & Real Diabetes Dataset Sample
  S                  : Toggle 3D Surface between Convex Bowl (x^2 + y^2) and Saddle (x^2 - y^2)
  R                  : Toggle 3D auto-rotation
  Mouse Drag (in 3D) : Rotate the 3D cube manually
  ESC                : Quit
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import pygame
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Configuration & Colors
# ---------------------------------------------------------------------------
WIDTH, HEIGHT = 1240, 780
FPS = 60

BG_COLOR = (14, 18, 26)
PANEL_COLOR = (22, 28, 40)
BORDER_COLOR = (54, 66, 88)
TEXT_COLOR = (238, 242, 250)
MUTED_TEXT = (155, 168, 190)

RED_DIABETES = (255, 76, 91)        # Class 1: Diabetes
BLUE_HEALTHY = (56, 161, 255)       # Class 0: No Diabetes
GREEN_HYPERPLANE = (46, 204, 113)   # Separating line / plane
CUBE_EDGE_COLOR = (130, 148, 178)
CUBE_GRID_COLOR = (44, 54, 74)
CONTOUR_COLOR = (75, 92, 120)
CONVEX_CURVE_COLOR = (255, 196, 61)
BTN_ACTIVE = (56, 132, 244)
BTN_IDLE = (34, 42, 58)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "member6" / "cleaned_dataset.csv"


def height_colormap(t: float) -> tuple[int, int, int]:
    """Map normalized height t in [0, 1] to blue -> cyan -> green -> yellow -> red."""
    t = max(0.0, min(1.0, t))
    stops = [
        (0.00, (30, 70, 220)),
        (0.25, (30, 190, 235)),
        (0.50, (50, 215, 130)),
        (0.75, (245, 210, 50)),
        (1.00, (240, 65, 55)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0)
            return (
                int(c0[0] + u * (c1[0] - c0[0])),
                int(c0[1] + u * (c1[1] - c0[1])),
                int(c0[2] + u * (c1[2] - c0[2])),
            )
    return stops[-1][1]


def generate_kernel_demo_data(n_per_class: int = 65, seed: int = 42):
    """
    Create 1D non-separable data (Red in center, Blue on outer wings / ring)
    and lift it via:
      - 2D: convex parabola (x, 2*x^2 - 0.7)
      - 3D: paraboloid z = x^2 + y^2 - 0.85 (points lie right on the 3D convex bowl!)
    """
    rng = np.random.default_rng(seed)

    # Red (Diabetes): inner radius r in [0.05, 0.42]
    angles_red = rng.uniform(0, 2 * math.pi, n_per_class)
    r_red = rng.uniform(0.05, 0.42, n_per_class)
    x_red = r_red * np.cos(angles_red)
    y_red = r_red * np.sin(angles_red)

    # Blue (No Diabetes): outer ring r in [0.58, 0.92]
    angles_blue = rng.uniform(0, 2 * math.pi, n_per_class)
    r_blue = rng.uniform(0.58, 0.92, n_per_class)
    x_blue = r_blue * np.cos(angles_blue)
    y_blue = r_blue * np.sin(angles_blue)

    x = np.concatenate([x_blue, x_red])
    y_2d_ring = np.concatenate([y_blue, y_red])
    labels = np.concatenate([np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)])

    # 1D: collapsed onto X axis (overlapping in the center!)
    pts_1d = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])

    # 2D: convex lift (x, 2 * x^2 - 0.65, 0) -> shows convex parabola curve underneath
    y_parabola = 1.9 * (x ** 2) - 0.65
    pts_2d = np.column_stack([x, y_parabola, np.zeros_like(x)])

    # 3D: lifted onto the 3D paraboloid z = 1.65 * (x^2 + y^2) - 0.80
    z_paraboloid = 1.65 * (x ** 2 + y_2d_ring ** 2) - 0.80
    pts_3d = np.column_stack([x, y_2d_ring, z_paraboloid])

    return pts_1d, pts_2d, pts_3d, labels, None


def load_real_diabetes_sample(n_per_class: int = 90, seed: int = 42):
    """Load a balanced sample from cleaned_dataset.csv normalized into [-0.9, 0.9]^3."""
    if not DATA_PATH.exists():
        return generate_kernel_demo_data(n_per_class=65, seed=seed)

    df = pd.read_csv(DATA_PATH)
    df_pos = df[df["diabetes"] == 1].sample(n=n_per_class, random_state=seed)
    df_neg = df[df["diabetes"] == 0].sample(n=n_per_class, random_state=seed)
    sample = pd.concat([df_neg, df_pos], ignore_index=True)

    def norm_col(series: pd.Series) -> np.ndarray:
        vals = series.to_numpy(dtype=float)
        mn, mx = vals.min(), vals.max()
        if mx == mn:
            return np.zeros_like(vals)
        return 1.75 * ((vals - mn) / (mx - mn)) - 0.875

    x1 = norm_col(sample["age"])
    x2 = norm_col(sample["blood_glucose_level"])
    x3 = norm_col(sample["HbA1c_level"])
    y = sample["diabetes"].to_numpy(dtype=int)

    pts_1d = np.column_stack([x1, np.zeros_like(x1), np.zeros_like(x1)])
    pts_2d = np.column_stack([x1, x2, np.zeros_like(x1)])
    pts_3d = np.column_stack([x1, x2, x3])

    svm_3d = LinearSVC(random_state=seed)
    svm_3d.fit(pts_3d, y)
    plane_params = (svm_3d.coef_[0], float(svm_3d.intercept_[0]))
    return pts_1d, pts_2d, pts_3d, y, plane_params


def project_point(
    pt: np.ndarray,
    dim_blend: float,
    yaw: float,
    pitch: float,
    center: tuple[int, int],
    scale: float,
):
    """
    Project 3D point (x, y, z) -> (screen_x, screen_y, depth).
    In 3D (dim_blend > 1), Z is vertical up on screen, while X and Y form the horizontal plane.
    """
    cx, cy = center
    t3d = max(0.0, min(1.0, dim_blend - 1.0))

    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])

    # In 2D mode (t3d == 0): X is horizontal, Y is vertical.
    # In 3D mode (t3d == 1): X, Y form the horizontal floor, Z is vertical height!
    vx = x
    vy = (1.0 - t3d) * y + t3d * z
    vz = t3d * y

    a_yaw = yaw * t3d
    a_pitch = pitch * t3d

    # Rotate around vertical axis (yaw)
    cos_y, sin_y = math.cos(a_yaw), math.sin(a_yaw)
    xr = vx * cos_y + vz * sin_y
    zr = -vx * sin_y + vz * cos_y

    # Tilt camera up/down (pitch)
    cos_p, sin_p = math.cos(a_pitch), math.sin(a_pitch)
    yr = vy * cos_p - zr * sin_p
    zf = vy * sin_p + zr * cos_p

    dist = 3.8
    persp = 1.0 if t3d == 0.0 else (dist / max(1.0, dist - zf * 0.75 * t3d))
    sx = int(cx + xr * scale * persp)
    sy = int(cy - yr * scale * persp)
    return sx, sy, zf


def draw_3d_cube_and_axes(
    screen, font_small, dim_blend: float, yaw: float, pitch: float, center, scale: float, real_data: bool
):
    """Draw the 3D bounding cube [-1, 1]^3 with floor/wall grids, contour circles, and X/Y/Z axes."""
    # Cube vertices in [-1, 1]^3 (x, y, z)
    c = 1.0
    verts = [
        np.array([-c, -c, -c]), np.array([c, -c, -c]), np.array([c, c, -c]), np.array([-c, c, -c]),
        np.array([-c, -c, c]),  np.array([c, -c, c]),  np.array([c, c, c]),  np.array([-c, c, c]),
    ]
    proj_v = [project_point(v, dim_blend, yaw, pitch, center, scale) for v in verts]

    # Floor grid (z = -1)
    grid_steps = np.linspace(-c, c, 9)
    for g in grid_steps:
        p1 = project_point(np.array([g, -c, -c]), dim_blend, yaw, pitch, center, scale)[:2]
        p2 = project_point(np.array([g, c, -c]), dim_blend, yaw, pitch, center, scale)[:2]
        pygame.draw.line(screen, CUBE_GRID_COLOR, p1, p2, 1)

        p3 = project_point(np.array([-c, g, -c]), dim_blend, yaw, pitch, center, scale)[:2]
        p4 = project_point(np.array([c, g, -c]), dim_blend, yaw, pitch, center, scale)[:2]
        pygame.draw.line(screen, CUBE_GRID_COLOR, p3, p4, 1)

    # Back wall grids (y = +1 and x = -1)
    for g in grid_steps:
        p1 = project_point(np.array([g, c, -c]), dim_blend, yaw, pitch, center, scale)[:2]
        p2 = project_point(np.array([g, c, c]), dim_blend, yaw, pitch, center, scale)[:2]
        pygame.draw.line(screen, CUBE_GRID_COLOR, p1, p2, 1)

        p3 = project_point(np.array([-c, c, g]), dim_blend, yaw, pitch, center, scale)[:2]
        p4 = project_point(np.array([c, c, g]), dim_blend, yaw, pitch, center, scale)[:2]
        pygame.draw.line(screen, CUBE_GRID_COLOR, p3, p4, 1)

    # Concentric contour rings on the floor (z = -0.99) like Image 2
    if not real_data:
        for r in [0.25, 0.45, 0.65, 0.85]:
            ring_pts = []
            for k in range(49):
                ang = (k / 48.0) * 2.0 * math.pi
                pt = np.array([r * math.cos(ang), r * math.sin(ang), -c + 0.01])
                ring_pts.append(project_point(pt, dim_blend, yaw, pitch, center, scale)[:2])
            pygame.draw.lines(screen, CONTOUR_COLOR, True, ring_pts, 1)

    # 12 Cube Edges
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i, j in edges:
        pygame.draw.line(screen, CUBE_EDGE_COLOR, proj_v[i][:2], proj_v[j][:2], 2)

    # Highlighted X, Y, Z axes with labels
    axis_specs = [
        (np.array([-c, -c, -c]), np.array([c + 0.15, -c, -c]), "X (Age)" if real_data else "X"),
        (np.array([-c, -c, -c]), np.array([-c, c + 0.15, -c]), "Y (Glucose)" if real_data else "Y"),
        (np.array([-c, -c, -c]), np.array([-c, -c, c + 0.15]), "Z (HbA1c)" if real_data else "Z (x^2+y^2)"),
    ]
    for p0, p1, lbl_text in axis_specs:
        s0 = project_point(p0, dim_blend, yaw, pitch, center, scale)[:2]
        s1 = project_point(p1, dim_blend, yaw, pitch, center, scale)[:2]
        pygame.draw.line(screen, (220, 230, 245), s0, s1, 3)
        lbl = font_small.render(lbl_text, True, CONVEX_CURVE_COLOR)
        screen.blit(lbl, (s1[0] + 5, s1[1] - 8))


def draw_3d_hollow_mesh_surface(
    screen, surface_type: str, dim_blend: float, yaw: float, pitch: float, center, scale: float
):
    """
    Render a hollow 3D wireframe + translucent colored mesh surface inside the cube:
      - 'paraboloid': z = 1.65*(x^2 + y^2) - 0.80  (Convex bowl like Image 2)
      - 'saddle':     z = 0.85*(x^2 - y^2)         (Hyperbolic saddle like Image 1)
    """
    n = 18
    vals = np.linspace(-0.92, 0.92, n)
    grid_pts = np.zeros((n, n, 3))
    z_vals = np.zeros((n, n))

    for i, x in enumerate(vals):
        for j, y in enumerate(vals):
            if surface_type == "paraboloid":
                z = 1.65 * (x ** 2 + y ** 2) - 0.80
                z = min(0.98, z)
            else:
                z = 0.85 * (x ** 2 - y ** 2)
            grid_pts[i, j] = [x, y, z]
            z_vals[i, j] = z

    z_min, z_max = float(z_vals.min()), float(z_vals.max())
    z_span = max(1e-5, z_max - z_min)

    # Project all grid vertices
    proj = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            proj[i][j] = project_point(grid_pts[i, j], dim_blend, yaw, pitch, center, scale)

    # Build quads and depth-sort back-to-front
    quads = []
    for i in range(n - 1):
        for j in range(n - 1):
            p00 = proj[i][j]
            p10 = proj[i + 1][j]
            p11 = proj[i + 1][j + 1]
            p01 = proj[i][j + 1]
            avg_depth = (p00[2] + p10[2] + p11[2] + p01[2]) * 0.25
            avg_z = (z_vals[i, j] + z_vals[i + 1, j] + z_vals[i + 1, j + 1] + z_vals[i, j + 1]) * 0.25
            t_col = (avg_z - z_min) / z_span
            quads.append((avg_depth, [p00[:2], p10[:2], p11[:2], p01[:2]], height_colormap(t_col)))

    quads.sort(key=lambda q: q[0])

    # Draw semi-transparent colored quads + crisp wireframe grid lines (hollow look)
    mesh_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    for _, poly, col in quads:
        pygame.draw.polygon(mesh_surf, (col[0], col[1], col[2], 78), poly)
    screen.blit(mesh_surf, (0, 0))

    for _, poly, col in quads:
        wire_col = (min(255, col[0] + 35), min(255, col[1] + 35), min(255, col[2] + 35))
        pygame.draw.polygon(screen, wire_col, poly, 1)


def draw_button(screen, font, rect: pygame.Rect, label: str, active: bool):
    color = BTN_ACTIVE if active else BTN_IDLE
    pygame.draw.rect(screen, color, rect, border_radius=8)
    pygame.draw.rect(screen, BORDER_COLOR, rect, width=1, border_radius=8)
    txt = font.render(label, True, TEXT_COLOR)
    screen.blit(txt, txt.get_rect(center=rect.center))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("SVM Kernel Projection (1D -> 2D Convex -> 3D Mesh Cube) | Diabetes Project")
    clock = pygame.time.Clock()

    font_title = pygame.font.SysFont("segoeui", 23, bold=True)
    font_sub = pygame.font.SysFont("segoeui", 15)
    font_btn = pygame.font.SysFont("segoeui", 14, bold=True)
    font_small = pygame.font.SysFont("segoeui", 14)

    datasets = {
        "kernel_demo": generate_kernel_demo_data(),
        "real_diabetes": load_real_diabetes_sample(),
    }
    mode_key = "kernel_demo"
    surface_type = "paraboloid"  # 'paraboloid' (x^2 + y^2) or 'saddle' (x^2 - y^2)

    target_dim = 0
    current_blend = 0.0

    yaw = 0.70
    pitch = 0.42
    auto_rotate = True
    dragging = False
    last_mouse = (0, 0)

    # Top bar buttons
    btn_1d = pygame.Rect(25, 82, 125, 34)
    btn_2d = pygame.Rect(160, 82, 145, 34)
    btn_3d = pygame.Rect(315, 82, 145, 34)
    btn_mode = pygame.Rect(475, 82, 240, 34)
    btn_surf = pygame.Rect(725, 82, 265, 34)
    btn_rot = pygame.Rect(1000, 82, 175, 34)

    center = (WIDTH // 2, 425)
    scale = 215.0

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_1:
                    target_dim = 0
                elif event.key == pygame.K_2:
                    target_dim = 1
                elif event.key == pygame.K_3:
                    target_dim = 2
                elif event.key == pygame.K_SPACE:
                    target_dim = (target_dim + 1) % 3
                elif event.key == pygame.K_m:
                    mode_key = "real_diabetes" if mode_key == "kernel_demo" else "kernel_demo"
                elif event.key == pygame.K_s:
                    surface_type = "saddle" if surface_type == "paraboloid" else "paraboloid"
                elif event.key == pygame.K_r:
                    auto_rotate = not auto_rotate
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if btn_1d.collidepoint(event.pos):
                    target_dim = 0
                elif btn_2d.collidepoint(event.pos):
                    target_dim = 1
                elif btn_3d.collidepoint(event.pos):
                    target_dim = 2
                elif btn_mode.collidepoint(event.pos):
                    mode_key = "real_diabetes" if mode_key == "kernel_demo" else "kernel_demo"
                elif btn_surf.collidepoint(event.pos):
                    surface_type = "saddle" if surface_type == "paraboloid" else "paraboloid"
                elif btn_rot.collidepoint(event.pos):
                    auto_rotate = not auto_rotate
                elif target_dim == 2:
                    dragging = True
                    last_mouse = event.pos
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                yaw += dx * 0.008
                pitch = max(-1.25, min(1.25, pitch + dy * 0.008))
                last_mouse = event.pos

        current_blend += (target_dim - current_blend) * min(1.0, dt * 6.0)
        if abs(target_dim - current_blend) < 0.001:
            current_blend = float(target_dim)

        if target_dim == 2 and auto_rotate and not dragging:
            yaw += dt * 0.35

        pts_1d, pts_2d, pts_3d, labels, plane_params = datasets[mode_key]

        if current_blend <= 1.0:
            t = current_blend
            pts_now = (1.0 - t) * pts_1d + t * pts_2d
        else:
            t = current_blend - 1.0
            pts_now = (1.0 - t) * pts_2d + t * pts_3d

        # -------------------------------------------------------------------
        # Drawing
        # -------------------------------------------------------------------
        screen.fill(BG_COLOR)

        # Header panel
        pygame.draw.rect(screen, PANEL_COLOR, (0, 0, WIDTH, 130))
        pygame.draw.line(screen, BORDER_COLOR, (0, 130), (WIDTH, 130), 2)

        screen.blit(
            font_title.render("SVM Kernel Projection: 1D Line -> 2D Convex Curve -> 3D Mesh Cube", True, TEXT_COLOR),
            (25, 14),
        )
        screen.blit(
            font_sub.render("Red = Diabetes (1)   |   Blue = No Diabetes (0)   |   Green = Separating Hyperplane", True, MUTED_TEXT),
            (25, 46),
        )

        draw_button(screen, font_btn, btn_1d, "1D Line (1)", target_dim == 0)
        draw_button(screen, font_btn, btn_2d, "2D Convex (2)", target_dim == 1)
        draw_button(screen, font_btn, btn_3d, "3D Cube (3)", target_dim == 2)
        draw_button(
            screen,
            font_btn,
            btn_mode,
            "Data: Kernel Demo (M)" if mode_key == "kernel_demo" else "Data: Real Diabetes (M)",
            mode_key == "real_diabetes",
        )
        draw_button(
            screen,
            font_btn,
            btn_surf,
            "3D Mesh: x^2+y^2 Bowl (S)" if surface_type == "paraboloid" else "3D Mesh: x^2-y^2 Saddle (S)",
            surface_type == "saddle",
        )
        draw_button(
            screen,
            font_btn,
            btn_rot,
            f"Auto-Rotate: {'ON' if auto_rotate else 'OFF'} (R)",
            auto_rotate and target_dim == 2,
        )

        # 1D / 2D Views (when current_blend <= 1.05)
        if current_blend <= 1.05:
            # Draw 2D X/Y axes
            sx1, sy1, _ = project_point(np.array([-1.05, 0, 0]), current_blend, yaw, pitch, center, scale)
            sx2, sy2, _ = project_point(np.array([1.05, 0, 0]), current_blend, yaw, pitch, center, scale)
            pygame.draw.line(screen, CUBE_EDGE_COLOR, (sx1, sy1), (sx2, sy2), 2)
            screen.blit(font_small.render("X (Input)", True, MUTED_TEXT), (sx2 + 6, sy2 - 8))

            if current_blend > 0.05:
                sy_b = project_point(np.array([0, -0.85, 0]), current_blend, yaw, pitch, center, scale)[:2]
                sy_t = project_point(np.array([0, 1.15, 0]), current_blend, yaw, pitch, center, scale)[:2]
                pygame.draw.line(screen, CUBE_EDGE_COLOR, sy_b, sy_t, 2)
                screen.blit(
                    font_small.render("Y = x^2 (Convex)" if mode_key == "kernel_demo" else "Y (Glucose)", True, MUTED_TEXT),
                    (sy_t[0] + 8, sy_t[1] - 6),
                )

            # In 2D Kernel Demo: draw the convex parabola y = 1.9*x^2 - 0.65 & shaded convex area!
            if mode_key == "kernel_demo" and current_blend > 0.2:
                xs_curve = np.linspace(-0.98, 0.98, 60)
                curve_pts = []
                for xv in xs_curve:
                    yv = (1.9 * (xv ** 2) - 0.65) * min(1.0, current_blend)
                    curve_pts.append(project_point(np.array([xv, yv, 0.0]), current_blend, yaw, pitch, center, scale)[:2])

                # Shaded convex epigraph (region inside the convex bowl above the curve)
                top_right = project_point(np.array([0.98, 1.18, 0.0]), current_blend, yaw, pitch, center, scale)[:2]
                top_left = project_point(np.array([-0.98, 1.18, 0.0]), current_blend, yaw, pitch, center, scale)[:2]
                convex_poly = curve_pts + [top_right, top_left]
                conv_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
                pygame.draw.polygon(conv_surf, (255, 196, 61, 32), convex_poly)
                screen.blit(conv_surf, (0, 0))

                pygame.draw.lines(screen, CONVEX_CURVE_COLOR, False, curve_pts, 3)

                # Separating green line at y = -0.15
                if current_blend > 0.65:
                    l1 = project_point(np.array([-1.05, -0.15, 0.0]), current_blend, yaw, pitch, center, scale)[:2]
                    l2 = project_point(np.array([1.05, -0.15, 0.0]), current_blend, yaw, pitch, center, scale)[:2]
                    pygame.draw.line(screen, GREEN_HYPERPLANE, l1, l2, 3)

        # 3D Cube + Hollow Mesh Surface (when current_blend > 1.05)
        else:
            draw_3d_cube_and_axes(
                screen, font_small, current_blend, yaw, pitch, center, scale, mode_key == "real_diabetes"
            )

            if mode_key == "kernel_demo":
                draw_3d_hollow_mesh_surface(screen, surface_type, current_blend, yaw, pitch, center, scale)

                # 3D separating plane z = -0.25 inside the cube
                if current_blend > 1.35:
                    corners = [
                        np.array([-0.98, -0.98, -0.25]),
                        np.array([0.98, -0.98, -0.25]),
                        np.array([0.98, 0.98, -0.25]),
                        np.array([-0.98, 0.98, -0.25]),
                    ]
                    poly = [project_point(c_pt, current_blend, yaw, pitch, center, scale)[:2] for c_pt in corners]
                    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
                    pygame.draw.polygon(overlay, (46, 204, 113, 55), poly)
                    screen.blit(overlay, (0, 0))
                    pygame.draw.polygon(screen, GREEN_HYPERPLANE, poly, 2)

            elif mode_key == "real_diabetes" and current_blend > 1.35 and plane_params is not None:
                w, b = plane_params
                if abs(w[2]) > 1e-4:
                    corners = []
                    for cx_v, cy_v in [(-0.95, -0.95), (0.95, -0.95), (0.95, 0.95), (-0.95, 0.95)]:
                        cz_v = max(-0.98, min(0.98, -(w[0] * cx_v + w[1] * cy_v + b) / w[2]))
                        corners.append(np.array([cx_v, cy_v, cz_v]))
                    poly = [project_point(c_pt, current_blend, yaw, pitch, center, scale)[:2] for c_pt in corners]
                    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
                    pygame.draw.polygon(overlay, (46, 204, 113, 60), poly)
                    screen.blit(overlay, (0, 0))
                    pygame.draw.polygon(screen, GREEN_HYPERPLANE, poly, 2)

        # Depth-sort and draw data points
        projected_points = []
        for pt, cls in zip(pts_now, labels):
            sx, sy, depth = project_point(pt, current_blend, yaw, pitch, center, scale)
            projected_points.append((depth, sx, sy, int(cls)))
        projected_points.sort(key=lambda item: item[0])

        for depth, sx, sy, cls in projected_points:
            color = RED_DIABETES if cls == 1 else BLUE_HEALTHY
            radius = 6 if target_dim < 2 else max(4, min(9, int(6 + depth * 1.6)))
            pygame.draw.circle(screen, color, (sx, sy), radius)
            pygame.draw.circle(screen, (255, 255, 255), (sx, sy), radius, 1)

        # Footer explanation
        pygame.draw.rect(screen, PANEL_COLOR, (0, HEIGHT - 78, WIDTH, 78))
        pygame.draw.line(screen, BORDER_COLOR, (0, HEIGHT - 78), (WIDTH, HEIGHT - 78), 2)

        if target_dim == 0:
            msg1 = "1D View: Red (Diabetes) and Blue (Healthy) overlap on a single line."
            msg2 = "Press 2 for 2D Convex Projection, or 3 for the 3D Cube & Hollow Surface Mesh."
        elif target_dim == 1:
            msg1 = "2D Convex View: Points lift along the convex curve Y = x^2 (shaded convex bowl)."
            msg2 = "A straight green line now separates Red from Blue! Press 3 to enter the 3D Cube."
        else:
            msg1 = "3D Cube (X, Y, Z): Hollow wireframe mesh z = x^2 + y^2 with floor contours & separating plane."
            msg2 = "Drag mouse to rotate 3D cube | Press S to switch Bowl/Saddle | Press M for Real Diabetes Data."

        screen.blit(font_btn.render(msg1, True, TEXT_COLOR), (25, HEIGHT - 62))
        screen.blit(font_small.render(msg2, True, MUTED_TEXT), (25, HEIGHT - 34))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
