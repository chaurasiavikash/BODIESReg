import numpy as np

from utils_python.utils_window_sizing import get_adaptive_figure_size


SMPL_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1",
    "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3",
    "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist",
]

SMPL_KINEMATIC_TREE = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 12, 12, 12, 13, 14, 16, 17, 18, 19,
]

SMPL_BONE_COLORS = {
    "torso": "#1565C0",
    "left_leg": "#2E7D32",
    "right_leg": "#00838F",
    "left_arm": "#C62828",
    "right_arm": "#6A1B9A",
    "head": "#E65100",
}

SMPL_PART_MAP = {
    0: "torso", 1: "left_leg", 2: "right_leg", 3: "torso",
    4: "left_leg", 5: "right_leg", 6: "torso", 7: "left_leg",
    8: "right_leg", 9: "torso", 10: "left_leg", 11: "right_leg",
    12: "torso", 13: "left_arm", 14: "right_arm", 15: "head",
    16: "left_arm", 17: "right_arm", 18: "left_arm", 19: "right_arm",
    20: "left_arm", 21: "right_arm",
}


def visualize_joints_and_point_cloud(point_cloud_vertices, joints_data, title):
    import matplotlib.pyplot as plt

    vertices = np.asarray(point_cloud_vertices)
    if vertices.size == 0:
        print(f"No point-cloud vertices to visualize for {title}")
        return

    figure_dpi = float(plt.rcParams.get("figure.dpi", 100.0))
    fig = plt.figure(figsize=get_adaptive_figure_size(dpi=figure_dpi), facecolor="#F5F5F5")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, fontsize=20, fontweight="500", color="#212121", pad=8)

    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_edgecolor("none")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.xaxis.line.set_color("none")
    ax.yaxis.line.set_color("none")
    ax.zaxis.line.set_color("none")

    step = max(1, len(vertices) // 8000)
    shown_vertices = vertices[::step]
    ax.scatter(*shown_vertices.T, c="#1565C0", s=4, alpha=0.30,
               edgecolors="none", label="Point cloud")

    joint_points = {}
    for i, name in enumerate(SMPL_JOINT_NAMES):
        if name in joints_data:
            joint_points[i] = np.asarray(joints_data[name], dtype=float)

    for child_i, parent_i in enumerate(SMPL_KINEMATIC_TREE):
        if parent_i == -1:
            continue
        if child_i in joint_points and parent_i in joint_points:
            parent = joint_points[parent_i]
            child = joint_points[child_i]
            color = SMPL_BONE_COLORS.get(SMPL_PART_MAP.get(child_i, "torso"), "#888888")
            ax.plot([parent[0], child[0]], [parent[1], child[1]], [parent[2], child[2]],
                    c=color, linewidth=2.5, alpha=0.85, zorder=4)

    for i, point in joint_points.items():
        color = SMPL_BONE_COLORS.get(SMPL_PART_MAP.get(i, "torso"), "#888888")
        ax.scatter(*point, c=color, s=120, zorder=5, edgecolors="white", linewidths=0.8)

    ref_points = vertices
    if joint_points:
        ref_points = np.vstack([vertices, np.array(list(joint_points.values()))])
    spans = [np.ptp(ref_points[:, d]) for d in range(3)]
    mids = [(ref_points[:, d].max() + ref_points[:, d].min()) / 2 for d in range(3)]
    radius = max(spans) / 2 * 1.05
    ax.set_xlim(mids[0] - radius, mids[0] + radius)
    ax.set_ylim(mids[1] - radius, mids[1] + radius)
    ax.set_zlim(mids[2] - radius, mids[2] + radius)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=20, azim=30)
    ax.legend(fontsize=14, loc="upper left", facecolor="#FFFFFF", edgecolor="#BDBDBD")
    plt.tight_layout()
    plt.show()
