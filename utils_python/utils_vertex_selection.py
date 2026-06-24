# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Interactive correspondence selector for manual registration anchors.
"""

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.widgets import LassoSelector, Button
from matplotlib.path import Path
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401  (registers 3d projection)
import matplotlib.colors as mcolors
import gc
from utils_python.utils_window_sizing import get_adaptive_figure_size

class CorrespondenceSelector:
    """Matplotlib lasso tool for selecting matching regions on two point clouds."""

    def __init__(self, points1, points2, aspect_blend=0.6):
        """
        Initialize selector with two point clouds shown in linked projections.
        
        Args:
            points1: numpy array of shape (N, 3) representing first point cloud
            points2: numpy array of shape (M, 3) representing second point cloud
        """
        self.points1 = points1
        self.points2 = points2
        self.current_selection1 = []
        self.current_selection2 = []
        self.correspondence_pairs = []
        self._show_review_after_close = False

        self.PC_COLOR_NEG = "#809799"
        self.PC_COLOR_POS =  "#809799"# "#A59744"
        
        # Compute bounding box once
        all_pts = np.vstack([points1, points2])
        lo, hi  = all_pts.min(axis=0), all_pts.max(axis=0)
        span    = hi - lo
        self._lims = lo, hi

        # The three projections and their (horiz_axis, vert_axis) indices:
        #   XZ: (0, 2),  YZ: (1, 2),  XY: (0, 1)
        # width_ratios must match horizontal data span of each column.
        x_span = float(span[0]) or 1.0
        y_span = float(span[1]) or 1.0
        z_span = float(span[2]) or 1.0

        # Each column's display height will be driven by z_span (XZ, YZ) or
        # y_span (XY).  We pick a single row-height so the figure isn't
        # absurdly tall; the key is that xlim/ylim carry the correct aspect.
        # We no longer call set_aspect('equal') at all — that's the fix.

        # Column widths in data units → used for both width_ratios and figsize
        col_h_spans = [x_span, y_span, x_span]   # horizontal data span per col
        col_v_spans = [z_span, z_span, y_span]    # vertical  data span per col

        # Physical column widths on screen (inches): scale so total ≈ 15 in
        scale = 15.0 / sum(col_h_spans)
        col_w_in = [s * scale for s in col_h_spans]

        # Physical row heights: each row is as tall as its tallest cell needs
        # to be to show data without distortion.
        # cell_height_in[col] = col_w_in[col] * (v_span / h_span)
        row_h_in = max(
            col_w_in[c] * col_v_spans[c] / col_h_spans[c]
            for c in range(3)
        )
        row_h_in = min(row_h_in, 7.0)   # cap so figure isn't huge

        fig_w = sum(col_w_in) + 0.4      # tiny margin

        # Height is a blend between two extremes, controlled by aspect_blend:
        #   0.0 → pure golden-ratio landscape (fig_w / φ)  — tightest window,
        #          columns have no vertical room → XZ/YZ appear stretched wide
        #   1.0 → data-correct aspect ratio  (2*row_h_in + 1.2) — rows sized
        #          so each cell shows data undistorted, but may be near-square
        #
        # Tune aspect_blend upward (e.g. 0.5–0.7) if XZ/YZ look too stretched.
        # Tune it downward (e.g. 0.2–0.3) if the window feels too tall.
        PHI          = 1.6180339887
        fig_h_golden = fig_w / PHI
        fig_h_data   = 2 * row_h_in + 1.2
        fig_h        = (1.0 - aspect_blend) * fig_h_golden + aspect_blend * fig_h_data
        # Safety: never taller than the golden-ratio portrait inverse (φ:1)
        fig_h        = min(fig_h, fig_w * PHI / 2)

        figure_dpi = float(plt.rcParams.get("figure.dpi", 100.0))
        self.fig = plt.figure(figsize=get_adaptive_figure_size(dpi=figure_dpi))
        gs = gridspec.GridSpec(
            2, 3,
            width_ratios=col_h_spans,
            height_ratios=[1, 1],
            wspace=0.02,   # tiny gap so axes don't literally touch
            hspace=0.04,
        )
        axes_arr = [[self.fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]

        self.ax1_xz, self.ax1_yz, self.ax1_xy = axes_arr[0]
        self.ax2_xz, self.ax2_yz, self.ax2_xy = axes_arr[1]
        self.all_axes = axes_arr[0] + axes_arr[1]

        for ax in self.all_axes:
            ax.set_xticks([])
            ax.set_yticks([])

        # Lasso selectors — cloud 1
        self.lasso1_xz = LassoSelector(self.ax1_xz, self.select_callback_1_xz, button=1, useblit=True)
        self.lasso1_yz = LassoSelector(self.ax1_yz, self.select_callback_1_yz, button=1, useblit=True)
        self.lasso1_xy = LassoSelector(self.ax1_xy, self.select_callback_1_xy, button=1, useblit=True)

        # Lasso selectors — cloud 2
        self.lasso2_xz = LassoSelector(self.ax2_xz, self.select_callback_2_xz, button=1, useblit=True)
        self.lasso2_yz = LassoSelector(self.ax2_yz, self.select_callback_2_yz, button=1, useblit=True)
        self.lasso2_xy = LassoSelector(self.ax2_xy, self.select_callback_2_xy, button=1, useblit=True)

        self.group_colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow', 'red', 'brown', 'pink']
        self.info_text = self.fig.text(0.01, 0.025, '', ha='left', fontsize=15)

        # tight_layout must run BEFORE setup_buttons so axis positions are known
        self.fig.tight_layout(rect=[0.01, 0.06, 0.99, 0.98])
        self.setup_buttons()
        self.update_plot()
    
    def setup_buttons(self):
        # Read actual axis positions (available after tight_layout has run)
        # ax1_xy is the rightmost column; ax1_xz is the leftmost.
        xy_bbox  = self.ax1_xy.get_position()   # right edge of plot area
        xz_bbox  = self.ax1_xz.get_position()   # left  edge of plot area
        right    = xy_bbox.x1                   # figure-fraction right edge
        left     = xz_bbox.x0                   # figure-fraction left  edge

        # Button layout: three buttons, right-aligned to `right`
        btn_h  = 0.05
        btn_y  = 0.035   # ← move buttons up (was 0.005)
        gap    = 0.005
        w_done   = 0.08
        w_clear  = 0.11
        w_append = 0.17

        x_done   = right - w_done
        x_clear  = x_done  - gap - w_clear
        x_append = x_clear - gap - w_append

        ax_append = self.fig.add_axes([x_append, btn_y, w_append, btn_h])
        ax_clear  = self.fig.add_axes([x_clear,  btn_y, w_clear,  btn_h])
        ax_done   = self.fig.add_axes([x_done,   btn_y, w_done,   btn_h])

        self.btn_append = Button(ax_append, 'Append Correspondence', color='lightgreen', hovercolor='palegreen')
        self.btn_clear  = Button(ax_clear,  'Clear Selection',       color='lightblue',  hovercolor='skyblue')
        self.btn_done   = Button(ax_done,   'Done',                  color='coral',      hovercolor='lightcoral')

        for btn in [self.btn_append, self.btn_clear, self.btn_done]:
            btn.label.set_fontweight('bold')
            btn.label.set_fontsize(11)

        self.btn_append.on_clicked(self.append_correspondence)
        self.btn_clear.on_clicked(self.clear_selection)
        self.btn_done.on_clicked(self.done_selection)

        # Info text: left-aligned to the left edge of the plot area
        self.info_text.set_position((left, 0.042))  # ← move info text up (was 0.012)
        self.info_text.set_ha('left')

    # ── Selection callbacks ──────────────────────────────────────────────────

    def select_callback_1_xy(self, verts):
        path = Path(verts)
        pts  = np.column_stack((self.points1[:, 0], self.points1[:, 1]))
        self.current_selection1 = np.where(path.contains_points(pts))[0].tolist()
        self.update_plot()

    def select_callback_1_yz(self, verts):
        path = Path(verts)
        pts  = np.column_stack((self.points1[:, 1], self.points1[:, 2]))
        self.current_selection1 = np.where(path.contains_points(pts))[0].tolist()
        self.update_plot()

    def select_callback_1_xz(self, verts):
        path = Path(verts)
        pts  = np.column_stack((self.points1[:, 0], self.points1[:, 2]))
        self.current_selection1 = np.where(path.contains_points(pts))[0].tolist()
        self.update_plot()

    def select_callback_2_xy(self, verts):
        path = Path(verts)
        pts  = np.column_stack((self.points2[:, 0], self.points2[:, 1]))
        self.current_selection2 = np.where(path.contains_points(pts))[0].tolist()
        self.update_plot()

    def select_callback_2_yz(self, verts):
        path = Path(verts)
        pts  = np.column_stack((self.points2[:, 1], self.points2[:, 2]))
        self.current_selection2 = np.where(path.contains_points(pts))[0].tolist()
        self.update_plot()

    def select_callback_2_xz(self, verts):
        path = Path(verts)
        pts  = np.column_stack((self.points2[:, 0], self.points2[:, 2]))
        self.current_selection2 = np.where(path.contains_points(pts))[0].tolist()
        self.update_plot()

    # ── Button callbacks ─────────────────────────────────────────────────────

    def append_correspondence(self, event):
        if self.current_selection1 and self.current_selection2:
            self.correspondence_pairs.append((
                self.current_selection1.copy(),
                self.current_selection2.copy()
            ))
            print(f"Saved correspondence pair {len(self.correspondence_pairs)}:")
            print(f"  Cloud 1: {len(self.current_selection1)} pts  |  Cloud 2: {len(self.current_selection2)} pts")
            self.current_selection1 = []
            self.current_selection2 = []
            self.update_plot()

    def clear_selection(self, event):
        self.current_selection1 = []
        self.current_selection2 = []
        self.update_plot()

    def done_selection(self, event):
        print("\nFinal correspondence pairs:")
        for i, (idx1, idx2) in enumerate(self.correspondence_pairs):
            print(f"  Pair {i+1}: Cloud1={len(idx1)} pts  Cloud2={len(idx2)} pts")
        self._show_review_after_close = bool(self.correspondence_pairs)
        self._close_figure_now(self.fig)

    def _disconnect_lasso_selectors(self):
        for attr in (
            'lasso1_xz', 'lasso1_yz', 'lasso1_xy',
            'lasso2_xz', 'lasso2_yz', 'lasso2_xy',
        ):
            selector = getattr(self, attr, None)
            if selector is not None:
                try:
                    selector.disconnect_events()
                except Exception:
                    pass

    def _close_figure_now(self, fig):
        if fig is None:
            return
        try:
            fig.canvas.flush_events()
        except Exception:
            pass
        try:
            plt.close(fig)
        except Exception:
            pass
        try:
            manager = getattr(fig.canvas, "manager", None)
            if manager is not None and hasattr(manager, "destroy"):
                manager.destroy()
        except Exception:
            pass
        try:
            fig.canvas.flush_events()
        except Exception:
            pass
        try:
            plt.pause(0.001)
        except Exception:
            pass

    # ── 3-D review window ────────────────────────────────────────────────────

    def _show_review_window(self):
        """Open a separate figure showing both clouds in 3-D with all
        correspondence pairs highlighted in their assigned group colours."""

        # ── compute 3-D box aspect from data extents (do first — drives figsize)
        all_pts  = np.vstack([self.points1, self.points2])
        lo, hi   = all_pts.min(0), all_pts.max(0)
        spans    = (hi - lo)
        max_span = spans.max() or 1.0
        box_asp  = (spans / max_span).tolist()   # [x, y, z] normalised

        # Figure width: two columns + minimal padding
        # Each 3-D subplot needs width ∝ x_span and height ∝ z_span
        col_w  = 7.0 * box_asp[0]          # inches per subplot
        fig_w  = 2 * col_w + 0.6           # two subplots + small gap
        fig_h  = col_w * (box_asp[2] / box_asp[0]) + 1.0   # height from aspect + legend

        figure_dpi = float(plt.rcParams.get("figure.dpi", 100.0))
        fig = plt.figure(figsize=get_adaptive_figure_size(dpi=figure_dpi))
        fig.suptitle(' Target (left)  |  Template (right)',
                     fontsize=13, fontweight='bold', y=0.98, color='white')

        gs = gridspec.GridSpec(
            1, 2,
            figure=fig,
            wspace=-0.15,        # overlap slightly to close dead space
            left=0.0, right=1.0,
            bottom=0.10, top=0.93,
        )
        ax1 = fig.add_subplot(gs[0, 0], projection='3d')
        ax2 = fig.add_subplot(gs[0, 1], projection='3d')

        ax1.set_title('3D Scan',   fontsize=12, fontweight='bold', color='#88aaff', pad=4)
        ax2.set_title('Template',  fontsize=12, fontweight='bold', color='#ff8888', pad=4)

        for ax in (ax1, ax2):
            ax.set_box_aspect(box_asp)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            # Remove all panes, grid and axis lines for a pure floating 3-D look
            ax.set_axis_off()
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.xaxis.pane.set_edgecolor('none')
            ax.yaxis.pane.set_edgecolor('none')
            ax.zaxis.pane.set_edgecolor('none')
            ax.grid(False)
        fig.patch.set_facecolor('white')   # figure background
        for ax in (ax1, ax2):
            ax.set_facecolor('white')      # axes background

        # ── build assigned-point masks ────────────────────────────────────────
        assigned1 = set()
        assigned2 = set()
        for idx1, idx2 in self.correspondence_pairs:
            assigned1.update(idx1)
            assigned2.update(idx2)

        unassigned1 = np.array([i for i in range(len(self.points1)) if i not in assigned1])
        unassigned2 = np.array([i for i in range(len(self.points2)) if i not in assigned2])

        # ── plot unassigned points in base grey ───────────────────────────────
        base_kw = dict(s=8, alpha=0.55, linewidths=0)
        if len(unassigned1):
            p = self.points1[unassigned1]
            ax1.scatter(p[:,0], p[:,1], p[:,2], c=self.PC_COLOR_NEG, **base_kw)
        if len(unassigned2):
            p = self.points2[unassigned2]
            ax2.scatter(p[:,0], p[:,1], p[:,2], c=self.PC_COLOR_NEG, **base_kw)

        # ── plot each correspondence pair in its group colour ─────────────────
        pair_kw = dict(s=18, alpha=0.95, linewidths=0)
        for i, (idx1, idx2) in enumerate(self.correspondence_pairs):
            col   = self.group_colors[i % len(self.group_colors)]
            label = f'C{i+1}'
            p1 = self.points1[np.array(idx1)]
            p2 = self.points2[np.array(idx2)]
            ax1.scatter(p1[:,0], p1[:,1], p1[:,2], c=col, label=label, **pair_kw)
            ax2.scatter(p2[:,0], p2[:,1], p2[:,2], c=col, **pair_kw)

        # ── legend centred below the two plots ───────────────────────────────
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels,
                   loc='lower center', ncol=max(1, len(self.correspondence_pairs)),
                   fontsize=11, framealpha=0.4,
                   facecolor='#222222', labelcolor='white',
                   title='Correspondence pairs', title_fontsize=11,
                   bbox_to_anchor=(0.5, 0.01))

        try:
            plt.show()
        finally:
            self._close_figure_now(fig)
            gc.collect()

    # ── Plot update ──────────────────────────────────────────────────────────

    def update_plot(self):
        for ax in self.all_axes:
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])

        # 2-D projections
        xy1 = np.column_stack((self.points1[:, 0], self.points1[:, 1]))
        yz1 = np.column_stack((self.points1[:, 1], self.points1[:, 2]))
        xz1 = np.column_stack((self.points1[:, 0], self.points1[:, 2]))

        xy2 = np.column_stack((self.points2[:, 0], self.points2[:, 1]))
        yz2 = np.column_stack((self.points2[:, 1], self.points2[:, 2]))
        xz2 = np.column_stack((self.points2[:, 0], self.points2[:, 2]))

        # Build masks (unselected, unassigned points)
        mask1 = np.ones(len(self.points1), dtype=bool)
        mask2 = np.ones(len(self.points2), dtype=bool)
        if self.current_selection1:
            mask1[self.current_selection1] = False
        if self.current_selection2:
            mask2[self.current_selection2] = False
        for idx1, idx2 in self.correspondence_pairs:
            mask1[idx1] = False
            mask2[idx2] = False

        # Helper: scatter into a pair of axes with lateral colouring
        def scatter_lateral(ax_xz, ax_yz, ax_xy, pts, xz, yz, xy, mask, x_centroid):
            for submask, col in [
                (mask & (pts[:, 0] <  x_centroid), self.PC_COLOR_NEG),
                (mask & (pts[:, 0] >= x_centroid), self.PC_COLOR_POS),
            ]:
                if not np.any(submask):
                    continue
                ax_xz.scatter(xz[submask, 0], xz[submask, 1], color=col, s=5, alpha=0.6)
                ax_yz.scatter(yz[submask, 0], yz[submask, 1], color=col, s=5, alpha=0.6)
                ax_xy.scatter(xy[submask, 0], xy[submask, 1], color=col, s=5, alpha=0.6)

        if np.any(mask1):
            scatter_lateral(self.ax1_xz, self.ax1_yz, self.ax1_xy,
                            self.points1, xz1, yz1, xy1, mask1, self.points1[:, 0].mean())
        if np.any(mask2):
            scatter_lateral(self.ax2_xz, self.ax2_yz, self.ax2_xy,
                            self.points2, xz2, yz2, xy2, mask2, self.points2[:, 0].mean())

        # Current selection (red)
        def scatter_sel(ax_xz, ax_yz, ax_xy, xz, yz, xy, sel):
            if not sel:
                return
            ax_xz.scatter(xz[sel, 0], xz[sel, 1], c='red', s=10)
            ax_yz.scatter(yz[sel, 0], yz[sel, 1], c='red', s=10)
            ax_xy.scatter(xy[sel, 0], xy[sel, 1], c='red', s=10)

        scatter_sel(self.ax1_xz, self.ax1_yz, self.ax1_xy, xz1, yz1, xy1, self.current_selection1)
        scatter_sel(self.ax2_xz, self.ax2_yz, self.ax2_xy, xz2, yz2, xy2, self.current_selection2)

        # Saved correspondence pairs
        for i, (idx1, idx2) in enumerate(self.correspondence_pairs):
            col = self.group_colors[i % len(self.group_colors)]
            label = f'C{i+1}'

            for ax, proj, indices in [
                (self.ax1_xz, xz1, idx1), (self.ax1_yz, yz1, idx1), (self.ax1_xy, xy1, idx1),
                (self.ax2_xz, xz2, idx2), (self.ax2_yz, yz2, idx2), (self.ax2_xy, xy2, idx2),
            ]:
                ax.scatter(proj[indices, 0], proj[indices, 1], c=col, s=10)
                ax.text(np.mean(proj[indices, 0]), np.mean(proj[indices, 1]),
                        label, color=col, fontsize=9, weight='bold')

        # Reconnect lasso selectors after axes.clear()
        for attr, ax, cb in [
            ('lasso1_xz', self.ax1_xz, self.select_callback_1_xz),
            ('lasso1_yz', self.ax1_yz, self.select_callback_1_yz),
            ('lasso1_xy', self.ax1_xy, self.select_callback_1_xy),
            ('lasso2_xz', self.ax2_xz, self.select_callback_2_xz),
            ('lasso2_yz', self.ax2_yz, self.select_callback_2_yz),
            ('lasso2_xy', self.ax2_xy, self.select_callback_2_xy),
        ]:
            getattr(self, attr).disconnect_events()
            setattr(self, attr, LassoSelector(ax, cb, button=1, useblit=True))

        # --- THE KEY FIX ---
        # Set exact data-range limits on every axis.
        # No set_aspect('equal') — the figure/GridSpec geometry already encodes
        # the correct proportions via width_ratios and the figsize we computed
        # in __init__.  Tight limits mean zero internal padding.
        self._apply_axis_limits()

        self._add_row_boxes()

        info  = f"Target: {len(self.current_selection1)} pts  |  "
        info += f"Template: {len(self.current_selection2)} pts  |  "
        info += f"Saved: {len(self.correspondence_pairs)}"
        self.info_text.set_text(info)

        self.fig.canvas.draw_idle()

    # ── Axis limits ──────────────────────────────────────────────────────────

    def _compute_axis_limits(self, margin=0.03):
        """Return (xmin, xmax, ymin, ymax, zmin, zmax) with a small margin."""
        lo, hi = self._lims
        span   = hi - lo
        pad    = span * margin
        xmin, ymin, zmin = lo - pad
        xmax, ymax, zmax = hi + pad
        return xmin, xmax, ymin, ymax, zmin, zmax

    def _apply_axis_limits(self):
        """
        Set xlim/ylim to exact data ranges — NO set_aspect('equal').

        The correct aspect is already baked into the figure geometry:
        - GridSpec width_ratios  ∝ horizontal data span of each column
        - figsize row height     ∝ vertical   data span of the tallest cell

        Setting tight limits here simply removes the internal padding that
        set_aspect('equal') would otherwise add.

        Projection conventions (match scatter calls above):
            XZ  col 0:  h = x,  v = z
            YZ  col 1:  h = y,  v = z
            XY  col 2:  h = x,  v = y
        """
        xmin, xmax, ymin, ymax, zmin, zmax = self._compute_axis_limits()

        self.ax1_xz.set_xlim(xmin, xmax);  self.ax1_xz.set_ylim(zmin, zmax)
        self.ax2_xz.set_xlim(xmin, xmax);  self.ax2_xz.set_ylim(zmin, zmax)

        self.ax1_yz.set_xlim(ymin, ymax);  self.ax1_yz.set_ylim(zmin, zmax)
        self.ax2_yz.set_xlim(ymin, ymax);  self.ax2_yz.set_ylim(zmin, zmax)

        self.ax1_xy.set_xlim(xmin, xmax);  self.ax1_xy.set_ylim(ymin, ymax)
        self.ax2_xy.set_xlim(xmin, xmax);  self.ax2_xy.set_ylim(ymin, ymax)

    # ── Labels ───────────────────────────────────────────────────────────────

    def _add_row_boxes(self):
        for ax, label in [
            (self.ax1_xz, 'XZ'),
            (self.ax1_yz, 'YZ'),
            (self.ax1_xy, 'XY'),
        ]:
            ax.set_title(label, fontsize=17, fontweight='bold', pad=2)

        self.ax1_xz.set_ylabel('Target', fontsize=17, fontweight='bold',
                                color='darkblue', rotation=90, labelpad=5)
        self.ax2_xz.set_ylabel('Template',  fontsize=17, fontweight='bold',
                                color='darkred',  rotation=90, labelpad=5)

    def run(self):
        try:
            plt.show()
        finally:
            self._disconnect_lasso_selectors()
            self._close_figure_now(self.fig)
            gc.collect()

        if self._show_review_after_close and self.correspondence_pairs:
            self._show_review_window()

        return self.correspondence_pairs


# ── Quick smoke test ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    rng = np.random.default_rng(42)
    # Simulate a tall, narrow human body cloud (x~0.4m, y~0.3m, z~1.8m)
    pts1 = rng.uniform([-0.2, -0.15, 0.0], [0.2, 0.15, 1.8], size=(2000, 3))
    pts2 = pts1 + rng.normal(0, 0.02, pts1.shape)   # slightly offset Template mesh

    selector = CorrespondenceSelector(pts1, pts2, aspect_blend=0.4)

    # ── Pre-seed two correspondence pairs so the review window is non-trivial
    # Pair 1: top of the body  (z > 1.5)
    top_idx = np.where(pts1[:, 2] > 1.5)[0].tolist()
    if top_idx:
        selector.correspondence_pairs.append((top_idx, top_idx))   # same indices for smoke test

    # Pair 2: bottom of the body  (z < 0.2)
    bot_idx = np.where(pts1[:, 2] < 0.2)[0].tolist()
    if bot_idx:
        selector.correspondence_pairs.append((bot_idx, bot_idx))

    # Pair 3: left side  (x < -0.1)
    left_idx = np.where(pts1[:, 0] < -0.1)[0].tolist()
    if left_idx:
        selector.correspondence_pairs.append((left_idx, left_idx))

    print(f"Pre-seeded {len(selector.correspondence_pairs)} correspondence pairs.")
    print("Close the selector window to see the 3-D review window.")

    pairs = selector.run()
    print("Final pairs returned:", [(len(a), len(b)) for a, b in pairs])
