import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import LassoSelector, Button
from matplotlib.path import Path
import matplotlib.colors as mcolors

class CorrespondenceSelector:
    def __init__(self, points1, points2):
        """
        A tool for selecting corresponding points between two point clouds.
        
        Args:
            points1: numpy array of shape (N, 3) representing first point cloud
            points2: numpy array of shape (M, 3) representing second point cloud
        """
        self.points1 = points1
        self.points2 = points2
        self.current_selection1 = []
        self.current_selection2 = []
        self.correspondence_pairs = []  # List of (indices1, indices2) pairs
        
        # Create main figure with 2x3 layout - maximizing figure size
        self.fig, self.axes = plt.subplots(2, 3, figsize=(16, 10))
        
        # First row for points1, second row for points2
        self.ax1_xz, self.ax1_yz, self.ax1_xy = self.axes[0]
        self.ax2_xz, self.ax2_yz, self.ax2_xy = self.axes[1]
        
        # Remove tick labels
        for ax in self.axes.flatten():
            ax.set_xticks([])
            ax.set_yticks([])
        
        # Set up lasso selectors for each projection
        # Cloud 1 selectors
        self.lasso1_xz = LassoSelector(
            self.ax1_xz, self.select_callback_1_xz, 
            button=1, useblit=True
        )
        
        self.lasso1_yz = LassoSelector(
            self.ax1_yz, self.select_callback_1_yz, 
            button=1, useblit=True
        )
        
        self.lasso1_xy = LassoSelector(
            self.ax1_xy, self.select_callback_1_xy, 
            button=1, useblit=True
        )
        
        # Cloud 2 selectors
        self.lasso2_xz = LassoSelector(
            self.ax2_xz, self.select_callback_2_xz, 
            button=1, useblit=True
        )
        
        self.lasso2_yz = LassoSelector(
            self.ax2_yz, self.select_callback_2_yz, 
            button=1, useblit=True
        )
        
        self.lasso2_xy = LassoSelector(
            self.ax2_xy, self.select_callback_2_xy, 
            button=1, useblit=True
        )
        
        # Set up buttons
        self.setup_buttons()
        
        # Define colors for correspondence groups
        self.group_colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow', 'red', 'brown', 'pink']
        
        # Selection info text
        self.info_text = self.fig.text(0.5, 0.01, '', ha='center')
        
        # Optimize layout to use more space
        plt.subplots_adjust(left=0.02, right=0.98, bottom=0.07, top=0.98, hspace=0.2, wspace=0.02)
        
        # Update plot
        self.update_plot()
    
    def setup_buttons(self):
        """Set up interaction buttons."""
        # Create button axes with more space and better positioning
        ax_append = plt.axes([0.6, 0.01, 0.15, 0.05])
        ax_clear = plt.axes([0.75, 0.01, 0.13, 0.05])
        ax_done = plt.axes([0.88, 0.01, 0.10, 0.05])
        
        # Create styled buttons with better colors
        self.btn_append = Button(ax_append, 'Append Correspondence', 
                                color='lightgreen', hovercolor='palegreen')
        self.btn_clear = Button(ax_clear, 'Clear Selection', 
                               color='lightblue', hovercolor='skyblue')
        self.btn_done = Button(ax_done, 'Done', 
                              color='coral', hovercolor='lightcoral')
        
        # Add font styling
        for btn in [self.btn_append, self.btn_clear, self.btn_done]:
            btn.label.set_fontweight('bold')
            btn.label.set_fontsize(11)
        
        self.btn_append.on_clicked(self.append_correspondence)
        self.btn_clear.on_clicked(self.clear_selection)
        self.btn_done.on_clicked(self.done_selection)
    
    # Selection callbacks for cloud 1
    def select_callback_1_xy(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points1[:, 0], self.points1[:, 1]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection1 = selected.tolist()
        self.update_plot()
    
    def select_callback_1_yz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points1[:, 1], self.points1[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection1 = selected.tolist()
        self.update_plot()
    
    def select_callback_1_xz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points1[:, 0], self.points1[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection1 = selected.tolist()
        self.update_plot()
    
    # Selection callbacks for cloud 2
    def select_callback_2_xy(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points2[:, 0], self.points2[:, 1]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection2 = selected.tolist()
        self.update_plot()
    
    def select_callback_2_yz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points2[:, 1], self.points2[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection2 = selected.tolist()
        self.update_plot()
    
    def select_callback_2_xz(self, verts):
        path = Path(verts)
        points_2d = np.column_stack((self.points2[:, 0], self.points2[:, 2]))
        selected = np.where(path.contains_points(points_2d))[0]
        self.current_selection2 = selected.tolist()
        self.update_plot()
    
    def append_correspondence(self, event):
        """Append current selections as a correspondence pair."""
        if self.current_selection1 and self.current_selection2:
            self.correspondence_pairs.append((
                self.current_selection1.copy(),
                self.current_selection2.copy()
            ))
            print(f"Saved correspondence pair {len(self.correspondence_pairs)}:")
            print(f"  - Cloud 1: {len(self.current_selection1)} points")
            print(f"  - Cloud 2: {len(self.current_selection2)} points")
            
            self.current_selection1 = []
            self.current_selection2 = []
            self.update_plot()
    
    def clear_selection(self, event):
        """Clear current selections."""
        self.current_selection1 = []
        self.current_selection2 = []
        self.update_plot()
    
    def done_selection(self, event):
        """Finish selection and return correspondence pairs."""
        print("\nFinal correspondence pairs:")
        for i, (indices1, indices2) in enumerate(self.correspondence_pairs):
            print(f"Pair {i+1}:")
            print(f"  - Cloud 1: {len(indices1)} points")
            print(f"  - Cloud 2: {len(indices2)} points")
        plt.close(self.fig)
    
    def update_plot(self):
        """Update all projection plots with current selections and correspondences."""
        # Clear previous plots
        for ax in self.axes.flatten():
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        
        # Create 2D projections for both clouds
        xy1_points = np.column_stack((self.points1[:, 0], self.points1[:, 1]))
        yz1_points = np.column_stack((self.points1[:, 1], self.points1[:, 2]))
        xz1_points = np.column_stack((self.points1[:, 0], self.points1[:, 2]))
        
        xy2_points = np.column_stack((self.points2[:, 0], self.points2[:, 1]))
        yz2_points = np.column_stack((self.points2[:, 1], self.points2[:, 2]))
        xz2_points = np.column_stack((self.points2[:, 0], self.points2[:, 2]))
        
        # Prepare masks for cloud 1
        mask1 = np.ones(len(self.points1), dtype=bool)
        if self.current_selection1:
            mask1[self.current_selection1] = False
        
        # Prepare masks for cloud 2
        mask2 = np.ones(len(self.points2), dtype=bool)
        if self.current_selection2:
            mask2[self.current_selection2] = False
        
        # Remove points in previous correspondence pairs from masks
        for i, (indices1, indices2) in enumerate(self.correspondence_pairs):
            mask1[indices1] = False
            mask2[indices2] = False
        
        # Plot unselected points in cloud 1
        if np.any(mask1):
            self.ax1_xy.scatter(xy1_points[mask1, 0], xy1_points[mask1, 1], c='gray', s=5, alpha=0.6)
            self.ax1_yz.scatter(yz1_points[mask1, 0], yz1_points[mask1, 1], c='gray', s=5, alpha=0.6)
            self.ax1_xz.scatter(xz1_points[mask1, 0], xz1_points[mask1, 1], c='gray', s=5, alpha=0.6)
        
        # Plot unselected points in cloud 2
        if np.any(mask2):
            self.ax2_xy.scatter(xy2_points[mask2, 0], xy2_points[mask2, 1], c='gray', s=5, alpha=0.6)
            self.ax2_yz.scatter(yz2_points[mask2, 0], yz2_points[mask2, 1], c='gray', s=5, alpha=0.6)
            self.ax2_xz.scatter(xz2_points[mask2, 0], xz2_points[mask2, 1], c='gray', s=5, alpha=0.6)
        
        # Plot current selection in cloud 1 (red)
        if self.current_selection1:
            self.ax1_xy.scatter(
                xy1_points[self.current_selection1, 0], 
                xy1_points[self.current_selection1, 1],
                c='red', s=10
            )
            self.ax1_yz.scatter(
                yz1_points[self.current_selection1, 0], 
                yz1_points[self.current_selection1, 1],
                c='red', s=10
            )
            self.ax1_xz.scatter(
                xz1_points[self.current_selection1, 0], 
                xz1_points[self.current_selection1, 1],
                c='red', s=10
            )
        
        # Plot current selection in cloud 2 (red)
        if self.current_selection2:
            self.ax2_xy.scatter(
                xy2_points[self.current_selection2, 0], 
                xy2_points[self.current_selection2, 1],
                c='red', s=10
            )
            self.ax2_yz.scatter(
                yz2_points[self.current_selection2, 0], 
                yz2_points[self.current_selection2, 1],
                c='red', s=10
            )
            self.ax2_xz.scatter(
                xz2_points[self.current_selection2, 0], 
                xz2_points[self.current_selection2, 1],
                c='red', s=10
            )
        
        # Plot each correspondence pair with matching colors
        for i, (indices1, indices2) in enumerate(self.correspondence_pairs):
            color = self.group_colors[i % len(self.group_colors)]
            
            # Plot cloud 1 correspondence points
            self.ax1_xy.scatter(xy1_points[indices1, 0], xy1_points[indices1, 1], c=color, s=10)
            self.ax1_yz.scatter(yz1_points[indices1, 0], yz1_points[indices1, 1], c=color, s=10)
            self.ax1_xz.scatter(xz1_points[indices1, 0], xz1_points[indices1, 1], c=color, s=10)
            
            # Plot cloud 2 correspondence points
            self.ax2_xy.scatter(xy2_points[indices2, 0], xy2_points[indices2, 1], c=color, s=10)
            self.ax2_yz.scatter(yz2_points[indices2, 0], yz2_points[indices2, 1], c=color, s=10)
            self.ax2_xz.scatter(xz2_points[indices2, 0], xz2_points[indices2, 1], c=color, s=10)
            
            # Add correspondence labels to each view
            # Cloud 1
            self.ax1_xy.text(
                np.mean(xy1_points[indices1, 0]), 
                np.mean(xy1_points[indices1, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            self.ax1_yz.text(
                np.mean(yz1_points[indices1, 0]), 
                np.mean(yz1_points[indices1, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            self.ax1_xz.text(
                np.mean(xz1_points[indices1, 0]), 
                np.mean(xz1_points[indices1, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            
            # Cloud 2
            self.ax2_xy.text(
                np.mean(xy2_points[indices2, 0]), 
                np.mean(xy2_points[indices2, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            self.ax2_yz.text(
                np.mean(yz2_points[indices2, 0]), 
                np.mean(yz2_points[indices2, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
            self.ax2_xz.text(
                np.mean(xz2_points[indices2, 0]), 
                np.mean(xz2_points[indices2, 1]), 
                f'C{i+1}', color=color, fontsize=10, weight='bold'
            )
        
        # Update the lasso selectors for the new axes
        # Cloud 1
        self.lasso1_xy.disconnect_events()
        self.lasso1_yz.disconnect_events()
        self.lasso1_xz.disconnect_events()
        
        self.lasso1_xy = LassoSelector(
            self.ax1_xy, self.select_callback_1_xy, 
            button=1, useblit=True
        )
        self.lasso1_yz = LassoSelector(
            self.ax1_yz, self.select_callback_1_yz, 
            button=1, useblit=True
        )
        self.lasso1_xz = LassoSelector(
            self.ax1_xz, self.select_callback_1_xz, 
            button=1, useblit=True
        )
        
        # Cloud 2
        self.lasso2_xy.disconnect_events()
        self.lasso2_yz.disconnect_events()
        self.lasso2_xz.disconnect_events()
        
        self.lasso2_xy = LassoSelector(
            self.ax2_xy, self.select_callback_2_xy, 
            button=1, useblit=True
        )
        self.lasso2_yz = LassoSelector(
            self.ax2_yz, self.select_callback_2_yz, 
            button=1, useblit=True
        )
        self.lasso2_xz = LassoSelector(
            self.ax2_xz, self.select_callback_2_xz, 
            button=1, useblit=True
        )
        
        # Set equal aspect ratio for all projections
        for ax in self.axes.flatten():
            ax.set_aspect('equal', adjustable='box')
        
        # Add boxes around each row to distinguish between clouds
        self._add_row_boxes()
        
        # Update selection info
        info = f"Cloud 1: {len(self.current_selection1)} points | "
        info += f"Cloud 2: {len(self.current_selection2)} points | "
        info += f"Saved correspondences: {len(self.correspondence_pairs)}"
        self.info_text.set_text(info)
        
        # Redraw
        self.fig.canvas.draw_idle()
    
    def _add_row_boxes(self):
        """Add boxes around each row to distinguish between clouds."""
        # Add box around first row
        bbox1 = plt.Rectangle(
            xy=(0.01, 0.53), 
            width=0.98, 
            height=0.45,
            transform=self.fig.transFigure,
            fill=False,
            edgecolor='darkblue',
            linestyle='--',
            linewidth=2,
            alpha=0.7
        )
        
        # Add box around second row
        bbox2 = plt.Rectangle(
            xy=(0.01, 0.07), 
            width=0.98, 
            height=0.45,
            transform=self.fig.transFigure,
            fill=False,
            edgecolor='darkred',
            linestyle='--',
            linewidth=2,
            alpha=0.7
        )
        
        # Add boxes to figure
        self.fig.patches = []  # Clear any existing patches
        self.fig.patches.extend([bbox1, bbox2])
        
        # Add row labels
        self.fig.text(0.02, 0.75, "input", fontsize=14, fontweight='bold', color='darkblue')
        self.fig.text(0.02, 0.3, "SMPL", fontsize=14, fontweight='bold', color='darkred')
    
    def run(self):
        """Run the application."""
        plt.show()
        return self.correspondence_pairs


# Example usage
if __name__ == '__main__':
    # Generate sample data for two point clouds
    np.random.seed(42)
    
    # Cloud 1 - random points
    cloud1 = np.random.rand(1000, 3) * 10
    
    # Cloud 2 - slightly transformed version of cloud1
    rotation = np.array([
        [0.9, -0.1, 0],
        [0.1, 0.9, 0],
        [0, 0, 1]
    ])
    translation = np.array([2, 1, 0])
    
    cloud2 = np.dot(cloud1, rotation.T) + translation
    
    # Add some noise to cloud2
    cloud2 += np.random.normal(0, 0.2, cloud2.shape)
    

    # Load your data
    try:
        cloud1 = np.load('MRI_test_vertices.npy')
        cloud2 = np.load('smpl_test_vertices.npy')
    except FileNotFoundError:
        print("Using sample data instead of MRI/SMPL data")
    
    # Create and run selector
    selector = CorrespondenceSelector(cloud1, cloud2)
    correspondences = selector.run()
    
    print("\nReturned correspondences:")
    for i, (indices1, indices2) in enumerate(correspondences):
        print(f"Correspondence {i+1}:")
        print(f"  - Cloud 1 indices: {indices1[:10]}{'...' if len(indices1) > 10 else ''}")
        print(f"  - Cloud 2 indices: {indices2[:10]}{'...' if len(indices2) > 10 else ''}")