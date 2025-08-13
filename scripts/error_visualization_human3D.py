import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import os
from pathlib import Path

def load_segment_errors_from_files(segment_errors_dir):
    """
    Load all segment error files and return a dictionary
    
    Args:
        segment_errors_dir: Path to directory containing segment error files
        
    Returns:
        dict: Dictionary with body parts as keys and error arrays as values
    """
    segment_errors_dir = Path(segment_errors_dir)
    error_data = {}
    
    # Find all error files
    error_files = list(segment_errors_dir.glob("*_chamfer_errors.txt"))
    
    for file_path in error_files:
        # Extract body part name from filename
        body_part = file_path.stem.replace("_chamfer_errors", "")
        
        # Load the error data
        try:
            errors = np.loadtxt(file_path)
            error_data[body_part] = errors
            #print(f"Loaded {len(errors)} errors for {body_part}")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    return error_data

def calculate_statistics(errors):
    """Calculate comprehensive statistics for error array"""
    return {
        'mean': np.mean(errors),
        'std': np.std(errors),
        'median': np.median(errors),
        'q25': np.percentile(errors, 25),
        'q75': np.percentile(errors, 75),
        'min': np.min(errors),
        'max': np.max(errors),
        'count': len(errors)
    }

def create_interactive_error_dashboard(error_data):
    """
    Create an interactive dashboard showing error distributions for all body parts
    
    Args:
        error_data: Dictionary with body parts as keys and error arrays as values
    """
    
    # Calculate statistics for all body parts
    stats_data = {}
    for body_part, errors in error_data.items():
        stats_data[body_part] = calculate_statistics(errors)
    
    # Sort body parts by mean error for consistent ordering
    sorted_parts = sorted(stats_data.keys(), key=lambda x: stats_data[x]['mean'])
    
    # Create the main dashboard
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Error Distribution (Selected Body Part)', 
                       'Box Plot Comparison (All Body Parts)',
                       'Histogram (Selected Body Part)',
                       'Statistics Summary'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"type": "table"}]],
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )
    
    # Initial body part to display
    initial_part = sorted_parts[0]
    initial_errors = error_data[initial_part]
    initial_stats = stats_data[initial_part]
    
    # 1. Main distribution plot with envelope (top-left)
    # Create a sample of data for visualization (subsample if too large)
    if len(initial_errors) > 10000:
        sample_indices = np.random.choice(len(initial_errors), 10000, replace=False)
        sample_errors = initial_errors[sample_indices]
    else:
        sample_errors = initial_errors
    
    # Scatter plot of raw data
    fig.add_trace(
        go.Scatter(
            x=list(range(len(sample_errors))),
            y=sample_errors,
            mode='markers',
            name=f'{initial_part} Raw Data',
            marker=dict(size=6, opacity=1, color='lightblue'),
            showlegend=True
        ),
        row=1, col=1
    )
    
    # Mean line
    fig.add_trace(
        go.Scatter(
            x=[0, len(sample_errors)],
            y=[initial_stats['mean'], initial_stats['mean']],
            mode='lines',
            name=f'Mean: {initial_stats["mean"]:.2f}',
            line=dict(color='red', width=3, dash='dash'),
            showlegend=True
        ),
        row=1, col=1
    )
    
    # Standard deviation envelope
    fig.add_trace(
        go.Scatter(
            x=[0, len(sample_errors), len(sample_errors), 0, 0],
            y=[initial_stats['mean'] - initial_stats['std'],
               initial_stats['mean'] - initial_stats['std'],
               initial_stats['mean'] + initial_stats['std'],
               initial_stats['mean'] + initial_stats['std'],
               initial_stats['mean'] - initial_stats['std']],
            fill='toself',
            fillcolor='rgba(255,0,0,0.2)',
            line=dict(color='rgba(255,0,0,0)'),
            name='±1 Std Dev',
            showlegend=True
        ),
        row=1, col=1
    )
    
    # 2. Box plot comparison (top-right)
    box_data = []
    for part in sorted_parts:
        # Sample data for box plot if too large
        errors = error_data[part]
        if len(errors) > 5000:
            sample_indices = np.random.choice(len(errors), 5000, replace=False)
            sampled_errors = errors[sample_indices]
        else:
            sampled_errors = errors
        box_data.append(sampled_errors)
    
    fig.add_trace(
        go.Box(
            y=np.concatenate(box_data),
            x=np.concatenate([[part] * len(data) for part, data in zip(sorted_parts, box_data)]),
            name='All Body Parts',
            boxpoints='outliers',
            showlegend=False
        ),
        row=1, col=2
    )
    
    # 3. Histogram (bottom-left)
    fig.add_trace(
        go.Histogram(
            x=initial_errors,
            nbinsx=50,
            name=f'{initial_part} Distribution',
            opacity=0.7,
            showlegend=False
        ),
        row=2, col=1
    )
    
    # 4. Statistics table (bottom-right)
    stats_table_data = []
    for part in sorted_parts:
        stats = stats_data[part]
        stats_table_data.append([
            part,
            f"{stats['mean']:.2f}",
            f"{stats['std']:.2f}",
            f"{stats['median']:.2f}",
            f"{stats['min']:.2f}",
            f"{stats['max']:.2f}",
            f"{stats['count']:,}"
        ])
    
    fig.add_trace(
        go.Table(
            header=dict(
                values=['Body Part', 'Mean', 'Std Dev', 'Median', 'Min', 'Max', 'Count'],
                fill_color='lightgray',
                align='center'
            ),
            cells=dict(
                values=list(zip(*stats_table_data)),
                fill_color='white',
                align='center'
            )
        ),
        row=2, col=2
    )
    
    # Update layout
    fig.update_layout(
        title_text="Chamfer Distance Error Analysis Dashboard",
        showlegend=True,
        height=800,
        font=dict(size=10)
    )
    
    # Update axis labels
    fig.update_xaxes(title_text="Data Point Index", row=1, col=1)
    fig.update_yaxes(title_text="Error (mm)", row=1, col=1)
    fig.update_xaxes(title_text="Body Part", row=1, col=2)
    fig.update_yaxes(title_text="Error (mm)", row=1, col=2)
    fig.update_xaxes(title_text="Error (mm)", row=2, col=1)
    fig.update_yaxes(title_text="Frequency", row=2, col=1)
    
    # Rotate x-axis labels for box plot
    fig.update_xaxes(tickangle=45, row=1, col=2)
    
    return fig

def create_dropdown_interactive_plot(error_data):
    """
    Create an interactive plot with dropdown to select body parts
    """
    # Calculate statistics
    stats_data = {}
    for body_part, errors in error_data.items():
        stats_data[body_part] = calculate_statistics(errors)
    
    # Sort body parts by mean error
    sorted_parts = sorted(stats_data.keys(), key=lambda x: stats_data[x]['mean'])
    
    fig = go.Figure()
    
    # Create traces for each body part (initially invisible)
    for i, body_part in enumerate(sorted_parts):
        errors = error_data[body_part]
        stats = stats_data[body_part]
        
        # Sample data if too large
        if len(errors) > 15000:
            sample_indices = np.random.choice(len(errors), 15000, replace=False)
            sample_errors = errors[sample_indices]
        else:
            sample_errors = errors
        
        # Raw data points
        fig.add_trace(
            go.Scatter(
                x=list(range(len(sample_errors))),
                y=sample_errors,
                mode='markers',
                name=f'{body_part} Data',
                marker=dict(size=6, opacity=1),
                visible=(i == 0)  # Only first trace visible initially
            )
        )
        
        # Mean line
        fig.add_trace(
            go.Scatter(
                x=[0, len(sample_errors)],
                y=[stats['mean'], stats['mean']],
                mode='lines',
                name=f'Mean: {stats["mean"]:.2f}mm',
                line=dict(color='red', width=3, dash='dash'),
                visible=(i == 0)
            )
        )
        
        # Std envelope
        fig.add_trace(
            go.Scatter(
                x=[0, len(sample_errors), len(sample_errors), 0, 0],
                y=[stats['mean'] - stats['std'],
                   stats['mean'] - stats['std'],
                   stats['mean'] + stats['std'],
                   stats['mean'] + stats['std'],
                   stats['mean'] - stats['std']],
                fill='toself',
                fillcolor='rgba(255,0,0,0.2)',
                line=dict(color='rgba(255,0,0,0)'),
                name=f'±1σ: {stats["std"]:.2f}mm',
                visible=(i == 0)
            )
        )
    
    # Create dropdown buttons
    buttons = []
    for i, body_part in enumerate(sorted_parts):
        stats = stats_data[body_part]
        
        # Create visibility array
        visibility = [False] * len(fig.data)
        visibility[i*3:(i+1)*3] = [True, True, True]  # Show 3 traces for this body part
        
        buttons.append(
            dict(
                label=f"{body_part} (μ={stats['mean']:.1f}, σ={stats['std']:.1f})",
                method="update",
                args=[{"visible": visibility},
                      {"title": f"Error Analysis: {body_part}<br>Mean: {stats['mean']:.2f}mm, Std: {stats['std']:.2f}mm, Count: {stats['count']:,}"}]
            )
        )
    
    # Add dropdown menu
    fig.update_layout(
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                showactive=True,
                x=0.02,
                xanchor="left",
                y=1.02,
                yanchor="top"
            )
        ],
        title=f"Error Analysis: {sorted_parts[0]}<br>Mean: {stats_data[sorted_parts[0]]['mean']:.2f}mm, Std: {stats_data[sorted_parts[0]]['std']:.2f}mm",
        xaxis_title="Data Point Index",
        yaxis_title="Chamfer Distance Error (mm)",
        height=600,
        showlegend=True
    )
    
    return fig

def analyze_high_std_outliers(error_data, std_threshold=3):
    """
    Analyze outliers that contribute to high standard deviation
    """
    # print("=== OUTLIER ANALYSIS ===")
    # print(f"Looking for data points beyond {std_threshold} standard deviations")
    # print()
    
    for body_part, errors in error_data.items():
        mean_err = np.mean(errors)
        std_err = np.std(errors)
        
        # Find outliers
        outliers = errors[np.abs(errors - mean_err) > std_threshold * std_err]
        outlier_percentage = (len(outliers) / len(errors)) * 100
        
        # print(f"{body_part}:")
        # print(f"  Mean: {mean_err:.2f}mm, Std: {std_err:.2f}mm")
        # print(f"  Outliers (>{std_threshold}σ): {len(outliers):,} ({outlier_percentage:.1f}%)")
        # if len(outliers) > 0:
        #     print(f"  Outlier range: {np.min(outliers):.2f} - {np.max(outliers):.2f}mm")
        # print()

# Main execution function
def main_visualization_workflow():
    """
    Main function to run the visualization workflow
    """
    # Load the data
    segment_errors_dir = "./evaluation_results/segment_errors.txt"
    #print("Loading segment error data...")
    error_data = load_segment_errors_from_files(segment_errors_dir)
    
    if not error_data:
        #print("No error data found! Check the directory path.")
        return
    
    #print(f"\nLoaded data for {len(error_data)} body parts")
    
    # Analyze outliers
    analyze_high_std_outliers(error_data)
    
    # Create visualizations
    print("Creating interactive dashboard...")
    dashboard_fig = create_interactive_error_dashboard(error_data)
    #dashboard_fig.show()
    
    print("Creating dropdown plot...")
    dropdown_fig = create_dropdown_interactive_plot(error_data)
    #dropdown_fig.show()
    
    # Save plots
    dashboard_fig.write_html("error_dashboard.html")
    dropdown_fig.write_html("error_dropdown_plot.html")
    #print("\nPlots saved as 'error_dashboard.html' and 'error_dropdown_plot.html'")

# Run the visualization
if __name__ == "__main__":
    main_visualization_workflow()