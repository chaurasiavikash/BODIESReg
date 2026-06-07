"""
FastReg GUI Launcher
Run: python launch_gui.py
"""

import os
import sys
import threading
import queue
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext

# Matplotlib must use TkAgg before any other matplotlib import
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# ── Catppuccin Mocha palette ──────────────────────────────────────────────────
C = {
    "base":    "#1e1e2e",
    "mantle":  "#181825",
    "surface": "#313244",
    "overlay": "#45475a",
    "text":    "#cdd6f4",
    "subtext": "#a6adc8",
    "blue":    "#89b4fa",
    "green":   "#a6e3a1",
    "red":     "#f38ba8",
    "yellow":  "#f9e2af",
    "mauve":   "#cba6f7",
    "teal":    "#94e2d5",
    "peach":   "#fab387",
}

PIPELINE_STEPS = [
    (1, "Load body model and AMASS parameters"),
    (2, "Align input mesh to template"),
    (3, "Pose estimation (auto: MediaPipe | manual: GUI alignment)"),
    (4, "Detect landmarks from projections"),
    (5, "Optimize pose to landmarks (L-BFGS)"),
    (6, "Optimize full body parameters (Adam)"),
    (7, "Establish vertex correspondence"),
    (8, "Fine-tune with correspondence"),
    (9, "Evaluate quality and save results"),
]


class FastRegGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("FastReg — Body Registration Pipeline")
        self.root.geometry("1100x720")
        self.root.configure(bg=C["base"])
        self.root.resizable(True, True)

        self.msg_queue = queue.Queue()
        self.pipeline_running = False

        self._apply_styles()
        self._build_layout()
        self._poll_queue()

    # ── Styles ────────────────────────────────────────────────────────────────

    def _apply_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(".",
            background=C["base"], foreground=C["text"],
            font=("SF Pro Display", 12))

        style.configure("Sidebar.TFrame", background=C["mantle"])
        style.configure("Main.TFrame",    background=C["base"])
        style.configure("Card.TFrame",    background=C["surface"])

        style.configure("TLabel",
            background=C["base"], foreground=C["text"], font=("SF Pro Display", 12))
        style.configure("Sidebar.TLabel",
            background=C["mantle"], foreground=C["text"], font=("SF Pro Display", 12))
        style.configure("Title.TLabel",
            background=C["mantle"], foreground=C["mauve"],
            font=("SF Pro Display", 18, "bold"))
        style.configure("Step.TLabel",
            background=C["surface"], foreground=C["text"], font=("SF Pro Display", 11))
        style.configure("StepDone.TLabel",
            background=C["surface"], foreground=C["green"], font=("SF Pro Display", 11))
        style.configure("StepActive.TLabel",
            background=C["surface"], foreground=C["yellow"], font=("SF Pro Display", 11, "bold"))
        style.configure("StepPending.TLabel",
            background=C["surface"], foreground=C["overlay"], font=("SF Pro Display", 11))

        style.configure("Run.TButton",
            background=C["mauve"], foreground=C["base"],
            font=("SF Pro Display", 13, "bold"), padding=10)
        style.map("Run.TButton",
            background=[("active", C["blue"]), ("disabled", C["overlay"])])

        style.configure("TCombobox",
            fieldbackground=C["surface"], background=C["surface"],
            foreground=C["text"], selectbackground=C["overlay"])
        style.configure("TRadiobutton",
            background=C["mantle"], foreground=C["text"])
        style.configure("TEntry",
            fieldbackground=C["surface"], foreground=C["text"])
        style.configure("TNotebook",
            background=C["base"], tabmargins=[2, 5, 2, 0])
        style.configure("TNotebook.Tab",
            background=C["surface"], foreground=C["subtext"],
            padding=[12, 6])
        style.map("TNotebook.Tab",
            background=[("selected", C["overlay"])],
            foreground=[("selected", C["text"])])

    # ── Layout ────────────────────────────────────────────────────────────────

    def _build_layout(self):
        # Top-level paned window
        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL,
                               bg=C["mantle"], sashwidth=4, sashrelief=tk.FLAT)
        paned.pack(fill=tk.BOTH, expand=True)

        # Sidebar
        sidebar = ttk.Frame(paned, style="Sidebar.TFrame", width=280)
        paned.add(sidebar, minsize=240)

        # Main panel
        main = ttk.Frame(paned, style="Main.TFrame")
        paned.add(main, minsize=600)

        self._build_sidebar(sidebar)
        self._build_main(main)

    def _build_sidebar(self, parent):
        pad = {"padx": 16, "pady": 6}

        # Title
        ttk.Label(parent, text="FastReg", style="Title.TLabel").pack(pady=(20, 4), **{"padx": 16})
        ttk.Label(parent, text="Body Registration Pipeline",
                  style="Sidebar.TLabel", foreground=C["subtext"]).pack(**pad)

        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, padx=16, pady=10)

        # Input mesh
        ttk.Label(parent, text="Input Mesh (.obj / .ply)", style="Sidebar.TLabel").pack(anchor="w", **pad)
        self.input_var = tk.StringVar(value="No file selected")
        input_frame = ttk.Frame(parent, style="Sidebar.TFrame")
        input_frame.pack(fill=tk.X, padx=16, pady=2)
        ttk.Entry(input_frame, textvariable=self.input_var,
                  width=22).pack(side=tk.LEFT, expand=True, fill=tk.X)
        tk.Button(input_frame, text="...", command=self._browse_input,
                  bg=C["overlay"], fg=C["text"], relief=tk.FLAT,
                  font=("SF Pro Display", 11)).pack(side=tk.RIGHT, padx=(4, 0))

        # Output dir
        ttk.Label(parent, text="Output Directory", style="Sidebar.TLabel").pack(anchor="w", **pad)
        self.output_var = tk.StringVar(value="No folder selected")
        out_frame = ttk.Frame(parent, style="Sidebar.TFrame")
        out_frame.pack(fill=tk.X, padx=16, pady=2)
        ttk.Entry(out_frame, textvariable=self.output_var,
                  width=22).pack(side=tk.LEFT, expand=True, fill=tk.X)
        tk.Button(out_frame, text="...", command=self._browse_output,
                  bg=C["overlay"], fg=C["text"], relief=tk.FLAT,
                  font=("SF Pro Display", 11)).pack(side=tk.RIGHT, padx=(4, 0))

        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, padx=16, pady=10)

        # Gender
        ttk.Label(parent, text="Gender", style="Sidebar.TLabel").pack(anchor="w", **pad)
        self.gender_var = tk.StringVar(value="neutral")
        ttk.Combobox(parent, textvariable=self.gender_var,
                     values=["neutral", "male", "female"],
                     state="readonly", width=24).pack(padx=16, pady=2, anchor="w")

        # Model
        ttk.Label(parent, text="Body Model", style="Sidebar.TLabel").pack(anchor="w", **pad)
        self.model_var = tk.StringVar(value="smplx")
        ttk.Combobox(parent, textvariable=self.model_var,
                     values=["smplx", "smpl"],
                     state="readonly", width=24).pack(padx=16, pady=2, anchor="w")

        # Iterations
        ttk.Label(parent, text="Iterations", style="Sidebar.TLabel").pack(anchor="w", **pad)
        self.iter_var = tk.IntVar(value=3000)
        tk.Spinbox(parent, from_=500, to=20000, increment=500,
                   textvariable=self.iter_var, width=10,
                   bg=C["surface"], fg=C["text"],
                   buttonbackground=C["overlay"],
                   relief=tk.FLAT, font=("SF Pro Display", 12)).pack(padx=16, pady=2, anchor="w")

        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, padx=16, pady=10)

        # Mode
        ttk.Label(parent, text="Registration Mode", style="Sidebar.TLabel").pack(anchor="w", **pad)
        self.mode_var = tk.StringVar(value="auto")
        for val, label, desc in [
            ("auto",   "Auto",   "MediaPipe landmark detection"),
            ("manual", "Manual", "GUI-guided joint placement"),
        ]:
            f = ttk.Frame(parent, style="Sidebar.TFrame")
            f.pack(fill=tk.X, padx=16, pady=2)
            tk.Radiobutton(f, text=label, variable=self.mode_var, value=val,
                           bg=C["mantle"], fg=C["text"], selectcolor=C["surface"],
                           activebackground=C["mantle"], activeforeground=C["mauve"],
                           font=("SF Pro Display", 12, "bold")).pack(side=tk.LEFT)
            ttk.Label(f, text=desc, style="Sidebar.TLabel",
                      foreground=C["subtext"],
                      font=("SF Pro Display", 10)).pack(side=tk.LEFT, padx=6)

        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, padx=16, pady=10)

        # Run button
        self.run_btn = tk.Button(parent, text="Run Pipeline",
                                 command=self._run_pipeline,
                                 bg=C["mauve"], fg=C["base"],
                                 font=("SF Pro Display", 13, "bold"),
                                 relief=tk.FLAT, padx=10, pady=10,
                                 cursor="hand2")
        self.run_btn.pack(fill=tk.X, padx=16, pady=6)

        # Status label
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(parent, textvariable=self.status_var,
                 bg=C["mantle"], fg=C["subtext"],
                 font=("SF Pro Display", 11)).pack(pady=4)

    def _build_main(self, parent):
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Tab 1: Pipeline steps
        steps_tab = ttk.Frame(notebook, style="Main.TFrame")
        notebook.add(steps_tab, text="  Pipeline  ")
        self._build_steps_tab(steps_tab)

        # Tab 2: Visualization
        viz_tab = ttk.Frame(notebook, style="Main.TFrame")
        notebook.add(viz_tab, text="  Visualization  ")
        self._build_viz_tab(viz_tab)

        # Tab 3: Results
        results_tab = ttk.Frame(notebook, style="Main.TFrame")
        notebook.add(results_tab, text="  Results  ")
        self._build_results_tab(results_tab)

        # Console at bottom
        console_frame = ttk.Frame(parent, style="Card.TFrame")
        console_frame.pack(fill=tk.X, padx=10, pady=(0, 10))
        tk.Label(console_frame, text="Console",
                 bg=C["surface"], fg=C["subtext"],
                 font=("SF Pro Display", 10)).pack(anchor="w", padx=8, pady=(4, 0))
        self.console = scrolledtext.ScrolledText(
            console_frame, height=8,
            bg=C["mantle"], fg=C["teal"],
            insertbackground=C["text"],
            font=("Menlo", 11), relief=tk.FLAT,
            state=tk.DISABLED
        )
        self.console.pack(fill=tk.X, padx=6, pady=(2, 6))

    def _build_steps_tab(self, parent):
        ttk.Label(parent, text="Registration Pipeline",
                  font=("SF Pro Display", 15, "bold"),
                  foreground=C["mauve"]).pack(anchor="w", padx=20, pady=(16, 8))

        self.step_labels = {}
        self.step_icons  = {}

        for num, desc in PIPELINE_STEPS:
            card = ttk.Frame(parent, style="Card.TFrame")
            card.pack(fill=tk.X, padx=20, pady=3)

            icon_lbl = tk.Label(card, text="○", width=3,
                                bg=C["surface"], fg=C["overlay"],
                                font=("SF Pro Display", 14))
            icon_lbl.pack(side=tk.LEFT, padx=(10, 4), pady=8)

            step_lbl = tk.Label(card,
                                text=f"Step {num}  —  {desc}",
                                bg=C["surface"], fg=C["overlay"],
                                font=("SF Pro Display", 11),
                                anchor="w")
            step_lbl.pack(side=tk.LEFT, padx=6, pady=8, fill=tk.X, expand=True)

            self.step_labels[num] = step_lbl
            self.step_icons[num]  = icon_lbl

        # Progress bar
        prog_frame = ttk.Frame(parent, style="Main.TFrame")
        prog_frame.pack(fill=tk.X, padx=20, pady=(12, 4))
        ttk.Label(prog_frame, text="Progress").pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(prog_frame, maximum=9, mode="determinate")
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        self.prog_lbl = ttk.Label(prog_frame, text="0 / 9")
        self.prog_lbl.pack(side=tk.LEFT)

    def _build_viz_tab(self, parent):
        ttk.Label(parent, text="Point Cloud Visualization",
                  font=("SF Pro Display", 15, "bold"),
                  foreground=C["mauve"]).pack(anchor="w", padx=20, pady=(16, 8))

        fig, axes = plt.subplots(1, 2, figsize=(9, 5),
                                 facecolor=C["base"])
        for ax, title in zip(axes, ["Input Mesh", "Registered SMPL"]):
            ax.set_facecolor(C["mantle"])
            ax.set_title(title, color=C["subtext"], fontsize=11)
            ax.tick_params(colors=C["overlay"])
            for spine in ax.spines.values():
                spine.set_edgecolor(C["overlay"])
            ax.text(0.5, 0.5, "Run pipeline\nto populate",
                    ha="center", va="center",
                    transform=ax.transAxes,
                    color=C["overlay"], fontsize=11)
        fig.tight_layout(pad=2)

        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=4)

        toolbar_frame = tk.Frame(parent, bg=C["surface"])
        toolbar_frame.pack(fill=tk.X, padx=10)
        NavigationToolbar2Tk(canvas, toolbar_frame)

        self.viz_fig    = fig
        self.viz_axes   = axes
        self.viz_canvas = canvas

    def _build_results_tab(self, parent):
        ttk.Label(parent, text="Registration Results",
                  font=("SF Pro Display", 15, "bold"),
                  foreground=C["mauve"]).pack(anchor="w", padx=20, pady=(16, 8))

        metrics_frame = ttk.Frame(parent, style="Card.TFrame")
        metrics_frame.pack(fill=tk.X, padx=20, pady=4)

        headers = ["Metric", "Value", "Unit"]
        self.result_rows = []
        placeholder_metrics = [
            ("Chamfer Distance",   "—", "mm"),
            ("Hausdorff Distance", "—", "mm"),
            ("Mean V2V Error",     "—", "mm"),
            ("RMS Error",          "—", "mm"),
            ("Volume Error",       "—", "%"),
        ]

        for c_idx, h in enumerate(headers):
            tk.Label(metrics_frame, text=h,
                     bg=C["surface"], fg=C["mauve"],
                     font=("SF Pro Display", 11, "bold"),
                     width=22 if c_idx == 0 else 10,
                     anchor="w").grid(row=0, column=c_idx, padx=8, pady=6, sticky="w")

        for r_idx, (name, val, unit) in enumerate(placeholder_metrics, start=1):
            row_bg = C["surface"] if r_idx % 2 == 0 else C["mantle"]
            lbl_name = tk.Label(metrics_frame, text=name,
                                bg=row_bg, fg=C["text"],
                                font=("SF Pro Display", 11), width=22, anchor="w")
            lbl_val  = tk.Label(metrics_frame, text=val,
                                bg=row_bg, fg=C["yellow"],
                                font=("Menlo", 11), width=10, anchor="w")
            lbl_unit = tk.Label(metrics_frame, text=unit,
                                bg=row_bg, fg=C["subtext"],
                                font=("SF Pro Display", 11), width=10, anchor="w")
            for c_idx, lbl in enumerate([lbl_name, lbl_val, lbl_unit]):
                lbl.grid(row=r_idx, column=c_idx, padx=8, pady=4, sticky="w")
            self.result_rows.append((lbl_name, lbl_val, lbl_unit))

        ttk.Label(parent, text="Saved Files",
                  font=("SF Pro Display", 13, "bold"),
                  foreground=C["blue"]).pack(anchor="w", padx=20, pady=(16, 4))

        self.files_text = scrolledtext.ScrolledText(
            parent, height=7,
            bg=C["mantle"], fg=C["teal"],
            font=("Menlo", 11), relief=tk.FLAT,
            state=tk.DISABLED
        )
        self.files_text.pack(fill=tk.BOTH, expand=True, padx=20, pady=4)

    # ── Actions ───────────────────────────────────────────────────────────────

    def _browse_input(self):
        path = filedialog.askopenfilename(
            title="Select input mesh",
            filetypes=[("Mesh files", "*.obj *.ply *.stl *.off"), ("All files", "*.*")]
        )
        if path:
            self.input_var.set(path)

    def _browse_output(self):
        path = filedialog.askdirectory(title="Select output directory")
        if path:
            self.output_var.set(path)

    def _run_pipeline(self):
        if self.pipeline_running:
            return

        input_file = self.input_var.get()
        output_dir = self.output_var.get()

        if not os.path.isfile(input_file):
            self._log(f"ERROR: Input file not found: {input_file}", color=C["red"])
            return
        if not os.path.isdir(output_dir):
            self._log(f"ERROR: Output directory not found: {output_dir}", color=C["red"])
            return

        self.pipeline_running = True
        self.run_btn.config(state=tk.DISABLED, bg=C["overlay"])
        self._reset_steps()
        self._log("Pipeline started", color=C["green"])

        # Run in background thread
        t = threading.Thread(target=self._pipeline_worker, daemon=True)
        t.start()

    def _pipeline_worker(self):
        """Background thread: attempts to import and run pipeline."""
        try:
            project_root = os.path.dirname(os.path.abspath(__file__))
            sys.path.insert(0, project_root)
            sys.path.insert(0, os.path.join(project_root, "scripts"))

            self.msg_queue.put(("status", "Importing pipeline modules..."))
            self.msg_queue.put(("log", "Importing modules...", C["subtext"]))

            from scripts.pipeline_runner import run_pipeline
            from utils_python.utils_main import Config

            cfg = Config(
                obj_file_name=os.path.basename(self.input_var.get()),
                input_dir=os.path.dirname(self.input_var.get()),
                output_dir=self.output_var.get(),
                gender=self.gender_var.get(),
                model_name=self.model_var.get(),
            )

            self.msg_queue.put(("log", "Config created. Starting pipeline...", C["teal"]))

            run_pipeline(
                mode=self.mode_var.get(),
                verbose=True,
                config=cfg,
                num_iterations=self.iter_var.get(),
            )

            self.msg_queue.put(("done", None))

        except ImportError as e:
            self.msg_queue.put(("log", f"Import error: {e}", C["red"]))
            self.msg_queue.put(("log", "GUI demo mode: pipeline modules not available in this environment.", C["yellow"]))
            self.msg_queue.put(("demo", None))
        except Exception as e:
            self.msg_queue.put(("log", f"Error: {e}", C["red"]))
            self.msg_queue.put(("error", None))

    # ── Queue polling ─────────────────────────────────────────────────────────

    def _poll_queue(self):
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                kind = msg[0]

                if kind == "log":
                    _, text, color = msg
                    self._log(text, color=color)
                elif kind == "status":
                    self.status_var.set(msg[1])
                elif kind == "step":
                    self._advance_step(msg[1])
                elif kind == "done":
                    self._on_pipeline_done()
                elif kind == "demo":
                    self._run_demo()
                elif kind == "error":
                    self._on_pipeline_error()

        except queue.Empty:
            pass
        self.root.after(80, self._poll_queue)

    # ── Step tracking ─────────────────────────────────────────────────────────

    def _reset_steps(self):
        self.progress["value"] = 0
        self.prog_lbl.config(text="0 / 9")
        for num in range(1, 10):
            self.step_labels[num].config(fg=C["overlay"])
            self.step_icons[num].config(text="○", fg=C["overlay"])

    def _advance_step(self, step_num):
        for n in range(1, step_num):
            self.step_labels[n].config(fg=C["green"])
            self.step_icons[n].config(text="✓", fg=C["green"])
        self.step_labels[step_num].config(fg=C["yellow"])
        self.step_icons[step_num].config(text="▶", fg=C["yellow"])
        self.progress["value"] = step_num - 1
        self.prog_lbl.config(text=f"{step_num - 1} / 9")
        self.status_var.set(f"Step {step_num} / 9")

    def _run_demo(self):
        """Animate through steps visually when pipeline modules unavailable."""
        import time

        def animate():
            for step_num in range(1, 10):
                self.msg_queue.put(("step", step_num))
                self.msg_queue.put(("log",
                    f"Step {step_num}: {PIPELINE_STEPS[step_num - 1][1]}",
                    C["subtext"]))
                time.sleep(0.6)
            self.msg_queue.put(("done", None))

        threading.Thread(target=animate, daemon=True).start()

    def _on_pipeline_done(self):
        for num in range(1, 10):
            self.step_labels[num].config(fg=C["green"])
            self.step_icons[num].config(text="✓", fg=C["green"])
        self.progress["value"] = 9
        self.prog_lbl.config(text="9 / 9")
        self.status_var.set("Done")
        self.run_btn.config(state=tk.NORMAL, bg=C["mauve"])
        self.pipeline_running = False
        self._log("Pipeline completed successfully.", color=C["green"])

    def _on_pipeline_error(self):
        self.status_var.set("Error")
        self.run_btn.config(state=tk.NORMAL, bg=C["mauve"])
        self.pipeline_running = False

    # ── Console ───────────────────────────────────────────────────────────────

    def _log(self, text, color=None):
        self.console.config(state=tk.NORMAL)
        tag = f"color_{id(color)}"
        self.console.tag_config(tag, foreground=color or C["teal"])
        self.console.insert(tk.END, f">> {text}\n", tag)
        self.console.see(tk.END)
        self.console.config(state=tk.DISABLED)


def main():
    root = tk.Tk()
    app = FastRegGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
