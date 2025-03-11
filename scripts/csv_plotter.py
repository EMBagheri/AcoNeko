import tkinter as tk
from tkinter import filedialog, colorchooser, messagebox, simpledialog
import matplotlib.pyplot as plt
import json
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib import rcParams
import csv

def load_csv_data(file_path):
    """
    Loads CSV data from file_path using the csv module.
    Returns a tuple: (data, headers)
      - data is a dict mapping each header to a list of values (as strings or numbers)
      - headers is a list of header names.
    """
    with open(file_path, newline='') as csvfile:
        reader = csv.reader(csvfile)
        headers = next(reader)
        data = {header: [] for header in headers}
        for row in reader:
            for header, value in zip(headers, row):
                # Attempt to convert numeric values
                try:
                    data[header].append(float(value))
                except ValueError:
                    data[header].append(value)
    return data, headers

class CSVFrame(tk.Frame):
    def __init__(self, master, csv_data, headers, file_path, parent, *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.csv_data = csv_data  # a dict mapping header -> list of values
        self.headers = headers    # list of header names
        self.file_path = file_path
        self.parent = parent      # Reference to the parent PlotApp

        self.column_options = headers
        self.x_column = tk.StringVar(value=self.column_options[0])
        self.y_column = tk.StringVar(value=self.column_options[1] if len(self.column_options) > 1 else self.column_options[0])
        self.x_scale_factor = tk.DoubleVar(value=1.0)
        self.y_scale_factor = tk.DoubleVar(value=1.0)
        self.legend = tk.StringVar(value="CSV Plot")
        self.line_color = tk.StringVar(value="#000000")  # Default to black
        self.line_width = tk.DoubleVar(value=1.0)
        self.marker_type = tk.StringVar(value='None')      # Default to no marker
        self.marker_size = tk.DoubleVar(value=5.0)
        self.line_style = tk.StringVar(value='-')           # Default to solid line

        # Display the file name at the top
        tk.Label(self, text=f"CSV File: {file_path}", font=('Arial', 10, 'bold')).grid(row=0, column=0, columnspan=4, pady=(5, 10))

        # Create dropdowns and scaling factor entries for each CSV file
        tk.Label(self, text="X Column:").grid(row=1, column=0)
        self.x_menu = tk.OptionMenu(self, self.x_column, *self.column_options)
        self.x_menu.grid(row=1, column=1)

        tk.Label(self, text="Y Column:").grid(row=1, column=2)
        self.y_menu = tk.OptionMenu(self, self.y_column, *self.column_options)
        self.y_menu.grid(row=1, column=3)

        tk.Label(self, text="X Scale:").grid(row=2, column=0)
        tk.Entry(self, textvariable=self.x_scale_factor).grid(row=2, column=1)

        tk.Label(self, text="Y Scale:").grid(row=2, column=2)
        tk.Entry(self, textvariable=self.y_scale_factor).grid(row=2, column=3)

        # Additional customization options
        tk.Label(self, text="Legend:").grid(row=3, column=0)
        tk.Entry(self, textvariable=self.legend).grid(row=3, column=1)

        tk.Label(self, text="Line Color:").grid(row=3, column=2)
        tk.Button(self, text="Choose Color", command=self.choose_color).grid(row=3, column=3)

        tk.Label(self, text="Line Width:").grid(row=4, column=0)
        tk.Entry(self, textvariable=self.line_width).grid(row=4, column=1)

        tk.Label(self, text="Marker Type:").grid(row=4, column=2)
        self.marker_menu = tk.OptionMenu(self, self.marker_type, 'None', 'o', 's', '*', '+', 'x', 'D', '|')
        self.marker_menu.grid(row=4, column=3)

        tk.Label(self, text="Marker Size:").grid(row=5, column=0)
        tk.Entry(self, textvariable=self.marker_size).grid(row=5, column=1)

        tk.Label(self, text="Line Style:").grid(row=5, column=2)
        self.line_style_menu = tk.OptionMenu(self, self.line_style, '-', '--', '-.', ':', 'None')
        self.line_style_menu.grid(row=5, column=3)

        # Add "Remove" button to allow the user to remove the CSV frame
        tk.Button(self, text="Remove", command=self.remove_csv_file).grid(row=6, column=0, columnspan=4, pady=10)

    def choose_color(self):
        color = colorchooser.askcolor(title="Choose Line Color")[1]
        if color:
            self.line_color.set(color)

    def remove_csv_file(self):
        """Remove this CSV frame from the parent PlotApp."""
        self.destroy()
        self.parent.csv_frames.remove(self)
        messagebox.showinfo("File Removed", f"CSV file {self.file_path} removed.")

    def get_state(self):
        """Return the current state of this CSVFrame as a dictionary."""
        return {
            'file_path': self.file_path,
            'x_column': self.x_column.get(),
            'y_column': self.y_column.get(),
            'x_scale_factor': self.x_scale_factor.get(),
            'y_scale_factor': self.y_scale_factor.get(),
            'legend': self.legend.get(),
            'line_color': self.line_color.get(),
            'line_width': self.line_width.get(),
            'marker_type': self.marker_type.get(),
            'marker_size': self.marker_size.get(),
            'line_style': self.line_style.get()  
        }

    def set_state(self, state):
        """Restore the state of this CSVFrame from a dictionary."""
        self.x_column.set(state['x_column'])
        self.y_column.set(state['y_column'])
        self.x_scale_factor.set(state['x_scale_factor'])
        self.y_scale_factor.set(state['y_scale_factor'])
        self.legend.set(state['legend'])
        self.line_color.set(state['line_color'])
        self.line_width.set(state['line_width'])
        self.marker_type.set(state.get('marker_type', 'None'))
        self.marker_size.set(state.get('marker_size', 5.0))
        self.line_style.set(state.get('line_style', '-'))

class PlotApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CSV Plot GUI")
        self.csv_frames = []

        # Create two frames: one for settings and one for the figure display
        self.settings_frame = tk.Frame(self.root)
        self.settings_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10, expand=True)

        self.figure_frame = tk.Frame(self.root)
        self.figure_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Initialize the figure and its canvas
        self.fig, self.ax = plt.subplots()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.figure_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.create_scrollable_settings()

        # General figure settings
        self.x_limits = tk.StringVar(value="")
        self.y_limits = tk.StringVar(value="")
        self.x_label = tk.StringVar(value="")
        self.y_label = tk.StringVar(value="")
        self.fig_title = tk.StringVar(value="")
        self.x_scale_option = tk.StringVar(value="linear")
        self.y_scale_option = tk.StringVar(value="linear")
        self.font_option = tk.StringVar(value="sans-serif")
        self.font_size = tk.StringVar(value="12")
        self.bold = tk.BooleanVar()
        self.text_color = tk.StringVar(value="#000000")
        self.width_resolution = tk.StringVar(value="")
        self.height_resolution = tk.StringVar(value="")
        self.axis_thickness = tk.DoubleVar(value=1.0)
        self.tick_thickness = tk.DoubleVar(value=1.0)
        self.marker_type = tk.StringVar(value='None')
        self.marker_size = tk.DoubleVar(value=5.0)
        self.line_style = tk.StringVar(value='-')
        self.dpi = 100

        self.create_widgets()

    def create_scrollable_settings(self):
        self.settings_canvas = tk.Canvas(self.settings_frame)
        self.settings_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.v_scrollbar = tk.Scrollbar(self.settings_frame, orient="vertical", command=self.settings_canvas.yview)
        self.v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.h_scrollbar = tk.Scrollbar(self.settings_frame, orient="horizontal", command=self.settings_canvas.xview)
        self.h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)

        self.settings_canvas.configure(yscrollcommand=self.v_scrollbar.set, xscrollcommand=self.h_scrollbar.set)
        self.settings_canvas.bind('<Configure>', lambda e: self.settings_canvas.configure(scrollregion=self.settings_canvas.bbox("all")))

        self.scrollable_frame = tk.Frame(self.settings_canvas)
        self.scrollable_frame.bind('<Enter>', self._bound_to_mousewheel)
        self.scrollable_frame.bind('<Leave>', self._unbound_to_mousewheel)
        self.settings_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")

    def _bound_to_mousewheel(self, event):
        self.settings_canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.settings_canvas.bind_all("<Shift-MouseWheel>", self._on_horizontal_mousewheel)

    def _unbound_to_mousewheel(self, event):
        self.settings_canvas.unbind_all("<MouseWheel>")
        self.settings_canvas.unbind_all("<Shift-MouseWheel>")

    def _on_mousewheel(self, event):
        self.settings_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_horizontal_mousewheel(self, event):
        self.settings_canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

    def create_widgets(self):
        figure_frame = tk.Frame(self.scrollable_frame)
        figure_frame.pack(pady=10, padx=10, fill=tk.X)

        tk.Label(figure_frame, text="X Limits (comma separated):").grid(row=0, column=0)
        tk.Entry(figure_frame, textvariable=self.x_limits).grid(row=0, column=1)

        tk.Label(figure_frame, text="Y Limits (comma separated):").grid(row=0, column=2)
        tk.Entry(figure_frame, textvariable=self.y_limits).grid(row=0, column=3)

        tk.Label(figure_frame, text="X-axis Label:").grid(row=1, column=0)
        tk.Entry(figure_frame, textvariable=self.x_label).grid(row=1, column=1)

        tk.Label(figure_frame, text="Y-axis Label:").grid(row=1, column=2)
        tk.Entry(figure_frame, textvariable=self.y_label).grid(row=1, column=3)

        tk.Label(figure_frame, text="Figure Title:").grid(row=2, column=0)
        tk.Entry(figure_frame, textvariable=self.fig_title).grid(row=2, column=1)

        tk.Label(figure_frame, text="X-axis Scale:").grid(row=3, column=0)
        self.x_scale_menu = tk.OptionMenu(figure_frame, self.x_scale_option, "linear", "log")
        self.x_scale_menu.grid(row=3, column=1)

        tk.Label(figure_frame, text="Y-axis Scale:").grid(row=3, column=2)
        self.y_scale_menu = tk.OptionMenu(figure_frame, self.y_scale_option, "linear", "log")
        self.y_scale_menu.grid(row=3, column=3)

        tk.Label(figure_frame, text="Font:").grid(row=4, column=0)
        self.font_menu = tk.OptionMenu(figure_frame, self.font_option, "Times New Roman", "Arial", "sans-serif", "serif", "monospace", "fantasy", "cursive")
        self.font_menu.grid(row=4, column=1)

        tk.Label(figure_frame, text="Font Size:").grid(row=4, column=2)
        tk.Entry(figure_frame, textvariable=self.font_size).grid(row=4, column=3)

        self.bold_check = tk.Checkbutton(figure_frame, text="Bold", variable=self.bold)
        self.bold_check.grid(row=5, column=1)

        tk.Label(figure_frame, text="Axes/Text Color:").grid(row=5, column=2)
        tk.Button(figure_frame, text="Choose Color", command=self.choose_text_color).grid(row=5, column=3)

        tk.Label(figure_frame, text="Width Resolution (pixels):").grid(row=6, column=0)
        tk.Entry(figure_frame, textvariable=self.width_resolution).grid(row=6, column=1)

        tk.Label(figure_frame, text="Height Resolution (pixels):").grid(row=6, column=2)
        tk.Entry(figure_frame, textvariable=self.height_resolution).grid(row=6, column=3)

        tk.Label(figure_frame, text="Axes Line Thickness:").grid(row=7, column=0)
        tk.Entry(figure_frame, textvariable=self.axis_thickness).grid(row=7, column=1)

        tk.Label(figure_frame, text="Tick Line Thickness:").grid(row=7, column=2)
        tk.Entry(figure_frame, textvariable=self.tick_thickness).grid(row=7, column=3)

        tk.Label(figure_frame, text="Tick Line Length:").grid(row=8, column=0)
        self.tick_length = tk.DoubleVar(value=5.0)
        tk.Entry(figure_frame, textvariable=self.tick_length).grid(row=8, column=1)

        button_frame = tk.Frame(self.scrollable_frame)
        button_frame.pack(pady=10, fill=tk.X)

        tk.Button(button_frame, text="Load CSV File", command=self.load_csv_file).grid(row=0, column=0)
        tk.Button(button_frame, text="Plot CSV Data", command=self.plot_csv_data).grid(row=0, column=1)
        tk.Button(button_frame, text="Save Figure", command=self.save_figure).grid(row=0, column=2)
        tk.Button(button_frame, text="Save State", command=self.save_state).grid(row=0, column=3)
        tk.Button(button_frame, text="Load State", command=self.load_state).grid(row=0, column=4)

        self.csv_file_frame = tk.Frame(self.scrollable_frame)
        self.csv_file_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def choose_text_color(self):
        color = colorchooser.askcolor(title="Choose Axes/Text Color")[1]
        if color:
            self.text_color.set(color)

    def load_csv_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if file_path:
            csv_data, headers = load_csv_data(file_path)
            csv_frame = CSVFrame(self.csv_file_frame, csv_data, headers, file_path, self)
            csv_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            self.csv_frames.append(csv_frame)
            messagebox.showinfo("File Loaded", f"Loaded {file_path}")

    def plot_csv_data(self):
        if not self.csv_frames:
            messagebox.showerror("Error", "No CSV files loaded.")
            return

        self.ax.clear()

        for csv_frame in self.csv_frames:
            x_col = csv_frame.x_column.get()
            y_col = csv_frame.y_column.get()
            x_scale = csv_frame.x_scale_factor.get()
            y_scale = csv_frame.y_scale_factor.get()
            legend = csv_frame.legend.get()
            line_color = csv_frame.line_color.get()
            line_width = csv_frame.line_width.get()
            marker_type = None if csv_frame.marker_type.get() == 'None' else csv_frame.marker_type.get()
            marker_size = csv_frame.marker_size.get()
            line_style = csv_frame.line_style.get()

            if x_col in csv_frame.csv_data and y_col in csv_frame.csv_data:
                try:
                    x_data = [float(val) * x_scale for val in csv_frame.csv_data[x_col]]
                    y_data = [float(val) * y_scale for val in csv_frame.csv_data[y_col]]
                except ValueError:
                    messagebox.showerror("Error", f"Non-numeric data found in columns {x_col} or {y_col}.")
                    continue

                self.ax.plot(x_data, y_data, label=legend, color=line_color,
                             linewidth=line_width, linestyle=line_style,
                             marker=marker_type, markersize=marker_size)
            else:
                messagebox.showerror("Error", f"Columns {x_col} and {y_col} not found in CSV.")

        self.apply_general_settings()
        self.ax.legend()
        self.canvas.draw()

    def apply_general_settings(self):
        x_lim = self.x_limits.get().split(',')
        y_lim = self.y_limits.get().split(',')

        if len(x_lim) == 2:
            try:
                self.ax.set_xlim(float(x_lim[0]), float(x_lim[1]))
            except ValueError:
                messagebox.showerror("Error", "Invalid X-axis limits")

        if len(y_lim) == 2:
            try:
                self.ax.set_ylim(float(y_lim[0]), float(y_lim[1]))
            except ValueError:
                messagebox.showerror("Error", "Invalid Y-axis limits")

        font_size = float(self.font_size.get()) if self.font_size.get().isdigit() else 12
        font_weight = 'bold' if self.bold.get() else 'normal'
        font_family = self.font_option.get()

        self.ax.set_xlabel(self.x_label.get(), fontsize=font_size, fontweight=font_weight, family=font_family, color=self.text_color.get())
        self.ax.set_ylabel(self.y_label.get(), fontsize=font_size, fontweight=font_weight, family=font_family, color=self.text_color.get())
        self.ax.set_title(self.fig_title.get(), fontsize=font_size, fontweight=font_weight, family=font_family, color=self.text_color.get())

        self.ax.set_xscale(self.x_scale_option.get())
        self.ax.set_yscale(self.y_scale_option.get())

        rcParams['font.family'] = self.font_option.get()
        rcParams['font.size'] = font_size
        rcParams['font.weight'] = font_weight

        for label in (self.ax.get_xticklabels() + self.ax.get_yticklabels()):
            label.set_fontsize(font_size)
            label.set_fontweight(font_weight)
            label.set_family(font_family)
            label.set_color(self.text_color.get())

        for spine in self.ax.spines.values():
            spine.set_linewidth(self.axis_thickness.get())
            spine.set_color(self.text_color.get())

        self.ax.xaxis.set_tick_params(width=self.tick_thickness.get(), length=self.tick_length.get(), colors=self.text_color.get())
        self.ax.yaxis.set_tick_params(width=self.tick_thickness.get(), length=self.tick_length.get(), colors=self.text_color.get())

        legend_obj = self.ax.legend()
        if legend_obj:
            for text in legend_obj.get_texts():
                text.set_fontsize(font_size)
                text.set_fontweight(font_weight)
                text.set_family(font_family)
                text.set_color(self.text_color.get())

    def save_figure(self):
        file_path = filedialog.asksaveasfilename(filetypes=[("PNG", "*.png"), ("SVG", "*.svg"), ("EPS", "*.eps")])
        if file_path:
            if not (file_path.endswith('.png') or file_path.endswith('.svg') or file_path.endswith('.eps')):
                selected_filetype = self.root.tk.splitlist(filedialog.askfiletype())
                if selected_filetype == '*.png':
                    file_path += '.png'
                elif selected_filetype == '*.svg':
                    file_path += '.svg'
                elif selected_filetype == '*.eps':
                    file_path += '.eps'

            width_pixels = simpledialog.askstring("Resolution", "Enter the width and height in pixels (e.g., 1920x1080):")
            if width_pixels:
                try:
                    width, height = map(int, width_pixels.split('x'))
                    dpi = self.dpi
                    width_inches = width / dpi
                    height_inches = height / dpi
                    self.fig.set_size_inches(width_inches, height_inches)
                    self.fig.savefig(file_path, dpi=dpi, format=file_path.split('.')[-1], bbox_inches='tight')
                    messagebox.showinfo("File Saved", f"Figure saved as {file_path}")
                except ValueError:
                    messagebox.showerror("Error", "Invalid resolution. Please enter in the format widthxheight (e.g., 1920x1080).")
                    return

    def save_state(self):
        state = {
            'csv_frames': [csv_frame.get_state() for csv_frame in self.csv_frames],
            'x_limits': self.x_limits.get(),
            'y_limits': self.y_limits.get(),
            'x_label': self.x_label.get(),
            'y_label': self.y_label.get(),
            'fig_title': self.fig_title.get(),
            'x_scale_option': self.x_scale_option.get(),
            'y_scale_option': self.y_scale_option.get(),
            'font_option': self.font_option.get(),
            'font_size': self.font_size.get(),
            'bold': self.bold.get(),
            'text_color': self.text_color.get(),
            'axis_thickness': self.axis_thickness.get(),
            'tick_thickness': self.tick_thickness.get(),
            'tick_length': self.tick_length.get(),
            'line_style': self.line_style.get(),
            'marker_type': self.marker_type.get(),
            'marker_size': self.marker_size.get(),
            'dpi': self.dpi
        }
        
        file_path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if file_path:
            with open(file_path, 'w') as f:
                json.dump(state, f)
            messagebox.showinfo("State Saved", f"State saved as {file_path}")

    def load_state(self):
        file_path = filedialog.askopenfilename(filetypes=[("JSON files", "*.json")])
        if file_path:
            with open(file_path, 'r') as f:
                state = json.load(f)
            
            for frame in self.csv_frames:
                frame.destroy()
            self.csv_frames.clear()

            for csv_state in state['csv_frames']:
                file_path_new = filedialog.askopenfilename(title=f"Choose a new CSV file for {csv_state['legend']}", filetypes=[("CSV files", "*.csv")])
                if not file_path_new:
                    file_path_new = csv_state['file_path']
                csv_data, headers = load_csv_data(file_path_new)
                csv_frame = CSVFrame(self.csv_file_frame, csv_data, headers, file_path_new, self)
                csv_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
                csv_frame.set_state(csv_state)
                self.csv_frames.append(csv_frame)

            self.x_limits.set(state['x_limits'])
            self.y_limits.set(state['y_limits'])
            self.x_label.set(state['x_label'])
            self.y_label.set(state['y_label'])
            self.fig_title.set(state['fig_title'])
            self.x_scale_option.set(state['x_scale_option'])
            self.y_scale_option.set(state['y_scale_option'])
            self.font_option.set(state['font_option'])
            self.font_size.set(state['font_size'])
            self.bold.set(state['bold'])
            self.text_color.set(state['text_color'])
            self.axis_thickness.set(state['axis_thickness'])
            self.tick_thickness.set(state['tick_thickness'])
            self.tick_length.set(state.get('tick_length', 5.0))
            self.line_style.set(state.get('line_style', '-'))
            self.marker_type.set(state.get('marker_type', 'None'))
            self.marker_size.set(state.get('marker_size', 5.0))
            self.dpi = state.get('dpi', 100)

            messagebox.showinfo("State Loaded", f"State loaded from {file_path}")
            self.plot_csv_data()

def main():
    root = tk.Tk()
    app = PlotApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()

