import tkinter as tk
from tkinter import ttk, filedialog, colorchooser, messagebox, simpledialog
import matplotlib.pyplot as plt
import json
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib import rcParams
import csv
import numpy as np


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
        data = {h: [] for h in headers}
        for row in reader:
            for h, v in zip(headers, row):
                try:
                    data[h].append(float(v))
                except ValueError:
                    data[h].append(v)
    return data, headers


class CalculatorFrame(tk.Frame):
    """A frame to define a new array via elementwise expression, with listbox and auto-apply update support."""
    def __init__(self, master, csv_frame, name="", expression="", *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.csv_frame = csv_frame
        self.name_var = tk.StringVar(value=name)
        self.expr_var = tk.StringVar(value=expression)
        self.original_name = name

        tk.Label(self, text="New Array Name:").grid(row=0, column=0)
        tk.Entry(self, textvariable=self.name_var).grid(row=0, column=1)
        tk.Label(self, text="Expression:").grid(row=1, column=0)
        tk.Entry(self, textvariable=self.expr_var).grid(row=1, column=1)

        tk.Label(self, text="Available Arrays:").grid(row=0, column=2, padx=(20,0))
        self.listbox = tk.Listbox(self, height=6)
        self._populate_listbox()
        self.listbox.grid(row=1, column=2, rowspan=2, padx=(20,0))
        self.listbox.bind('<KeyRelease>', self._on_key_press)
        self.listbox.bind('<Double-Button-1>', self._on_double_click)

        tk.Button(self, text="Apply", command=self.apply_calc).grid(row=3, column=0)
        tk.Button(self, text="Remove", command=self.remove_calc).grid(row=3, column=1)

    def _populate_listbox(self):
        self.listbox.delete(0, tk.END)
        for h in sorted(self.csv_frame.headers, key=lambda s: s.lower()):
            self.listbox.insert(tk.END, h)

    def _on_key_press(self, event):
        key = event.char.upper()
        if not key.isalpha(): return
        for i, item in enumerate(self.listbox.get(0, tk.END)):
            if item.upper().startswith(key):
                self.listbox.selection_clear(0, tk.END)
                self.listbox.selection_set(i)
                self.listbox.see(i)
                break

    def _on_double_click(self, event):
        sel = self.listbox.curselection()
        if not sel: return
        name = self.listbox.get(sel[0])
        current = self.expr_var.get()
        self.expr_var.set((current + ' ' + name).strip())

    def get_state(self):
        return {'name': self.name_var.get(), 'expression': self.expr_var.get()}

    def apply_calc(self):
        name = self.name_var.get().strip()
        expr = self.expr_var.get().strip()
        if not name or not expr:
            messagebox.showerror("Error", "Please enter both name and expression.")
            return
        # Determine if this is update or new
        is_update = (self.original_name and self.original_name == name)
        if name in self.csv_frame.headers and not is_update:
            messagebox.showerror("Error", f"Array '{name}' already exists.")
            return
        arrs = {}
        for h in self.csv_frame.headers:
            try:
                arrs[h] = np.array(self.csv_frame.csv_data[h], dtype=float)
            except Exception:
                pass
        try:
            result = eval(expr, {"np": np}, arrs)
            result = np.array(result, dtype=float)
        except Exception as e:
            messagebox.showerror("Error", f"Invalid expression:\n{e}")
            return
        res_list = result.tolist()
        # Add or update array data
        if is_update:
            self.csv_frame.csv_data[name] = res_list
        else:
            self.csv_frame.csv_data[name] = res_list
            self.csv_frame.headers.append(name)
            self.original_name = name
        # Resort and refresh
        self.csv_frame.headers = sorted(self.csv_frame.headers, key=lambda s: s.lower())
        self.csv_frame.x_combobox['values'] = self.csv_frame.headers
        self.csv_frame.y_combobox['values'] = self.csv_frame.headers
        self._populate_listbox()
        messagebox.showinfo("Applied", f"Array '{name}' {'updated' if is_update else 'added'}." )

    def remove_calc(self):
        self.destroy()
        if self in self.csv_frame.calculators:
            self.csv_frame.calculators.remove(self)


class CSVFrame(tk.Frame):
    """One panel per CSV file."""
    def __init__(self, master, csv_data, headers, file_path, parent, *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.csv_data = csv_data
        self.headers = sorted(headers, key=lambda s: s.lower())
        self.file_path = file_path
        self.parent = parent
        self.calculators = []

        self.x_column = tk.StringVar(value=self.headers[0])
        self.y_column = tk.StringVar(value=self.headers[1] if len(self.headers)>1 else self.headers[0])
        self.x_scale_factor = tk.DoubleVar(value=1.0)
        self.y_scale_factor = tk.DoubleVar(value=1.0)
        self.x_offset = tk.DoubleVar(value=0.0)
        self.y_offset = tk.DoubleVar(value=0.0)
        self.legend = tk.StringVar(value="CSV Plot")
        self.line_color = tk.StringVar(value="#000000")
        self.line_width = tk.DoubleVar(value=1.0)
        self.marker_type = tk.StringVar(value='None')
        self.marker_size = tk.DoubleVar(value=5.0)
        self.line_style = tk.StringVar(value='-')

        tk.Label(self, text=f"CSV File: {file_path}", font=('Arial',10,'bold')).grid(row=0,column=0,columnspan=4,pady=(5,10))
        tk.Label(self, text="X Column:").grid(row=1,column=0)
        self.x_combobox = ttk.Combobox(self, textvariable=self.x_column, values=self.headers, state="readonly")
        self.x_combobox.grid(row=1,column=1)
        self.x_combobox.bind('<KeyRelease>', lambda e: self._on_combo_key(e, self.x_combobox))
        tk.Label(self, text="Y Column:").grid(row=1,column=2)
        self.y_combobox = ttk.Combobox(self, textvariable=self.y_column, values=self.headers, state="readonly")
        self.y_combobox.grid(row=1,column=3)
        self.y_combobox.bind('<KeyRelease>', lambda e: self._on_combo_key(e, self.y_combobox))

        tk.Label(self,text="X Scale:").grid(row=2,column=0)
        tk.Entry(self,textvariable=self.x_scale_factor).grid(row=2,column=1)
        tk.Label(self,text="Y Scale:").grid(row=2,column=2)
        tk.Entry(self,textvariable=self.y_scale_factor).grid(row=2,column=3)
        tk.Label(self,text="X Offset:").grid(row=3,column=0)
        tk.Entry(self,textvariable=self.x_offset).grid(row=3,column=1)
        tk.Label(self,text="Y Offset:").grid(row=3,column=2)
        tk.Entry(self,textvariable=self.y_offset).grid(row=3,column=3)

        tk.Label(self,text="Legend:").grid(row=4,column=0)
        tk.Entry(self,textvariable=self.legend).grid(row=4,column=1)
        tk.Label(self,text="Line Color:").grid(row=4,column=2)
        tk.Button(self,text="Choose Color",command=self.choose_color).grid(row=4,column=3)
        tk.Label(self,text="Line Width:").grid(row=5,column=0)
        tk.Entry(self,textvariable=self.line_width).grid(row=5,column=1)
        tk.Label(self,text="Marker Type:").grid(row=5,column=2)
        tk.OptionMenu(self, self.marker_type,'None','o','s','*','+','x','D','|').grid(row=5,column=3)
        tk.Label(self,text="Marker Size:").grid(row=6,column=0)
        tk.Entry(self,textvariable=self.marker_size).grid(row=6,column=1)
        tk.Label(self,text="Line Style:").grid(row=6,column=2)
        tk.OptionMenu(self,self.line_style,'-','--','-.',':','None').grid(row=6,column=3)

        self.calc_container = tk.Frame(self)
        self.calc_container.grid(row=0,column=4,rowspan=7,padx=10,pady=5)
        tk.Button(self, text="Add Calculator", command=self.add_calculator).grid(row=7,column=4,pady=10)
        tk.Button(self,text="Remove CSV",command=self.remove_csv_file).grid(row=8,column=0,columnspan=4,pady=10)

    def add_calculator(self, name="", expression=""):
        calc = CalculatorFrame(self.calc_container, self, name, expression)
        calc.pack(fill=tk.X, padx=5, pady=5)
        self.calculators.append(calc)
        # auto-apply if expression present
        if expression:
            calc.apply_calc()
        return calc

    def _on_combo_key(self, event, combobox):
        key = event.char.upper()
        if not key.isalpha(): return
        for v in combobox['values']:
            if v.upper().startswith(key): combobox.set(v); break

    def choose_color(self):
        c = colorchooser.askcolor(title="Choose Line Color")[1]
        if c: self.line_color.set(c)

    def remove_csv_file(self):
        self.destroy(); self.parent.csv_frames.remove(self)
        messagebox.showinfo("Removed", f"{self.file_path} removed")

    def get_state(self):
        return {
            'file_path': self.file_path,
            'x_column': self.x_column.get(), 'y_column': self.y_column.get(),
            'x_scale_factor': self.x_scale_factor.get(), 'y_scale_factor': self.y_scale_factor.get(),
            'x_offset': self.x_offset.get(), 'y_offset': self.y_offset.get(),
            'legend': self.legend.get(), 'line_color': self.line_color.get(),
            'line_width': self.line_width.get(), 'marker_type': self.marker_type.get(),
            'marker_size': self.marker_size.get(), 'line_style': self.line_style.get(),
            'calculators': [c.get_state() for c in self.calculators]
        }

    def set_state(self, st):
        self.x_column.set(st['x_column']); self.y_column.set(st['y_column'])
        self.x_scale_factor.set(st['x_scale_factor']); self.y_scale_factor.set(st['y_scale_factor'])
        self.x_offset.set(st['x_offset']); self.y_offset.set(st['y_offset'])
        self.legend.set(st['legend']); self.line_color.set(st['line_color'])
        self.line_width.set(st['line_width']); self.marker_type.set(st['marker_type'])
        self.marker_size.set(st['marker_size']); self.line_style.set(st['line_style'])
        for calc_st in st.get('calculators', []):
            self.add_calculator(calc_st['name'], calc_st['expression'])


class PlotApp:
    def __init__(self, root):
        self.root = root; self.root.title("CSV Plot GUI")
        self.csv_frames = []; self.plot_window = None
        self.settings_frame = tk.Frame(self.root)
        self.settings_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10, expand=True)
        self.create_scrollable_settings()
        self.x_limits = tk.StringVar(value=""); self.y_limits = tk.StringVar(value="")
        self.x_label = tk.StringVar(value=""); self.y_label = tk.StringVar(value="")
        self.fig_title = tk.StringVar(value=""); self.x_scale_option = tk.StringVar(value="linear")
        self.y_scale_option = tk.StringVar(value="linear"); self.font_option = tk.StringVar(value="sans-serif")
        self.font_size = tk.StringVar(value="12"); self.bold = tk.BooleanVar()
        self.text_color = tk.StringVar(value="#000000"); self.width_resolution = tk.StringVar(value="")
        self.height_resolution = tk.StringVar(value=""); self.axis_thickness = tk.DoubleVar(value=1.0)
        self.tick_thickness = tk.DoubleVar(value=1.0); self.marker_type = tk.StringVar(value='None')
        self.marker_size = tk.DoubleVar(value=5.0); self.line_style = tk.StringVar(value='-')
        self.dpi = 100; self.create_widgets()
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

    def get_plot_window(self):
        """Create (or reuse) the separate plot window with its toolbar."""
        if self.plot_window is None or not self.plot_window.winfo_exists():
            self.plot_window = tk.Toplevel(self.root)
            self.plot_window.title("Plot Window")
            # Create a top frame for the toolbar
            self.toolbar_frame = tk.Frame(self.plot_window)
            self.toolbar_frame.pack(side=tk.TOP, fill=tk.X)
            self.fig, self.ax = plt.subplots()
            self.plot_canvas = FigureCanvasTkAgg(self.fig, master=self.plot_window)
            self.plot_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            # Navigation toolbar (Home, Back, Pan, Zoom, Save)
            self.nav_toolbar = NavigationToolbar2Tk(self.plot_canvas, self.toolbar_frame)
            self.nav_toolbar.update()
            # Extra toolbar buttons
            tk.Button(self.toolbar_frame, text="Configure Subplots", command=self.configure_subplots).pack(side=tk.LEFT, padx=2)
            tk.Button(self.toolbar_frame, text="Edit Parameters", command=self.edit_parameters).pack(side=tk.LEFT, padx=2)
        return self.plot_window

    def configure_subplots(self):
        """Open an interactive window with sliders to adjust subplot margins."""
        config_win = tk.Toplevel(self.plot_window)
        config_win.title("Configure Subplots")
        # Get current margins
        current_left = self.fig.subplotpars.left
        current_right = self.fig.subplotpars.right
        current_top = self.fig.subplotpars.top
        current_bottom = self.fig.subplotpars.bottom

        left_var = tk.DoubleVar(value=current_left)
        right_var = tk.DoubleVar(value=current_right)
        top_var = tk.DoubleVar(value=current_top)
        bottom_var = tk.DoubleVar(value=current_bottom)

        def update_margins(*args):
            self.fig.subplots_adjust(left=left_var.get(), right=right_var.get(),
                                      top=top_var.get(), bottom=bottom_var.get())
            self.plot_canvas.draw()

        tk.Label(config_win, text="Left Margin").pack()
        tk.Scale(config_win, from_=0.0, to=1.0, resolution=0.01,
                 orient=tk.HORIZONTAL, variable=left_var,
                 command=lambda x: update_margins()).pack(fill=tk.X, padx=10, pady=5)
        tk.Label(config_win, text="Right Margin").pack()
        tk.Scale(config_win, from_=0.0, to=1.0, resolution=0.01,
                 orient=tk.HORIZONTAL, variable=right_var,
                 command=lambda x: update_margins()).pack(fill=tk.X, padx=10, pady=5)
        tk.Label(config_win, text="Top Margin").pack()
        tk.Scale(config_win, from_=0.0, to=1.0, resolution=0.01,
                 orient=tk.HORIZONTAL, variable=top_var,
                 command=lambda x: update_margins()).pack(fill=tk.X, padx=10, pady=5)
        tk.Label(config_win, text="Bottom Margin").pack()
        tk.Scale(config_win, from_=0.0, to=1.0, resolution=0.01,
                 orient=tk.HORIZONTAL, variable=bottom_var,
                 command=lambda x: update_margins()).pack(fill=tk.X, padx=10, pady=5)
        tk.Button(config_win, text="Close", command=config_win.destroy).pack(pady=10)

    def edit_parameters(self):
        """Open a dialog to edit axis labels and title."""
        new_xlabel = simpledialog.askstring("Edit Parameters", "Enter new X-axis label:", initialvalue=self.ax.get_xlabel())
        new_ylabel = simpledialog.askstring("Edit Parameters", "Enter new Y-axis label:", initialvalue=self.ax.get_ylabel())
        new_title  = simpledialog.askstring("Edit Parameters", "Enter new Title:", initialvalue=self.ax.get_title())
        if new_xlabel is not None:
            self.ax.set_xlabel(new_xlabel, color=self.text_color.get())
            self.x_label.set(new_xlabel)
        if new_ylabel is not None:
            self.ax.set_ylabel(new_ylabel, color=self.text_color.get())
            self.y_label.set(new_ylabel)
        if new_title is not None:
            self.ax.set_title(new_title, color=self.text_color.get())
            self.fig_title.set(new_title)
        self.plot_canvas.draw()

    def plot_csv_data(self):
        if not self.csv_frames:
            messagebox.showerror("Error","No CSV files loaded."); return
        self.get_plot_window(); self.ax.clear()

        for fr in self.csv_frames:
            x_col, y_col = fr.x_column.get(), fr.y_column.get()
            if x_col not in fr.csv_data or y_col not in fr.csv_data:
                messagebox.showerror("Error",f"Columns {x_col}/{y_col} missing"); continue
            try:
                x_scale, y_scale = fr.x_scale_factor.get(), fr.y_scale_factor.get()
                x_off,   y_off   = fr.x_offset.get(),      fr.y_offset.get()    
                x_data = [ (float(v) + x_off) * x_scale for v in fr.csv_data[x_col] ]
                y_data = [ (float(v) + y_off) * y_scale for v in fr.csv_data[y_col] ]

            except ValueError:
                messagebox.showerror("Error", f"Non-numeric data in {x_col}/{y_col}"); continue

            self.ax.plot(x_data,y_data, label=fr.legend.get(),
                         color=fr.line_color.get(), linewidth=fr.line_width.get(),
                         linestyle=fr.line_style.get(),
                         marker=None if fr.marker_type.get()=='None' else fr.marker_type.get(),
                         markersize=fr.marker_size.get())

        self.apply_general_settings()
        self.ax.legend(); self.plot_canvas.draw()
        self.plot_canvas.draw()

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
        self.ax.set_xlabel(self.x_label.get(), fontsize=font_size, fontweight=font_weight,
                           family=font_family, color=self.text_color.get())
        self.ax.set_ylabel(self.y_label.get(), fontsize=font_size, fontweight=font_weight,
                           family=font_family, color=self.text_color.get())
        self.ax.set_title(self.fig_title.get(), fontsize=font_size, fontweight=font_weight,
                          family=font_family, color=self.text_color.get())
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
        self.ax.xaxis.set_tick_params(width=self.tick_thickness.get(),
                                      length=self.tick_length.get(), colors=self.text_color.get())
        self.ax.yaxis.set_tick_params(width=self.tick_thickness.get(),
                                      length=self.tick_length.get(), colors=self.text_color.get())
        legend_obj = self.ax.legend()
        if legend_obj:
            for text in legend_obj.get_texts():
                text.set_fontsize(font_size)
                text.set_fontweight(font_weight)
                text.set_family(font_family)
                text.set_color(self.text_color.get())

    def save_figure(self):
        if self.plot_window is None or not self.plot_window.winfo_exists():
            messagebox.showerror("Error", "No plot window open to save.")
            return
        file_path = filedialog.asksaveasfilename(filetypes=[("PNG", "*.png"), ("SVG", "*.svg"), ("EPS", "*.eps")])
        if file_path:
            width_pixels = simpledialog.askstring("Resolution", "Enter width and height in pixels (e.g., 1920x1080):")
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
                    messagebox.showerror("Error", "Invalid resolution format. Use widthxheight (e.g., 1920x1080).")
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
        file_path = filedialog.asksaveasfilename(defaultextension=".json",
                                                 filetypes=[("JSON files", "*.json")])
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
                file_path_new = filedialog.askopenfilename(title=f"Choose new CSV file for {csv_state['legend']}",
                                                           filetypes=[("CSV files", "*.csv")])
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

